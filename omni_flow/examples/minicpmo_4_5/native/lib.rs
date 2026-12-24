//! MiniCPM speech handoff and Talker codec framing. Control Flow activates
//! the original generate; adapters keep business data, never resource authority.
use std::{collections::BTreeMap,sync::{Arc,Mutex}};
use serde_json::{json,Map,Value};
use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse,graph_row_slice};
use omni_flow_data_flow_v2::sdk::graph_output;
type Result<T> = std::result::Result<T,String>;
fn err(e:impl ToString)->String {e.to_string()}
fn plain(value:&Value)->Result<Value> {
    if let Some(items)=value.as_array().filter(|items|items.first().is_some_and(|v|v.get("__omni_transport_adapter_v1__").is_some())) {
        if items.len()!=1 {return Err("business control requires one occurrence".into());}
        return plain(&items[0]);
    }
    if value.get("__omni_transport_adapter_v1__").is_some() {
        let body=&value["value"];
        if !body["source"].is_null() {return Err("MiniCPM bridge controls must be inline JSON".into());}
        return Ok(body["value"].clone());
    }
    Ok(value.clone())
}
fn field(fields:&Map<String,Value>,name:&str)->Result<Value> {plain(fields.get(name).unwrap_or(&Value::Null))}
fn integer(value:&Value)->Result<i64> {
    value.as_i64().or_else(||value.as_bool().map(i64::from))
        .or_else(||value.as_f64().filter(|n|n.is_finite() && *n>=i64::MIN as f64 && *n < -(i64::MIN as f64)).map(|n|n.trunc() as i64))
        .or_else(||value.as_str().and_then(|s|s.trim().parse().ok()))
        .ok_or_else(||"invalid bridge integer".into())
}
fn object(value:Value)->Result<Map<String,Value>> {
    let value=if let Value::String(text)=value {serde_json::from_str(&text).map_err(err)?}else{value};
    if value.is_null(){Ok(Map::new())}else{value.as_object().cloned().ok_or_else(||"bridge controls must be an object".into())}
}
fn extra(input:&Value)->Result<Map<String,Value>> {
    let controls=match input["kind"].as_str() {
        Some("mapping")=>input["value"].get("input_extra_infos"),
        Some("grouped")=>input["value"]["extras"].get("input_extra_infos").or_else(||
            input["value"]["groups"].as_array().and_then(|groups|groups.iter().find_map(|g|g.get("input_extra_infos")))),
        _=>return Err("invalid graph input kind".into()),
    };
    // Grouped graph fields have an occurrence axis even when their payload
    // is inline JSON. Unwrap that axis only here, never a business JSON array
    // supplied directly by a mapping or inside a transport descriptor.
    let controls=controls.unwrap_or(&Value::Null);
    let controls=if input["kind"]=="grouped" {
        match controls {
            Value::Array(items) if items.len()==1=>&items[0],
            Value::Array(items) if items.is_empty()=>&Value::Null,
            Value::Array(_)=>return Err("bridge controls require one occurrence".into()),
            value=>value,
        }
    }else{controls};
    object(plain(controls)?)
}
/// The parser reports separate image/video totals as well as the visual
/// activation count. Validate that business metadata, then consume the two
/// redundant totals before generic history preparation. Actual activation
/// counts, tensor facets and unknown fields retain their original contracts.
fn consume_visual_totals(input:&mut Value)->Result<()> {
    let grouped=input["kind"]=="grouped";
    let groups=match input["kind"].as_str() {
        Some("mapping")=>vec![input["value"].as_object().ok_or("invalid mapping input")?],
        Some("grouped")=>{
            let mut groups=input["value"]["groups"].as_array().ok_or("invalid grouped input")?.iter()
                .map(|group|group.as_object().ok_or("invalid input group")).collect::<std::result::Result<Vec<_>,_>>()?;
            if let Some(extras)=input["value"]["extras"].as_object(){groups.push(extras);}
            groups
        },_=>return Err("invalid graph input kind".into()),
    };
    let mut counts=BTreeMap::new();
    for group in groups {for name in ["image_count","video_count","visual_count"] {
        if let Some(value)=group.get(name) {
            if counts.contains_key(name){return Err("duplicate visual count control".into());}
            let value=if grouped {match value {
                Value::Array(items) if items.len()==1=>&items[0],
                Value::Array(_)=>return Err("visual count requires one occurrence".into()),value=>value,
            }}else{value};
            let value=plain(value)?;
            let count=value.as_u64().ok_or("visual count requires a nonnegative integer")?;
            counts.insert(name,count);
        }
    }}
    if !counts.contains_key("image_count") && !counts.contains_key("video_count"){return Ok(());}
    let image=counts.get("image_count").ok_or("image/video count contract incomplete")?;
    let video=counts.get("video_count").ok_or("image/video count contract incomplete")?;
    let visual=counts.get("visual_count").ok_or("visual count contract incomplete")?;
    let total=image.checked_add(*video).ok_or("visual count total overflow")?;
    if total!=*visual {
        return Err("visual count differs from image plus video totals".into());
    }
    let consume=|group:&mut Map<String,Value>|{group.remove("image_count");group.remove("video_count");};
    if grouped {
        for group in input["value"]["groups"].as_array_mut().unwrap(){consume(group.as_object_mut().unwrap());}
        if let Some(extras)=input["value"]["extras"].as_object_mut(){consume(extras);}
    }else{consume(input["value"].as_object_mut().unwrap());}
    Ok(())
}
struct Bridge {
    request:Value,extra:Map<String,Value>,generation:String,chunk:usize,streaming:bool,audio:bool,
    tokens:Vec<i64>,hidden:Vec<Value>,hidden_rows:usize,reference:Option<Value>,content:Vec<Value>,
    emitted:usize,sequence:usize,
}
impl Bridge {
    fn new(context:Value,input:&Value,default_chunk:usize,default_streaming:bool)->Result<Self> {
        let extra=extra(input)?;
        let chunk=match extra.get("talker_bridge_chunk_tokens") {
            Some(v) if !v.is_boolean()=>usize::try_from(integer(v)?).map_err(err)?,
            Some(_)=>return Err("bridge chunk must not be boolean".into()),None=>default_chunk,
        };
        if chunk==0 {return Err("talker_bridge_chunk_tokens must be positive".into());}
        let generation=extra.get("generation_id").and_then(Value::as_str).filter(|s|!s.is_empty())
            .unwrap_or_else(||context["request"]["gc_id"].as_str().unwrap_or("")).to_owned();
        Ok(Self {request:context["request"].clone(),generation,chunk,
            streaming:extra.get("talker_bridge_streaming_enabled").and_then(Value::as_bool).unwrap_or(default_streaming),
            audio:extra.get("audio_enabled").and_then(Value::as_bool).unwrap_or(false),extra,
            tokens:Vec::new(),hidden:Vec::new(),hidden_rows:0,reference:None,content:Vec::new(),emitted:0,sequence:0})
    }
    fn hidden_slice(&self,begin:usize,rows:usize)->Result<Vec<Value>> {
        let mut out=Vec::new();let mut offset=0;let end=begin.checked_add(rows).ok_or("hidden row overflow")?;
        for item in &self.hidden {
            let count=item["value"]["shape"][0].as_u64().ok_or("hidden tensor needs rows")? as usize;
            let left=begin.max(offset);let right=end.min(offset+count);
            if left<right {out.push(graph_row_slice(item,left-offset,right-left).map_err(err)?);}
            offset+=count;
        }
        if end>offset {return Err("hidden projection exceeds returned rows".into());}
        if rows==0 {
            if let Some(item)=self.hidden.first() {out.push(graph_row_slice(item,0,0).map_err(err)?);}
        }
        Ok(out)
    }
    fn emit(&mut self,begin:usize,end:usize,step:i64,final_frame:bool)->Result<Map<String,Value>> {
        let mut reference=self.reference.clone().ok_or("missing hidden content reference")?;
        reference["ids"]=json!(self.content.get(begin+1..end+1).ok_or("hidden content coverage mismatch")?);
        let context=json!({"hidden_content":reference,"reference_audio":self.extra.get("reference_audio"),
            "codec_chunk_frames":self.extra.get("codec_chunk_frames").cloned().unwrap_or(json!(25)),
            "tts_sampling_params":self.extra.get("tts_sampling_params").filter(|v|!v.is_null()).cloned().unwrap_or(json!({})),
            "thinker_step":step,"talker_request_step":self.extra.get("talker_request_step").cloned().unwrap_or(json!(0))});
        let mut fields=graph_output::fields(json!({"tts_token_ids":&self.tokens[begin..end],
            "tts_context":serde_json::to_string(&context).map_err(err)?,"bridge_sequence_no":self.sequence,
            "bridge_is_final":final_frame,"bridge_generation_id":self.generation}).as_object().unwrap().clone()).map_err(err)?;
        // Empty numeric vectors default to bool in the generic value codec;
        // this model contract explicitly declares token IDs as int64.
        fields["tts_token_ids"][0]["value"]["dtype"]=json!("torch.int64");
        fields.insert("tts_hidden_states".into(),json!(self.hidden_slice(begin+1,end-begin)?));
        self.sequence+=1;Ok(fields)
    }
    fn output(&mut self,mut frame:Map<String,Value>)->Result<Vec<Map<String,Value>>> {
        let finished=field(&frame,"finish")?.as_bool().unwrap_or(false);frame.remove("finish");
        let ids=field(&frame,"output_tokens")?;
        if let Some(ids)=ids.as_array() {for id in ids {self.tokens.push(integer(id)?);}}
        if let Some(items)=frame.get("thinker_hidden_states").and_then(Value::as_array) {
            let reference=field(&frame,"hidden_content")?;
            let ids=reference["ids"].as_array().ok_or("missing hidden content IDs")?;
            if reference["binding"].as_str().is_none() || reference["output"].as_str().is_none() {
                return Err("invalid hidden content reference".into());
            }
            if self.reference.as_ref().is_some_and(|old|old["binding"]!=reference["binding"] || old["output"]!=reference["output"]) {
                return Err("hidden content binding changed during generation".into());
            }
            let rows=items.iter().try_fold(0usize,|sum,item| {
                let rows=item["value"]["shape"][0].as_u64().ok_or("hidden tensor requires row dimension")? as usize;
                sum.checked_add(rows).ok_or("hidden row overflow")
            }).map_err(err)?;
            if rows!=ids.len() {return Err("hidden content row coverage mismatch".into());}
            self.hidden.extend(items.iter().cloned());self.hidden_rows+=rows;
            self.content.extend(ids.iter().cloned());self.reference=Some(reference);
            frame.remove("hidden_content");
        }
        if !self.audio {return Ok(vec![frame]);}
        let terminators=self.extra.get("tts_end_token_ids").and_then(Value::as_array).map(|ids|ids.iter().map(integer).collect::<Result<Vec<_>>>()).transpose()?.unwrap_or_default();
        let count=match self.tokens.iter().position(|id|terminators.contains(id)) {
            Some(stop)=>{if self.hidden_rows<stop+1 {return Err("Thinker did not return the stop-step hidden state".into());}stop},
            None=>self.tokens.len().min(self.hidden_rows).saturating_sub(1),
        };
        if count<self.emitted {return Err("aligned text prefix moved backwards".into());}
        let mut ranges=Vec::new();
        if self.streaming {while count-self.emitted>=self.chunk {
            let begin=self.emitted;self.emitted+=self.chunk;ranges.push((begin,self.emitted,finished && self.emitted==count));
        }}
        if finished {
            if self.emitted<count {ranges.push((self.emitted,count,true));self.emitted=count;}
            else if !ranges.last().is_some_and(|r|r.2) {ranges.push((count,count,true));}
        }
        if ranges.is_empty() {return Ok(vec![frame]);}
        let step=field(&frame,"step")?;let step=integer(step.as_array().and_then(|a|a.last()).unwrap_or(&step))?;
        let mut out=Vec::new();
        for (index,(begin,end,final_frame)) in ranges.into_iter().enumerate() {
            let mut fields=self.emit(begin,end,step,final_frame)?;
            if index==0 {for name in ["output_text","output_tokens","step"] {if let Some(value)=frame.get(name){fields.insert(name.into(),value.clone());}}}
            out.push(fields);
        }
        Ok(out)
    }
}
#[derive(Clone)]
pub struct ThinkerBridge {
    chunk:usize,streaming:bool,states:Arc<Mutex<BTreeMap<String,Bridge>>>,
    resources:Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,
}
impl ThinkerBridge {
    pub fn new(chunk:usize,streaming:bool)->Result<Self> {
        if chunk==0 {return Err("bridge chunk must be positive".into());}
        Ok(Self {chunk,streaming,states:Default::default(),resources:None})
    }
    fn apply(&self,bytes:&[u8])->Result<BusinessReply> {
        let request:BusinessRequest=serde_json::from_slice(bytes).map_err(err)?;
        if request.version!=1 {return Err("unsupported business protocol version".into());}
        match request.call {
            BusinessCall::Prepare {activation,context,mut input}=>{
                consume_visual_totals(&mut input)?;
                let bridge=Bridge::new(context,&input,self.chunk,self.streaming)?;
                let mut states=self.states.lock().unwrap();
                if states.contains_key(&activation) {return Err("duplicate Control Flow activation".into());}
                states.insert(activation,bridge);Ok(BusinessReply::Input(input))
            },
            BusinessCall::Output {activation,fields}=>{
                let mut states=self.states.lock().unwrap();
                let bridge=states.get_mut(&activation).ok_or("unknown Control Flow activation")?;
                bridge.output(fields).map(BusinessReply::Frames)
            },
            // No async business IO is owned here; Control Flow joins the
            // original generate and its output grants. No cancel registry.
            BusinessCall::Cancel {..}=>Ok(BusinessReply::Complete),
            BusinessCall::Finish {activation,..}=>{self.states.lock().unwrap().remove(&activation);Ok(BusinessReply::Complete)},
            BusinessCall::Release {context}=>{self.states.lock().unwrap().retain(|_,state|state.request!=context["request"]);Ok(BusinessReply::Complete)},
        }
    }
}
impl omni_native_runtime::service_abi::Service for ThinkerBridge {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let service=self.clone();Box::pin(async move {
            let resources=service.resources.clone();
            let request=serde_json::from_slice::<BusinessRequest>(&bytes).ok().and_then(|request|match request.call {
                BusinessCall::Output {activation,..}=>service.states.lock().unwrap().get(&activation).map(|state|state.request.clone()),
                _=>None,
            });
            let result=async {
                let mut reply=match omni_native_runtime::task::submit_cpu(move||service.apply(&bytes)) {
                    Ok(done)=>done.await.unwrap_or_else(||Err("business worker stopped".into())),Err(e)=>Err(err(e)),
                }?;
                if let BusinessReply::Frames(frames)=&mut reply {
                    for frame in frames {
                        if let Some(parts)=frame.get("tts_hidden_states").and_then(Value::as_array).filter(|parts|parts.len()>1) {
                            // Preserve the original one-dense-tensor interface.
                            // Copy through existing native MM IO, never a Python
                            // worker or an unowned composite descriptor.
                            let fields=BTreeMap::from([("tts_hidden_states".into(),parts.iter()
                                .map(|part|serde_json::from_value(part["value"].clone()).map_err(err)).collect::<Result<Vec<_>>>()?)]);
                            let request=request.as_ref().ok_or("missing original graph request")?;
                            let joined=resources.as_ref().ok_or("native output resource service absent")?.concatenate_rows(
                                omni_flow_data_flow_v2::sdk::output::ConcatenateRows {shapes:Default::default(),row_selection:Default::default(),version:1,operation:"concatenate_rows".into(),
                                    request:request["gc_id"].as_str().ok_or("request gc_id absent")?.into(),
                                    session:Some(request["session_id"].as_str().ok_or("request session absent")?.into()),fields,dtypes:Default::default()}).await.map_err(err)?;
                            frame.extend(joined);
                        }
                    }
                }
                Ok::<_,String>(reply)
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}
// Talker state is business data retained between original Control Flow
// activations. Admission, cancellation and physical IO drain remain in LLM.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TalkerConfig {
    pub thinker_width:usize,pub talker_width:usize,pub text_vocab:i64,
    pub text_eos:i64,pub audio_bos:i64,pub context:usize,pub segment_budget:usize,
    pub chunk:usize,pub initial_chunk:usize,pub stream_interval:usize,
}
struct TalkerState {
    request:Value,next:usize,history:Option<usize>,sequence:usize,
    chunks:omni_flow_llm_engine::emission::RowChunks<i64>,recent:Vec<i64>,
}
struct TalkerSegment {generation:String,context:Map<String,Value>,final_segment:bool,prefill:usize,rows:usize,samples:usize}
#[derive(Default)]
struct TalkerStates {generations:BTreeMap<String,TalkerState>,segments:BTreeMap<String,TalkerSegment>}
#[derive(Clone)]
pub struct TalkerBridge {
    config:TalkerConfig,states:Arc<Mutex<TalkerStates>>,
    resources:Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,
}
fn typed(value:Value,shape:Vec<usize>,dtype:&str)->Value {
    json!({"__omni_transport_adapter_v1__":"omni.allocation-info/v1","value":{
        "shape":shape,"dtype":dtype,"device":"cpu","source":null,"value":value,"is_tensor":true}})
}
fn condition_hash(tokens:&[i64],source:&Value,final_segment:bool)->Result<i64> {
    use blake2::{Blake2bVar,digest::{Update,VariableOutput}};
    let object=source.as_object().ok_or("missing hidden content reference")?;
    if object.len()!=3 {return Err("malformed hidden content reference".into());}
    let binding=source["binding"].as_str().filter(|s|!s.is_empty()).ok_or("missing hidden binding")?;
    let output=source["output"].as_str().filter(|s|!s.is_empty()).ok_or("missing hidden output contract")?;
    let ids=source["ids"].as_array().filter(|ids|ids.len()==tokens.len()).ok_or("hidden content row coverage mismatch")?;
    let mut hash=Blake2bVar::new(8).unwrap();
    hash.update(&serde_json::to_vec(&json!([binding,output])).map_err(err)?);
    for id in tokens {hash.update(&id.to_le_bytes());}
    for id in ids {hash.update(&id.as_u64().ok_or("invalid content page ID")?.to_le_bytes());}
    hash.update(&[u8::from(final_segment)]);let mut digest=[0;8];hash.finalize_variable(&mut digest).unwrap();
    Ok((u64::from_le_bytes(digest)&i64::MAX as u64) as i64)
}
// Collapse only the graph's fan-in/occurrence envelope. Do not reinterpret a
// numeric tensor's row axis as another occurrence.
fn input_fields(input:Value)->Result<Map<String,Value>> {
    let mut fields=match input["kind"].as_str() {
        Some("mapping")=>input["value"].as_object().cloned().ok_or("invalid mapping input")?,
        Some("grouped")=>{
            let mut fields=Map::new();
            for group in input["value"]["groups"].as_array().ok_or("invalid grouped input")? {
                for (name,value) in group.as_object().ok_or("invalid input group")? {
                    if fields.insert(name.clone(),value.clone()).is_some(){return Err(format!("duplicate Talker input {name}"));}
                }
            }
            if let Some(extras)=input["value"]["extras"].as_object(){for (name,value) in extras {
                if fields.insert(name.clone(),value.clone()).is_some(){return Err(format!("duplicate Talker input {name}"));}
            }}fields
        },_=>return Err("invalid graph input kind".into()),
    };
    for value in fields.values_mut() {
        while value.as_array().is_some_and(|v|v.len()==1 && v[0].is_array()) {*value=value[0].clone();}
    }
    Ok(fields)
}
impl TalkerBridge {
    pub fn new(config:TalkerConfig)->Result<Self> {
        if config.thinker_width==0 || config.talker_width==0 || config.text_vocab<=0 || config.context==0
            || config.segment_budget==0 || config.chunk==0 || config.stream_interval==0 {
            return Err("invalid Talker configuration".into());
        }
        Ok(Self {config,states:Default::default(),resources:None})
    }
    fn prepare(&self,activation:String,request:Value,values:Map<String,Value>)->Result<BusinessReply> {
        let cfg=&self.config;
        let generation=field(&values,"bridge_generation_id")?.as_str().filter(|s|!s.is_empty()).ok_or("missing bridge generation")?.to_owned();
        let sequence=usize::try_from(integer(&field(&values,"bridge_sequence_no")?)?).map_err(err)?;
        let final_segment=field(&values,"bridge_is_final")?.as_bool().ok_or("bridge_is_final must be boolean")?;
        let context=object(field(&values,"tts_context")?)?;
        let raw=field(&values,"tts_token_ids")?;
        let tokens=raw.as_array().ok_or("tts_token_ids must be a vector")?.iter().map(integer).collect::<Result<Vec<_>>>()?;
        if tokens.iter().any(|&id|id<0 || id>=cfg.text_vocab){return Err("Talker text token outside emb_text".into());}
        let hash=condition_hash(&tokens,context.get("hidden_content").unwrap_or(&Value::Null),final_segment)?;
        let raw_hidden=values.get("tts_hidden_states").ok_or("missing hidden tensor")?;
        let hidden=if let Some(parts)=raw_hidden.as_array().filter(|parts|parts.first().is_some_and(|p|p.get("__omni_transport_adapter_v1__").is_some())) {
            if parts.len()!=1{return Err("Thinker bridge requires one dense hidden tensor".into());}parts[0].clone()
        } else if raw_hidden.get("__omni_transport_adapter_v1__").is_some() {raw_hidden.clone()}
        else {typed(raw_hidden.clone(),vec![tokens.len(),cfg.thinker_width],"torch.float32")};
        let allocation:omni_flow_data_flow_v2::sdk::metadata::MetaInfo=serde_json::from_value(hidden["value"].clone()).map_err(err)?;
        if !allocation.allocation.is_tensor || allocation.allocation.shape!=[tokens.len(),cfg.thinker_width] {
            return Err("Thinker hidden width/row coverage mismatch".into());
        }
        let chunk=usize::try_from(integer(context.get("codec_chunk_frames").unwrap_or(&json!(cfg.chunk)))?).map_err(err)?;
        if chunk==0 {return Err("codec_chunk_frames must be positive".into());}
        let mut states=self.states.lock().unwrap();
        if states.segments.contains_key(&activation){return Err("duplicate Control Flow activation".into());}
        let old=states.generations.get(&generation);
        if sequence!=old.map_or(0,|s|s.next){return Err("Talker bridge sequence gap".into());}
        if old.is_some_and(|s|s.request!=request){return Err("Talker generation changed graph request".into());}
        if states.segments.values().any(|s|s.generation==generation){return Err("Talker segments require existing session admission serialization".into());}
        let declared=integer(context.get("talker_request_step").unwrap_or(&json!(0)))?;
        let request_step=old.and_then(|s|s.history).map(|rows|rows as i128).unwrap_or(i128::from(declared));
        let history=usize::try_from(request_step.max(0)).map_err(err)?;
        let boundaries=if final_segment {vec![cfg.text_eos,cfg.audio_bos]}else{vec![cfg.audio_bos]};
        let rows=tokens.len().checked_add(boundaries.len()).ok_or("condition row overflow")?;
        let prefill=history.checked_add(rows).ok_or("Talker position overflow")?;
        let maximum=cfg.context.checked_sub(prefill).and_then(|n|n.checked_sub(1)).filter(|n|*n>0)
            .ok_or("Talker context exhausted before audio generation")?.min(cfg.segment_budget);
        let mut native=json!({"temperature":0.8,"top_p":0.85,"top_k":25,"repetition_penalty":1.05,"win_size":16,"min_new_tokens":50}).as_object().unwrap().clone();
        native.extend(object(context.get("tts_sampling_params").cloned().unwrap_or(Value::Null))?);
        let seed=integer(&native.remove("seed").unwrap_or(json!(42)))?;
        let thinker_step=integer(context.get("thinker_step").ok_or("missing thinker_step")?)?;
        let extra=json!({"generation_id":generation,"reference_audio":context.get("reference_audio"),
            "thinker_step":thinker_step,"tts_sampling_params":native,
            "tts_prior_audio_tokens":old.map(|s|s.recent.clone()).unwrap_or_default(),"codec_chunk_frames":chunk});
        let mut sampling=json!({"max_new_tokens":maximum,"temperature":1.0,"top_p":1.0,"top_k":-1,
            "repetition_penalty":1.0,"sampling_seed":seed,"stop_token_ids":[6561]});
        let first=if cfg.initial_chunk==0 {chunk}else{cfg.initial_chunk.min(chunk)};
        if cfg.stream_interval>first {let mut cadence=first;while chunk%cadence!=0{cadence-=1;}sampling["stream_interval"]=json!(cadence);}
        let mut text=tokens.clone();text.extend(boundaries.iter());
        let mut modes=vec![1;tokens.len()];modes.resize(rows,2);
        let zeros=vec![vec![0.0f32;cfg.talker_width];rows];
        let mut fields=graph_output::fields(json!({"full_text_ids":vec![2_000_000_001i64;rows],
            "modality_offset":0,"modality_source_length":rows,"pad_token_id":2_000_000_001i64,
            "hash_id":hash,"modality_count":1,"request_step":request_step,"max_new_tokens":maximum,
            "sampling_params":sampling.to_string(),"input_extra_infos":extra.to_string()}).as_object().unwrap().clone()).map_err(err)?;
        for value in fields.values_mut(){value[0]["__omni_transport_adapter_v1__"]=json!("omni.allocation-info/v1");}
        fields.insert("modality_emb".into(),json!([typed(json!(zeros),vec![rows,cfg.talker_width],"torch.bfloat16")]));
        fields.insert("minicpm_talker_text_token_ids".into(),json!([typed(json!(text),vec![rows],"torch.int32")]));
        fields.insert("minicpm_talker_thinker_hidden".into(),json!([hidden,
            typed(json!(vec![vec![0.0f32;cfg.thinker_width];boundaries.len()]),vec![boundaries.len(),cfg.thinker_width],"torch.bfloat16")]));
        fields.insert("minicpm_talker_input_mode".into(),json!([typed(json!(modes),vec![rows],"torch.int32")]));
        let state=states.generations.entry(generation.clone()).or_insert(TalkerState {request,next:0,history:None,sequence:0,
            chunks:omni_flow_llm_engine::emission::RowChunks::new(chunk,cfg.initial_chunk,false).map_err(err)?,recent:Vec::new()});
        state.next+=1;
        states.segments.insert(activation,TalkerSegment {generation,context,final_segment,prefill,rows:0,samples:0});
        Ok(BusinessReply::Input(json!({"kind":"mapping","value":fields})))
    }
    fn output(&self,activation:&str,values:Map<String,Value>)->Result<BusinessReply> {
        let mut states=self.states.lock().unwrap();
        let TalkerStates {generations,segments}=&mut *states;
        let segment=segments.get_mut(activation).ok_or("unknown Talker activation")?;
        let state=generations.get_mut(&segment.generation).ok_or("unknown Talker stream")?;
        let tokens=field(&values,"output_tokens")?;
        let count=tokens.as_array().map_or(0,Vec::len);
        if count>0 {
            let step=field(&values,"step")?;
            let end=usize::try_from(integer(step.as_array().and_then(|v|v.last()).unwrap_or(&step))?).map_err(err)?;
            let start=end.checked_sub(segment.samples+count).ok_or("Talker sample step underflow")?;
            // The original history join is authoritative (e.g. cold/reset).
            if segment.samples==0 {segment.prefill=start;}
            else if start!=segment.prefill {return Err("Talker sample position changed".into());}
            segment.samples+=count;
        }
        let raw=field(&values,"audio_codes")?;
        let mut codes=Vec::new();
        if !raw.is_null() {
            let rows=raw.as_array().ok_or("audio codes must be rows")?;
            if rows.is_empty() {
                // A zero-row server slice carries no codec or history step.
            } else if rows.iter().all(|v|!v.is_array()) {
                // Old 1-D output is one codebook row, not N codec frames.
                if rows.len()!=1 {return Err("MiniCPM audio code width must be one".into());}
                let code=integer(&rows[0])?;if code>=0 {codes.push(code);}
            } else {for row in rows {
                let row=row.as_array().filter(|r|r.len()==1).ok_or("MiniCPM audio code width must be one")?;
                let code=integer(&row[0])?;if code>=0 {codes.push(code);}
            }}
        }
        segment.rows+=codes.len();state.history=Some(segment.prefill+segment.rows);
        state.recent.extend(codes.iter().copied());
        if state.recent.len()>16 {state.recent.drain(..state.recent.len()-16);}
        let finished=field(&values,"finish")?.as_bool().unwrap_or(false);
        let chunks=state.chunks.push(codes,finished && segment.final_segment).map_err(err)?;
        if finished && segment.final_segment && chunks.is_empty() && state.sequence==0 {return Err("Talker generation produced no audio codes".into());}
        let mut frames=Vec::new();
        for chunk in chunks {
            let rows=chunk.rows.len();
            let mut fields=graph_output::fields(json!({"sequence_no":state.sequence,"is_final":chunk.final_chunk,
                "frame_count":rows,"generation_id":segment.generation,
                "decoder_context":json!({"reference_audio":segment.context.get("reference_audio")}).to_string(),
                "decoder_metadata":json!({"generation_id":segment.generation,"thinker_step":segment.context.get("thinker_step"),
                    "talker_step":segment.prefill+segment.rows}).to_string()}).as_object().unwrap().clone()).map_err(err)?;
            let mut tensor=typed(json!(chunk.rows.into_iter().map(|id|vec![id]).collect::<Vec<_>>()),vec![rows,1],"torch.int64");
            tensor["__omni_transport_adapter_v1__"]=json!("omni.tensor-meta/v1");
            fields.insert("audio_codes".into(),json!([tensor]));state.sequence+=1;frames.push(fields);
        }
        Ok(BusinessReply::Frames(frames))
    }
    fn cleanup(&self,call:BusinessCall)->Result<BusinessReply> {
        let mut states=self.states.lock().unwrap();
        match call {
            BusinessCall::Finish {activation,cancelled}=>{if let Some(segment)=states.segments.remove(&activation) {
                if cancelled || segment.final_segment {states.generations.remove(&segment.generation);}
            }},
            BusinessCall::Release {context}=>{
                states.generations.retain(|_,state|state.request!=context["request"]);
                let retained=states.generations.keys().cloned().collect::<std::collections::BTreeSet<_>>();
                states.segments.retain(|_,segment|retained.contains(&segment.generation));
            },
            BusinessCall::Cancel {..}=>{}, // Original Invocation joins in-flight IO before Finish.
            _=>return Err("invalid cleanup call".into()),
        }Ok(BusinessReply::Complete)
    }
}
impl omni_native_runtime::service_abi::Service for TalkerBridge {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let service=self.clone();Box::pin(async move {
            let result=async {
                let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(err)?;
                if request.version!=1{return Err("unsupported business protocol version".into());}
                let resources=service.resources.clone().ok_or("native output service absent")?;
                let graph_request=match &request.call {BusinessCall::Prepare {context,..}=>Some(context["request"].clone()),_=>None};
                let call=match request.call {
                    BusinessCall::Prepare {activation,context,input}=>{
                        let mut fields=input_fields(input)?;
                        let hidden=fields.remove("tts_hidden_states").ok_or("missing hidden tensor")?;
                        let mut values=resources.materialize(fields).await.map_err(err)?;
                        values["tts_hidden_states"]=hidden;
                        BusinessCall::Prepare {activation,context,input:values}
                    },
                    BusinessCall::Output {activation,fields}=>{
                        let fields=service.resources.as_ref().ok_or("native output service absent")?.materialize(fields).await.map_err(err)?;
                        BusinessCall::Output {activation,fields:object(fields)?}
                    },call=>call,
                };
                let mut reply=omni_native_runtime::task::submit_cpu(move||match call {
                    BusinessCall::Prepare {activation,context,input}=>service.prepare(activation,context["request"].clone(),object(input)?),
                    BusinessCall::Output {activation,fields}=>service.output(&activation,fields),
                    call=>service.cleanup(call),
                }).map_err(err)?.await.ok_or("business worker stopped")??;
                if let (Some(request),BusinessReply::Input(input))=(graph_request,&mut reply) {
                    // Upload typed rows through the original MM service. Hidden
                    // payload stays behind its source grant, even for long
                    // non-streaming Thinker outputs; no tensor-to-JSON readback.
                    let values=input["value"].as_object_mut().ok_or("invalid prepared fields")?;
                    let mut fields=BTreeMap::new();
                    for name in ["modality_emb","minicpm_talker_text_token_ids","minicpm_talker_thinker_hidden","minicpm_talker_input_mode"] {
                        let parts=values.remove(name).ok_or("missing prepared tensor")?;
                        fields.insert(name.into(),parts.as_array().ok_or("invalid prepared tensor parts")?.iter()
                            .map(|p|serde_json::from_value(p["value"].clone()).map_err(err)).collect::<Result<Vec<_>>>()?);
                    }
                    let joined=resources.concatenate_rows(omni_flow_data_flow_v2::sdk::output::ConcatenateRows {shapes:Default::default(),row_selection:Default::default(),
                        version:1,operation:"concatenate_rows".into(),request:request["gc_id"].as_str().ok_or("missing gc_id")?.into(),
                        session:Some(request["session_id"].as_str().ok_or("missing session_id")?.into()),fields,
                        dtypes:BTreeMap::from([("minicpm_talker_thinker_hidden".into(),omni_flow_data_flow_v2::weight_share::Dtype::Bf16)]),
                    }).await.map_err(err)?;
                    for (name,parts) in joined {
                        let parts=parts.as_array().ok_or("invalid completed tensor")?.iter().map(|part|{
                            let meta:omni_flow_data_flow_v2::sdk::metadata::MetaInfo=serde_json::from_value(part["value"].clone()).map_err(err)?;
                            Ok(json!({"__omni_transport_adapter_v1__":"omni.allocation-info/v1","value":meta.allocation}))
                        }).collect::<Result<Vec<_>>>()?;
                        values.insert(name,Value::Array(parts));
                    }
                }
                Ok(reply)
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}

#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_minicpmo_bridge_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    fn thinker_service<'py>(py:Python<'py>,chunk:usize,streaming:bool,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let mut service=ThinkerBridge::new(chunk,streaming).map_err(pyo3::exceptions::PyValueError::new_err)?;
        service.resources=Some(omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into()));
        let exported=omni_native_runtime::service_abi::ExportedService::new(Arc::new(service));
        pyo3::types::PyCapsule::new_with_destructor(py,exported,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    #[pyfunction]
    fn talker_service<'py>(py:Python<'py>,config:&str,resources:&Bound<'_,pyo3::types::PyCapsule>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let config:TalkerConfig=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let mut service=TalkerBridge::new(config).map_err(pyo3::exceptions::PyValueError::new_err)?;
        service.resources=Some(omni_flow_data_flow_v2::sdk::output::OutputBridge::new(
            omni_native_runtime::bindings::service_abi::import_capsule(resources)?,"cpu".into()));
        pyo3::types::PyCapsule::new_with_destructor(py,omni_native_runtime::service_abi::ExportedService::new(Arc::new(service)),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    module.add_function(wrap_pyfunction!(talker_service,module)?)?;
    module.add_function(wrap_pyfunction!(thinker_service,module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_bridge_controls_preserve_single_occurrence_semantics() {
        let context=json!({"request":{"session_id":"s","gc_id":"g"}});
        for value in [json!({"audio_enabled":true,"generation_id":"actual-turn"}),
            json!("{\"audio_enabled\":true,\"generation_id\":\"actual-turn\"}"),
            json!({"__omni_transport_adapter_v1__":"omni.allocation-info/v1",
                "value":{"source":null,"is_tensor":false,"value":{"audio_enabled":true,"generation_id":"actual-turn"}}})] {
            for extras in [true,false] {
                let input=if extras {json!({"kind":"grouped","value":{"extras":{"input_extra_infos":[value]},"groups":[]}})}
                    else {json!({"kind":"grouped","value":{"extras":{},"groups":[{"input_extra_infos":[value]}]}})};
                let state=Bridge::new(context.clone(),&input,8,true).unwrap();
                assert!(state.audio);assert_eq!(state.generation,"actual-turn");
            }
        }
        let input=|values:Value|json!({"kind":"grouped","value":{"extras":{},"groups":[{"input_extra_infos":values}]}});
        assert!(extra(&input(json!([]))).unwrap().is_empty());
        assert!(extra(&input(json!([{},{}]))).is_err());
        assert!(extra(&input(json!([{"__omni_transport_adapter_v1__":"omni.allocation-info/v1",
            "value":{"source":{"authority":"not-inline"},"value":{}}}]))).is_err());
        // A mapping business array is not an occurrence list.
        assert!(extra(&json!({"kind":"mapping","value":{"input_extra_infos":[{}]}})).is_err());
    }
    #[test]
    fn visual_totals_consume_only_redundant_business_metadata() {
        for (image,video) in [(0,0),(1,0),(0,2),(2,3)] {
            for grouped in [false,true] {
                let field=|n:u64|if grouped {json!([{"__omni_transport_adapter_v1__":"omni.allocation-info/v1",
                    "value":{"source":null,"is_tensor":true,"value":n,"shape":[]}}])}else{json!(n)};
                let values=json!({"image_count":field(image),"video_count":field(video),"visual_count":field(image+video),
                    "audio_count":field(2),"unknown":field(7),"image_emb":{"source":"original-owner"}});
                let mut input=if grouped {json!({"kind":"grouped","value":{"groups":[values],"extras":{}}})}
                    else {json!({"kind":"mapping","value":values})};
                consume_visual_totals(&mut input).unwrap();
                let fields=if grouped {&input["value"]["groups"][0]}else{&input["value"]};
                assert!(fields.get("image_count").is_none());assert!(fields.get("video_count").is_none());
                assert_eq!(fields["visual_count"],field(image+video));assert_eq!(fields["audio_count"],field(2));
                assert_eq!(fields["unknown"],field(7));assert_eq!(fields["image_emb"]["source"],"original-owner");
            }
        }
    }
    #[test]
    fn invalid_visual_totals_fail_before_business_activation_and_do_not_mutate_input() {
        for values in [json!({"image_count":1}),json!({"image_count":1,"video_count":1,"visual_count":1}),
            json!({"image_count":-1,"video_count":0,"visual_count":0}),
            json!({"image_count":true,"video_count":0,"visual_count":1}),
            json!({"image_count":1.5,"video_count":0,"visual_count":1}),
            json!({"image_count":u64::MAX,"video_count":1,"visual_count":0}),
            json!({"image_count":u64::MAX,"video_count":1}),
            json!({"image_count":{"__omni_transport_adapter_v1__":"omni.allocation-info/v1",
                "value":{"source":{"authority":"must-not-read"},"value":0}},"video_count":0,"visual_count":0})] {
            let input=json!({"kind":"mapping","value":values});let mut changed=input.clone();
            assert!(consume_visual_totals(&mut changed).is_err());assert_eq!(changed,input);
            let service=ThinkerBridge::new(8,true).unwrap();
            let request=BusinessRequest {version:1,call:BusinessCall::Prepare {activation:"bad".into(),
                context:json!({"request":{"session_id":"s","gc_id":"g"}}),input}};
            let error=service.apply(&serde_json::to_vec(&request).unwrap()).err().expect("invalid counts rejected");
            assert!(error.contains("count")||error.contains("inline JSON"),"unexpected rejection: {error}");
            assert!(service.states.lock().unwrap().is_empty());
        }
        let mut repeated=json!({"kind":"grouped","value":{"groups":[{"image_count":[1,2]}],"extras":{}}});
        assert!(consume_visual_totals(&mut repeated).is_err());
        let mut duplicate=json!({"kind":"grouped","value":{"groups":[{"image_count":[0]},{"image_count":[0]}],"extras":{}}});
        assert!(consume_visual_totals(&mut duplicate).is_err());
    }
    fn bridge(chunk:usize,streaming:bool)->Bridge {
        Bridge::new(json!({"request":{"session_id":"s","gc_id":"g"}}),
            &json!({"kind":"mapping","value":{"input_extra_infos":{"audio_enabled":true,"tts_end_token_ids":[99]}}}),chunk,streaming).unwrap()
    }
    fn frame(tokens:&[i64],start:usize,finished:bool)->Map<String,Value> {
        let mut fields=graph_output::fields(json!({"output_tokens":tokens,"step":[start+tokens.len()],"finish":finished,
            "hidden_content":{"binding":"model","output":"last-hidden/decode-input-v1","ids":(start..start+tokens.len()).collect::<Vec<_>>()}}).as_object().unwrap().clone()).unwrap();
        fields.insert("thinker_hidden_states".into(),json!([{"__omni_transport_adapter_v1__":"omni.tensor-meta/v1",
            "value":{"shape":[tokens.len(),2],"dtype":"torch.float32","device":"cpu","source":null,"is_tensor":true,
                "value":(start..start+tokens.len()).map(|i|vec![i as f32,i as f32+0.5]).collect::<Vec<_>>()}}]));
        fields
    }
    #[test]
    fn shift_crosses_chunks_and_stop_supplies_last_text_hidden() {
        let mut state=bridge(2,true);
        let out=state.output(frame(&[10,11,12],0,false)).unwrap();
        assert_eq!(field(&out[0],"tts_token_ids").unwrap(),json!([10,11]));
        assert_eq!(out[0]["tts_hidden_states"][0]["value"]["value"],json!([[1.,1.5],[2.,2.5]]));
        let out=state.output(frame(&[99],3,true)).unwrap();
        assert_eq!(field(&out[0],"tts_token_ids").unwrap(),json!([12]));
        assert_eq!(out[0]["tts_hidden_states"][0]["value"]["value"],json!([[3.,3.5]]));
        let context=object(field(&out[0],"tts_context").unwrap()).unwrap();
        assert_eq!(context["hidden_content"]["ids"],json!([3]));
        assert_eq!(field(&out[0],"bridge_sequence_no").unwrap(),1);
        assert_eq!(field(&out[0],"bridge_is_final").unwrap(),true);
    }
    #[test]
    fn length_stop_drops_unfed_token_and_exact_boundary_closes_empty() {
        let mut state=bridge(2,true);
        state.output(frame(&[10,11,12],0,false)).unwrap();
        let out=state.output(graph_output::fields(json!({"finish":true,"step":3}).as_object().unwrap().clone()).unwrap()).unwrap();
        assert_eq!(field(&out[0],"tts_token_ids").unwrap(),json!([]));
        assert_eq!(out[0]["tts_token_ids"][0]["value"]["dtype"],"torch.int64");
        assert_eq!(out[0]["tts_hidden_states"][0]["value"]["shape"],json!([0,2]));
        assert_eq!(field(&out[0],"bridge_is_final").unwrap(),true);
        let mut state=bridge(2,false);
        let out=state.output(frame(&[10,11,12],0,true)).unwrap();
        assert_eq!(field(&out[0],"tts_token_ids").unwrap(),json!([10,11]));
    }
    #[test]
    fn hidden_source_changes_and_missing_stop_row_fail() {
        let mut state=bridge(2,true);state.output(frame(&[10],0,false)).unwrap();
        let mut second=frame(&[99],1,true);
        second["hidden_content"][0]["value"]["value"]["binding"]=json!("different");
        assert!(state.output(second).unwrap_err().contains("binding changed"));
        let mut state=bridge(2,true);state.output(frame(&[10],0,false)).unwrap();
        assert!(state.output(graph_output::fields(json!({"output_tokens":[99],"finish":true,"step":2}).as_object().unwrap().clone()).unwrap()).unwrap_err().contains("stop-step"));
    }
    #[test]
    fn original_control_identity_drives_prepare_finish_and_idle_cleanup() {
        let service=ThinkerBridge::new(2,true).unwrap();
        let call=|call|service.apply(&serde_json::to_vec(&BusinessRequest {version:1,call}).unwrap());
        let context=json!({"request":{"session_id":"s","gc_id":"g"}});
        call(BusinessCall::Cancel {activation:"a".into()}).unwrap();
        call(BusinessCall::Prepare {activation:"a".into(),context:context.clone(),input:json!({"kind":"mapping","value":{}})}).unwrap();
        call(BusinessCall::Finish {activation:"a".into(),cancelled:true}).unwrap();
        call(BusinessCall::Finish {activation:"a".into(),cancelled:true}).unwrap();
        assert!(service.states.lock().unwrap().is_empty());
        call(BusinessCall::Prepare {activation:"b".into(),context:context.clone(),input:json!({"kind":"mapping","value":{}})}).unwrap();
        call(BusinessCall::Release {context}).unwrap();
        assert!(service.states.lock().unwrap().is_empty());
    }
}

#[cfg(test)]
mod talker_tests {
    use super::*;
    fn service()->TalkerBridge {TalkerBridge::new(TalkerConfig {thinker_width:2,talker_width:3,text_vocab:100,
        text_eos:90,audio_bos:91,context:64,segment_budget:20,chunk:2,initial_chunk:0,stream_interval:8}).unwrap()}
    fn request()->Value {json!({"gc_id":"g","session_id":"s"})}
    fn input(seq:usize,final_segment:bool)->Map<String,Value> {json!({"bridge_generation_id":"speech","bridge_sequence_no":seq,
        "bridge_is_final":final_segment,"tts_token_ids":[7,8],"tts_hidden_states":[[1.,2.],[3.,4.]],
        "tts_context":{"hidden_content":{"binding":"resource-v1","output":"last-hidden/decode-input-v1","ids":[101,102]},
            "thinker_step":10,"talker_request_step":0,"codec_chunk_frames":2}}).as_object().unwrap().clone()}
    fn prepared(reply:BusinessReply)->Map<String,Value> {let BusinessReply::Input(v)=reply else{panic!("input reply")};v["value"].as_object().unwrap().clone()}
    fn frames(reply:BusinessReply)->Vec<Map<String,Value>> {let BusinessReply::Frames(v)=reply else{panic!("frames reply")};v}
    #[test]
    fn conditioning_matches_python_hash_layout_and_sampling() {
        let service=service();let fields=prepared(service.prepare("a".into(),request(),input(0,false)).unwrap());
        assert_eq!(field(&fields,"hash_id").unwrap(),7265654919823972863i64);
        assert_eq!(field(&fields,"minicpm_talker_text_token_ids").unwrap(),json!([7,8,91]));
        assert_eq!(field(&fields,"minicpm_talker_input_mode").unwrap(),json!([1,1,2]));
        let parts=fields["minicpm_talker_thinker_hidden"].as_array().unwrap();
        assert_eq!(parts.len(),2); // Resource service appends boundary rows.
        assert_eq!(parts[0]["value"]["value"],json!([[1.,2.],[3.,4.]]));
        assert_eq!(parts[1]["value"]["value"],json!([[0.,0.]]));
        assert_eq!(parts[1]["value"]["dtype"],"torch.bfloat16");
        assert_eq!(fields["modality_emb"][0]["value"]["shape"],json!([3,3]));
        let sampling=object(field(&fields,"sampling_params").unwrap()).unwrap();
        assert_eq!(sampling["max_new_tokens"],20);assert_eq!(sampling["stream_interval"],2);
        assert_eq!(sampling["sampling_seed"],42);assert_eq!(sampling["stop_token_ids"],json!([6561]));
        let source=&input(0,false)["tts_context"]["hidden_content"];
        assert_ne!(condition_hash(&[7,8],source,false).unwrap(),condition_hash(&[7,8],source,true).unwrap());
        assert!(condition_hash(&[7],source,false).is_err());
    }
    #[test]
    fn segments_share_one_codec_stream_and_eos_never_advances_history() {
        let service=service();service.prepare("a".into(),request(),input(0,false)).unwrap();
        let out=frames(service.output("a",json!({"output_tokens":[1,2,6561],"step":[4,5,6],"audio_codes":[[1],[2],[-1]],"finish":true}).as_object().unwrap().clone()).unwrap());
        assert!(out.is_empty());
        service.cleanup(BusinessCall::Finish {activation:"a".into(),cancelled:false}).unwrap();
        let fields=prepared(service.prepare("b".into(),request(),input(1,true)).unwrap());
        assert_eq!(field(&fields,"request_step").unwrap(),5);
        assert_eq!(field(&fields,"minicpm_talker_text_token_ids").unwrap(),json!([7,8,90,91]));
        let extra=object(field(&fields,"input_extra_infos").unwrap()).unwrap();
        assert_eq!(extra["tts_prior_audio_tokens"],json!([1,2]));
        let out=frames(service.output("b",json!({"output_tokens":[3,6561],"step":[10,11],"audio_codes":[[3],[-1]],"finish":true}).as_object().unwrap().clone()).unwrap());
        assert_eq!(out.len(),2);assert_eq!(field(&out[0],"audio_codes").unwrap(),json!([[1],[2]]));
        assert_eq!(field(&out[1],"audio_codes").unwrap(),json!([[3]]));
        assert_eq!(field(&out[0],"is_final").unwrap(),false);assert_eq!(field(&out[1],"is_final").unwrap(),true);
        assert_eq!(field(&out[1],"sequence_no").unwrap(),1);
        let metadata=object(field(&out[1],"decoder_metadata").unwrap()).unwrap();assert_eq!(metadata["talker_step"],10);
        service.cleanup(BusinessCall::Finish {activation:"b".into(),cancelled:false}).unwrap();
        assert!(service.states.lock().unwrap().generations.is_empty());
    }
    #[test]
    fn invalid_prepare_is_transactional_and_idle_release_cleans_business_state() {
        let service=service();let mut invalid=input(0,false);invalid["tts_token_ids"]=json!([100,8]);
        assert!(service.prepare("a".into(),request(),invalid).is_err());
        assert!(service.states.lock().unwrap().generations.is_empty());
        service.prepare("a".into(),request(),input(0,false)).unwrap();
        assert!(service.prepare("b".into(),request(),input(1,true)).is_err());
        service.cleanup(BusinessCall::Cancel {activation:"a".into()}).unwrap();
        assert_eq!(service.states.lock().unwrap().segments.len(),1,"signal must not discard in-flight business state");
        service.cleanup(BusinessCall::Finish {activation:"a".into(),cancelled:true}).unwrap();
        service.cleanup(BusinessCall::Finish {activation:"a".into(),cancelled:true}).unwrap();
        assert!(service.states.lock().unwrap().generations.is_empty());
        service.prepare("b".into(),request(),input(0,false)).unwrap();
        service.cleanup(BusinessCall::Finish {activation:"b".into(),cancelled:false}).unwrap();
        service.cleanup(BusinessCall::Release {context:json!({"request":request()})}).unwrap();
        assert!(service.states.lock().unwrap().generations.is_empty());
    }
    #[test]
    fn decoder_metadata_preserves_reference_and_cumulative_segment_cursor() {
        let service=service();let mut values=input(0,true);
        values["tts_context"]["reference_audio"]=json!("/tmp/reference.wav");
        values["tts_context"]["codec_chunk_frames"]=json!(2);
        service.prepare("a".into(),request(),values).unwrap();
        let out=frames(service.output("a",json!({"output_tokens":[1,2,3],"step":[5,6,7],"audio_codes":[[1],[2],[3]]}).as_object().unwrap().clone()).unwrap());
        assert_eq!(field(&out[0],"frame_count").unwrap(),2);
        assert_eq!(object(field(&out[0],"decoder_metadata").unwrap()).unwrap()["talker_step"],7);
        let out=frames(service.output("a",json!({"output_tokens":[4,6561],"step":[8,9],"audio_codes":[[4],[-1]],"finish":true}).as_object().unwrap().clone()).unwrap());
        assert_eq!(field(&out[0],"audio_codes").unwrap(),json!([[3],[4]]));
        assert_eq!(object(field(&out[0],"decoder_context").unwrap()).unwrap()["reference_audio"],"/tmp/reference.wav");
        assert_eq!(object(field(&out[0],"decoder_metadata").unwrap()).unwrap()["talker_step"],8);
        let invalid_service=TalkerBridge::new(service.config.clone()).unwrap();let mut values=input(0,true);values["tts_context"]["codec_chunk_frames"]=json!(0);
        assert!(invalid_service.prepare("a".into(),request(),values).is_err());
    }
    #[test]
    fn exhausted_context_and_empty_final_fail_without_fake_audio() {
        let service=service();let mut values=input(0,true);values["tts_context"]["talker_request_step"]=json!(60);
        assert!(service.prepare("a".into(),request(),values).is_err());
        service.prepare("a".into(),request(),input(0,true)).unwrap();
        assert!(service.output("a",json!({"audio_codes":[[-1]],"finish":true}).as_object().unwrap().clone()).is_err());
    }
}
