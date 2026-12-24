//! Public generation fields. This cursor owns only accepted output identities
//! and decoded text; resource publication and graph ACKs remain separate fences.
use serde_json::{json, Map, Value};
use std::{collections::BTreeMap, io};
use std::io::Result;

pub type Fields = Map<String, Value>;
#[derive(Clone, Copy)]
pub struct Policy {
    pub prefill: usize,
    pub max_new_tokens: i64,
    pub prefill_role: bool,
    pub intermediate: bool,
    pub suppress_sample: bool,
}
pub struct Emission {
    policy: Policy,
    ids: Vec<i64>,
    text: String,
    step: usize,
    triggers: BTreeMap<i64, String>,
}
pub struct Update {
    pub frame: Option<Fields>,
    pub text: String,
    pub step: usize,
    pub finish_merged: bool,
    pub triggered: Option<(String, i64)>,
    pub completion: Option<Fields>,
}
impl Update {
    /// A native-only caller with no compute fields can assemble directly.
    pub fn into_frame(mut self) -> Option<Fields> {
        if let (Some(frame), Some(completion)) = (&mut self.frame, self.completion) {
            frame.extend(completion);
        }
        self.frame
    }
}
impl Emission {
    pub fn new(policy: Policy) -> Self {
        Self {
            step: policy.prefill,
            policy,
            ids: Vec::new(),
            text: String::new(),
            triggers: BTreeMap::new(),
        }
    }
    pub fn with_triggers(policy: Policy, triggers: BTreeMap<i64, String>) -> Self {
        Self {
            triggers,
            ..Self::new(policy)
        }
    }
    pub fn ids(&self) -> &[i64] {
        &self.ids
    }
    pub fn step(&self) -> usize {
        self.step
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    /// Python's legacy text slicing counts Unicode codepoints, not UTF-8 bytes.
    /// Detokenizers may revise a prefix; preserve its historical length-based
    /// slicing instead of rejecting a valid engine update.
    pub fn observe(
        &mut self,
        ids: Vec<i64>,
        step: usize,
        text: Option<&str>,
        finished: bool,
        triggered: bool,
    ) -> io::Result<Update> {
        let expected = self
            .step
            .checked_add(ids.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "emission step overflow"))?;
        if step != expected || (self.policy.suppress_sample && !ids.is_empty()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "emission differs from accepted token boundaries",
            ));
        }
        let hit = ids
            .iter()
            .find_map(|id| self.triggers.get(id).map(|field| (*id, field.clone())));
        let triggered = triggered || hit.is_some();
        let finished = finished || hit.is_some();
        let text = text.unwrap_or(&self.text).to_owned();
        let delta: String = text.chars().skip(self.text.chars().count()).collect();
        let mut frame = if ids.is_empty() {
            if !self.policy.suppress_sample && !self.policy.prefill_role && !delta.is_empty() {
                Some(Map::from_iter([("output_text".into(), json!(delta))]))
            } else {
                None
            }
        } else {
            let steps: Vec<usize> = (self.step + 1..=step).collect();
            let mut fields = Map::from_iter([
                ("output_text".into(), json!(delta)),
                ("output_tokens".into(), json!(ids)),
                ("step".into(), json!(steps)),
            ]);
            if self.policy.prefill_role {
                if self.policy.max_new_tokens > 1 {
                    fields.insert(
                        "max_new_tokens".into(),
                        json!(self.policy.max_new_tokens - 1),
                    );
                }
                fields.insert("prefill_len".into(), json!(step));
            } else {
                let consumed = step - self.policy.prefill;
                let remaining = i128::from(self.policy.max_new_tokens) - consumed as i128;
                fields.insert("max_new_tokens".into(), json!(remaining.max(0) as u64));
            }
            Some(fields)
        };
        if let Some((id, field)) = &hit {
            frame
                .as_mut()
                .expect("trigger has token rows")
                .insert(field.clone(), json!(id));
        }
        let had_ids = !ids.is_empty();
        self.ids.extend(ids);
        self.step = step;
        self.text = text.clone();
        let mut completion_fields = None;
        let finish_merged = if had_ids && (finished || triggered) {
            let (completion, merged) = self.completion(finished, triggered);
            completion_fields = Some(completion);
            merged
        } else {
            false
        };
        Ok(Update {
            frame,
            text,
            step,
            finish_merged,
            triggered: hit.map(|(id, field)| (field, id)),
            completion: completion_fields,
        })
    }
    /// Business trigger adaptation may happen after a base frame is built.
    /// It changes the public finish contract, never the token/history cursor.
    pub fn completion(&self, finished: bool, triggered: bool) -> (Fields, bool) {
        let mut fields = Fields::new();
        self.complete_fields(&mut fields);
        let merged =
            finished && !self.policy.prefill_role && !self.policy.intermediate && !triggered;
        if (self.policy.prefill_role && finished) || merged {
            fields.insert("finish".into(), json!(true));
        }
        (fields, merged)
    }
    pub fn complete_fields(&self, fields: &mut Fields) {
        fields.insert("full_output_tokens".into(), json!(self.ids));
        fields.insert("full_output_text".into(), json!(self.text));
    }
    pub fn terminal(&self) -> Fields {
        let mut fields = Map::from_iter([
            ("finish".into(), json!(true)),
            ("step".into(), json!(self.step)),
        ]);
        if self.policy.prefill_role {
            fields.insert("prefill_len".into(), json!(self.step));
        } else {
            self.complete_fields(&mut fields);
        }
        fields
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> Policy {
        Policy {
            prefill: 7,
            max_new_tokens: 5,
            prefill_role: false,
            intermediate: false,
            suppress_sample: false,
        }
    }
    #[test]
    fn decode_batches_and_text_only_terminal_keep_independent_progress() {
        let mut state = Emission::new(policy());
        let first = state
            .observe(vec![20, 21], 9, Some("你🙂"), false, false)
            .unwrap();
        assert_eq!(first.frame.unwrap()["step"], json!([8, 9]));
        let next = state
            .observe(vec![22], 10, Some("你🙂好"), false, false)
            .unwrap()
            .frame
            .unwrap();
        assert_eq!(next["output_text"], json!("好"));
        assert_eq!(next["max_new_tokens"], json!(2));
        let tail = state
            .observe(vec![], 10, Some("你🙂好！"), true, false)
            .unwrap();
        assert!(!tail.finish_merged);
        assert_eq!(
            tail.frame.unwrap(),
            Map::from_iter([("output_text".into(), json!("！"))])
        );
        assert_eq!(state.terminal()["full_output_tokens"], json!([20, 21, 22]));
        assert_eq!(state.terminal()["full_output_text"], json!("你🙂好！"));
    }
    #[test]
    fn prefill_handoff_keeps_sample_and_kv_frontiers_distinct() {
        let mut p = policy();
        p.prefill_role = true;
        let mut state = Emission::new(p);
        let frame = state
            .observe(vec![20], 8, None, true, false)
            .unwrap()
            .into_frame()
            .unwrap();
        assert_eq!(frame["prefill_len"], json!(8));
        assert!(!frame.contains_key("kv_prefix_len"),"the input boundary belongs to the post-fence graph output");
        assert_eq!(frame["max_new_tokens"], json!(4));
        assert_eq!(frame["finish"], json!(true));
        assert_eq!(state.terminal()["step"], json!(8));
        assert!(!state.terminal().contains_key("kv_prefix_len"));
    }
    #[test]
    fn invalid_boundary_is_transactional_and_suppression_never_emits_samples() {
        let mut state = Emission::new(policy());
        assert!(state
            .observe(vec![1], 9, Some("bad"), false, false)
            .is_err());
        assert_eq!(state.step(), 7);
        assert!(state.ids().is_empty());
        assert_eq!(state.text(), "");
        let mut p = policy();
        p.suppress_sample = true;
        let mut state = Emission::new(p);
        assert!(state.observe(vec![1], 8, None, false, false).is_err());
        assert!(state
            .observe(vec![], 7, Some("ignored"), true, false)
            .unwrap()
            .frame
            .is_none());
    }
    #[test]
    fn terminal_batch_and_trigger_keep_finish_contracts() {
        for triggered in [false, true] {
            let mut state = Emission::new(policy());
            let result = state.observe(vec![1], 8, None, true, triggered).unwrap();
            assert_eq!(result.finish_merged, !triggered);
            let frame = result.into_frame().unwrap();
            assert_eq!(frame.contains_key("finish"), !triggered);
            assert_eq!(frame["full_output_tokens"], json!([1]));
        }
    }
}


/// Row chunking shared by native streaming audio consumers. Rows can be owned
/// values or views retaining an existing tensor owner; no tensor copy or MM
/// lifecycle is introduced here. Keep one full chunk until the next row proves
/// it non-final, so a final boundary never requires an empty decoder tensor.
pub struct RowChunks<T> {
    size:usize,next:usize,following:usize,
    pending:std::collections::VecDeque<T>,ready:Option<Vec<T>>,finished:bool,
}
#[derive(Debug,PartialEq,Eq)]
pub struct RowChunk<T> {pub rows:Vec<T>,pub final_chunk:bool}
impl<T> RowChunks<T> {
    pub fn new(size:usize,initial:usize,align_initial:bool)->io::Result<Self> {
        if size==0 {return Err(io::Error::new(io::ErrorKind::InvalidInput,"chunk size must be positive"));}
        let next=if initial==0 {size}else{initial.min(size)};
        Ok(Self {size,next,following:if align_initial && next<size {size-next}else{size},
            pending:Default::default(),ready:None,finished:false})
    }
    pub fn pending_rows(&self)->usize {self.pending.len()+self.ready.as_ref().map_or(0,Vec::len)}
    pub fn push(&mut self,rows:Vec<T>,final_chunk:bool)->io::Result<Vec<RowChunk<T>>> {
        if self.finished {return Err(io::Error::new(io::ErrorKind::InvalidInput,"row stream already finished"));}
        let mut out=Vec::new();
        if !rows.is_empty() {
            if let Some(rows)=self.ready.take() {out.push(RowChunk {rows,final_chunk:false});}
            self.pending.extend(rows);
        }
        while self.pending.len()>=self.next {
            let rows=self.pending.drain(..self.next).collect();
            self.next=self.following;self.following=self.size;
            if self.pending.is_empty() {self.ready=Some(rows);}
            else {out.push(RowChunk {rows,final_chunk:false});}
        }
        if final_chunk {
            if let Some(rows)=self.ready.take() {out.push(RowChunk {rows,final_chunk:self.pending.is_empty()});}
            if !self.pending.is_empty() {out.push(RowChunk {rows:self.pending.drain(..).collect(),final_chunk:true});}
            self.finished=true;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod row_chunk_tests {
    use super::*;
    #[test] fn arbitrary_batches_preserve_grid_and_one_final_nonempty_chunk() {
        for batch in 1..=12 {
            let mut chunks=RowChunks::new(5,2,true).unwrap();let mut output=Vec::new();
            let rows=(0..17).collect::<Vec<_>>();
            for values in rows.chunks(batch) {output.extend(chunks.push(values.to_vec(),false).unwrap());}
            output.extend(chunks.push(vec![],true).unwrap());
            assert_eq!(output.iter().map(|c|c.rows.len()).collect::<Vec<_>>(),vec![2,3,5,5,2]);
            assert_eq!(output.iter().flat_map(|c|c.rows.iter().copied()).collect::<Vec<_>>(),rows);
            assert_eq!(output.iter().filter(|c|c.final_chunk).count(),1);
            assert!(output.last().unwrap().final_chunk);assert_eq!(chunks.pending_rows(),0);
        }
    }
    #[test] fn exact_boundary_waits_for_real_terminal_and_owns_rows_until_then() {
        let mut chunks=RowChunks::new(2,0,false).unwrap();
        assert!(chunks.push(vec![1,2],false).unwrap().is_empty());
        assert!(chunks.push(vec![],false).unwrap().is_empty());
        assert_eq!(chunks.pending_rows(),2);
        assert_eq!(chunks.push(vec![],true).unwrap(),vec![RowChunk {rows:vec![1,2],final_chunk:true}]);
        assert!(chunks.push(vec![3],false).is_err());
    }
}

/// A derived output reference identifies the input *before* sampling its token.
/// It grants no storage access and does not publish/retain history or KV pages.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentExport {pub source:String,pub target:String,pub output:String}
pub struct ContentCursor {
    chain:omni_flow_data_flow_v2::global_param::sequence::content::ContentPageChain,
    current:u64,
    binding:String,
}
impl ContentCursor {
    pub fn new(chain:omni_flow_data_flow_v2::global_param::sequence::content::ContentPageChain,
        current:u64,binding:String)->io::Result<Self> {
        if binding.is_empty() {return Err(io::Error::new(io::ErrorKind::InvalidInput,"content binding is empty"));}
        Ok(Self {chain,current,binding})
    }
    pub fn advance(&mut self,tokens:&[i64])->io::Result<Vec<u64>> {
        // Preserve the old native cursor's transactional append semantics.
        let mut chain=self.chain.clone();let mut current=self.current;
        let mut ids=Vec::with_capacity(tokens.len());
        for token in tokens {
            ids.push(current);
            chain.append(&[i128::from(*token)]).map_err(|e|io::Error::new(io::ErrorKind::InvalidInput,e.to_string()))?;
            current=*chain.page_ids().last().ok_or_else(||io::Error::other("empty appended content chain"))?;
        }
        self.chain=chain;self.current=current;Ok(ids)
    }
    pub fn reference(&self,output:&str,ids:&[u64])->Value {
        json!({"binding":self.binding,"output":output,"ids":ids})
    }
}

#[cfg(test)]
mod content_tests {
    use super::*;
    use omni_flow_data_flow_v2::global_param::sequence::content::{ContentPageChain,derive_page_ids};
    #[test]
    fn content_cursor_uses_pre_sample_prefix_across_partial_and_full_pages() {
        for prompt in [vec![7i128,8],vec![7,8,9,10]] {
            let mut chain=ContentPageChain::new(4,None).unwrap();chain.append(&prompt).unwrap();
            let mut cursor=ContentCursor::new(chain.clone(),*chain.page_ids().last().unwrap(),"schema".into()).unwrap();
            let tokens=[11,12,13,14,15];let mut expected=Vec::new();let mut rows=prompt;
            for token in tokens {expected.push(*derive_page_ids(&rows,4,None).unwrap().last().unwrap());rows.push(token.into());}
            let mut actual=cursor.advance(&tokens[..2]).unwrap();
            assert!(cursor.advance(&[]).unwrap().is_empty());
            actual.extend(cursor.advance(&tokens[2..]).unwrap());
            assert_eq!(actual,expected);
            assert_eq!(cursor.reference("last-hidden/decode-input-v1",&actual),
                json!({"binding":"schema","output":"last-hidden/decode-input-v1","ids":expected}));
        }
    }
}

/// Common TTS value adapter. Model identity is emitted as decoder metadata only;
/// width, streaming intent and chunk geometry select the shared row contract.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodecConfig {
    pub model_family:String,pub width:usize,pub streaming:bool,pub chunk:usize,
    pub initial:usize,pub align_initial:bool,pub stream_interval:usize,
}
struct CodecStream {
    request:serde_json::Value,generation:String,streaming:bool,
    chunks:Option<RowChunks<Vec<i64>>>,pending:Vec<Vec<i64>>,sequence:usize,
}
#[derive(Clone)]
pub struct CodecService {
    config:CodecConfig,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
    states:std::sync::Arc<std::sync::Mutex<BTreeMap<String,CodecStream>>>,
}
/// Resolve the existing TTS request override; malformed or nonpositive values
/// retain the startup default, matching the Python backend contract.
pub fn request_initial_codec_chunk(extra:&serde_json::Value,configured:usize)->usize {
    CodecService::object(extra.clone())
        .and_then(|extra|extra.get("tts_request").cloned())
        .and_then(CodecService::object)
        .and_then(|request|request.get("initial_codec_chunk_frames").cloned())
        .and_then(|value|crate::sampling::request_budget(&value).ok())
        .filter(|value|*value>0).and_then(|value|usize::try_from(value).ok())
        .unwrap_or(configured)
}
impl CodecService {
    pub fn new(config:CodecConfig,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge)->Result<Self> {
        if config.width==0 || (config.streaming && config.chunk==0) || config.stream_interval==0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,"invalid codec output configuration"));
        }
        Ok(Self {config,resources,states:Default::default()})
    }
    fn object(value:serde_json::Value)->Option<serde_json::Map<String,serde_json::Value>> {
        let value=if let serde_json::Value::String(s)=value {serde_json::from_str(&s).ok()?}else{value};
        value.as_object().cloned()
    }
    fn controls(input:&serde_json::Value)->Result<serde_json::Map<String,serde_json::Value>> {
        let groups=match input["kind"].as_str() {
            Some("mapping")=>vec![&input["value"]],
            Some("grouped")=>input["value"]["groups"].as_array().ok_or_else(||io::Error::other("invalid codec input groups"))?
                .iter().chain(std::iter::once(&input["value"]["extras"])).collect(),
            _=>return Err(io::Error::other("invalid codec input kind")),
        };
        let mut controls=serde_json::Map::new();
        for group in groups {for name in ["sampling_params","input_extra_infos"] {if let Some(value)=group.get(name) {
            let mut value=value.clone();
            while value.as_array().is_some_and(|a|a.len()==1 && a[0].is_array()) {value=value[0].clone();}
            if controls.insert(name.into(),value).is_some(){return Err(io::Error::other("duplicate codec request controls"));}
        }}}
        Ok(controls)
    }
    fn prepare(&self,activation:String,context:serde_json::Value,mut input:serde_json::Value,
        controls:serde_json::Value)->Result<crate::assembly_fields::BusinessReply> {
        use serde_json::{json,Value};use crate::assembly_fields::BusinessReply;
        let extra=Self::object(controls["input_extra_infos"].clone()).unwrap_or_default();
        let request=Self::object(extra.get("tts_request").cloned().unwrap_or(Value::Null));
        let streaming=match request.as_ref().and_then(|r|r.get("stream")) {
            Some(Value::Bool(stream))=>self.config.streaming && *stream,
            Some(_)=>return Err(io::Error::other("TTS stream must be a boolean")),None=>self.config.streaming,
        };
        let initial=request_initial_codec_chunk(&controls["input_extra_infos"],self.config.initial);
        let chunks=if streaming {Some(RowChunks::new(self.config.chunk,initial,self.config.align_initial)?)}else{None};
        if streaming {
            let mut sampling=match &controls["sampling_params"] {
                Value::Null=>serde_json::Map::new(),value=>Self::object(value.clone()).ok_or_else(||io::Error::other("invalid codec sampling parameters"))?,
            };
            let first=if initial==0 {self.config.chunk}else{initial.min(self.config.chunk)};
            if sampling.get("stream_interval").is_none_or(Value::is_null) && self.config.stream_interval>first {
                let mut cadence=first;while self.config.chunk%cadence!=0 {cadence-=1;}
                sampling.insert("stream_interval".into(),json!(cadence));
                let item=json!([{"__omni_transport_adapter_v1__":"omni.allocation-info/v1","value":{
                    "shape":[],"dtype":"str","device":"cpu","source":null,"is_tensor":false,
                    "value":Value::Object(sampling).to_string()}}]);
                if input["kind"]=="mapping" {input["value"]["sampling_params"]=item;}
                else {
                    // Preserve prompt facets and replace only the existing control.
                    for group in input["value"]["groups"].as_array_mut().unwrap(){group.as_object_mut().unwrap().remove("sampling_params");}
                    if input["value"]["extras"].is_null(){input["value"]["extras"]=json!({});}
                    input["value"]["extras"]["sampling_params"]=item;
                }
            }
        }
        let generation=context["user_meta"]["generation_id"].as_str().filter(|s|!s.is_empty())
            .or_else(||context["request"]["gc_id"].as_str()).ok_or_else(||io::Error::other("codec request identity missing"))?.to_owned();
        let mut states=self.states.lock().unwrap();
        if states.contains_key(&activation){return Err(io::Error::other("duplicate codec activation"));}
        states.insert(activation,CodecStream {request:context["request"].clone(),generation,streaming,chunks,
            pending:Vec::new(),sequence:0});
        Ok(BusinessReply::Input(input))
    }
    fn output(&self,activation:&str,values:serde_json::Value)->Result<crate::assembly_fields::BusinessReply> {
        use serde_json::{json,Value};use omni_flow_data_flow_v2::sdk::graph_output;
        let mut states=self.states.lock().unwrap();let state=states.get_mut(activation).ok_or_else(||io::Error::other("unknown codec activation"))?;
        let mut codes=Vec::new();
        if let Some(raw)=values.get("audio_codes").filter(|v|!v.is_null()) {
            let rows=raw.as_array().ok_or_else(||io::Error::other("codec output must contain rows"))?;
            let rows=if !rows.is_empty() && rows.iter().all(|v|!v.is_array()){vec![raw.clone()]}else{rows.clone()};
            for row in rows {
                let row=row.as_array().filter(|r|r.len()==self.config.width).ok_or_else(||io::Error::other("codec output width mismatch"))?;
                let row=row.iter().map(|v|v.as_i64().ok_or_else(||io::Error::other("codec output must contain int64 values"))).collect::<Result<Vec<_>>>()?;
                if row.iter().all(|v|*v>=0){codes.push(row);}
            }
        }
        let finished=values["finish"].as_bool().unwrap_or(false);
        let chunks=if let Some(chunks)=&mut state.chunks {chunks.push(codes,finished)?} else {
            state.pending.extend(codes);
            if finished && !state.pending.is_empty(){vec![RowChunk {rows:std::mem::take(&mut state.pending),final_chunk:true}]}else{vec![]}
        };
        if finished && chunks.is_empty() && state.sequence==0 {return Err(io::Error::other("TTS generation finished without audio codes"));}
        let mut frames=Vec::new();
        for chunk in chunks {
            let rows=chunk.rows.len();
            let mut fields=graph_output::fields(json!({"sequence_no":state.sequence,"is_final":chunk.final_chunk,
                "frame_count":rows,"generation_id":state.generation,
                "decoder_context":json!({"model_family":self.config.model_family,"stream":state.streaming}).to_string()}).as_object().unwrap().clone())
                .map_err(|e|io::Error::other(e.to_string()))?;
            let mut tensor=graph_output::tensor(vec![rows,self.config.width],omni_flow_data_flow_v2::weight_share::Dtype::I64,Value::Null);
            tensor["value"]["value"]=json!(chunk.rows);fields.insert("audio_codes".into(),json!([tensor]));
            state.sequence+=1;frames.push(fields);
        }
        Ok(crate::assembly_fields::BusinessReply::Frames(frames))
    }
}
impl omni_native_runtime::service_abi::Service for CodecService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        use crate::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
        let service=self.clone();Box::pin(async move {
            let result=async {
                let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                if request.version!=1{return Err("unsupported codec service version".into());}
                let resources=service.resources.clone();
                let identity=match &request.call {
                    BusinessCall::Output {activation,..}=>service.states.lock().unwrap().get(activation).map(|s|s.request.clone()),_=>None,
                };
                let (call,controls)=match request.call {
                    BusinessCall::Prepare {activation,context,input}=>{
                        let controls=resources.materialize(Self::controls(&input).map_err(|e|e.to_string())?).await.map_err(|e|e.to_string())?;
                        (BusinessCall::Prepare {activation,context,input},controls)
                    },
                    BusinessCall::Output {activation,mut fields}=>{
                        fields.retain(|name,_|matches!(name.as_str(),"audio_codes"|"finish"));
                        let values=resources.materialize(fields).await.map_err(|e|e.to_string())?;
                        (BusinessCall::Output {activation,fields:Default::default()},values)
                    },call=>(call,serde_json::Value::Null),
                };
                let mut reply=omni_native_runtime::task::submit_business_cpu(move||match call {
                    BusinessCall::Prepare {activation,context,input}=>service.prepare(activation,context,input,controls),
                    BusinessCall::Output {activation,..}=>service.output(&activation,controls),
                    BusinessCall::Finish {activation,..}=>{service.states.lock().unwrap().remove(&activation);Ok(BusinessReply::Complete)},
                    BusinessCall::Cancel {..}=>Ok(BusinessReply::Complete),
                    BusinessCall::Release {context}=>{service.states.lock().unwrap().retain(|_,state|state.request!=context["request"]);Ok(BusinessReply::Complete)},
                }).map_err(str::to_owned)?.await.ok_or("codec worker stopped")?.map_err(|e|e.to_string())?;
                if let BusinessReply::Frames(frames)=&mut reply {
                    let request=identity.as_ref().ok_or("missing codec request owner")?;
                    for frame in frames {
                        let parts=frame["audio_codes"].as_array().ok_or("codec tensor missing")?.iter()
                            .map(|part|serde_json::from_value(part["value"].clone()).map_err(|e|e.to_string())).collect::<std::result::Result<Vec<_>,_>>()?;
                        frame.extend(resources.concatenate_rows(omni_flow_data_flow_v2::sdk::output::ConcatenateRows {shapes:Default::default(),row_selection:Default::default(),
                            version:1,operation:"concatenate_rows".into(),request:request["gc_id"].as_str().ok_or("codec gc_id absent")?.into(),
                            session:Some(request["session_id"].as_str().ok_or("codec session absent")?.into()),
                            fields:BTreeMap::from([("audio_codes".into(),parts)]),dtypes:Default::default(),
                        }).await.map_err(|e|e.to_string())?);
                    }
                }
                Ok::<_,String>(reply)
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}

#[cfg(test)]
mod codec_tests {
    use super::*;
    use crate::assembly_fields::BusinessReply;
    fn service(streaming:bool,initial:usize,interval:usize)->CodecService {
        use omni_native_runtime::service_abi::{Service,ServiceFuture,NativeService,ExportedService};
        struct UnusedIo;
        impl Service for UnusedIo {fn call(&self,_:Vec<u8>)->ServiceFuture {panic!("pure codec tests must not perform IO")}}
        let exported=std::sync::Arc::new(ExportedService::new(std::sync::Arc::new(UnusedIo)));
        let resources=unsafe {NativeService::import(exported.table(),exported.clone())}.unwrap();
        CodecService::new(CodecConfig {model_family:"test".into(),width:2,streaming,chunk:2,initial,
            align_initial:false,stream_interval:interval},omni_flow_data_flow_v2::sdk::output::OutputBridge::new(resources,"cpu".into())).unwrap()
    }
    fn prepare(service:&CodecService,controls:Value)->BusinessReply {
        service.prepare("a".into(),json!({"request":{"gc_id":"g","session_id":"s"},"user_meta":{"generation_id":"speech"}}),
            json!({"kind":"mapping","value":{"sampling_params":"{}","full_text_ids":[1,2]}}),controls).unwrap()
    }
    fn frames(reply:BusinessReply)->Vec<Fields> {let BusinessReply::Frames(frames)=reply else{panic!("expected frames")};frames}
    #[test] fn stream_and_final_only_preserve_rows_and_decoder_context() {
        for stream in [true,false] {for outer in [true,false] {for inner in [true,false] {
            let service=service(true,0,1);
            let request=json!({"stream":stream});let extra=json!({"tts_request":if inner {json!(request.to_string())}else{request}});
            prepare(&service,json!({"input_extra_infos":if outer {json!(extra.to_string())}else{extra}}));
            let mut out=frames(service.output("a",json!({"audio_codes":[[1,2],[3,4]]})).unwrap());
            assert!(out.is_empty());
            out.extend(frames(service.output("a",json!({"audio_codes":[[5,6],[-1,7],[7,8]]})).unwrap()));
            assert_eq!(out.len(),usize::from(stream));
            out.extend(frames(service.output("a",json!({"audio_codes":[[9,10]],"finish":true})).unwrap()));
            assert_eq!(out.len(),if stream{3}else{1});
            let all=out.iter().flat_map(|frame|frame["audio_codes"][0]["value"]["value"].as_array().unwrap().clone()).collect::<Vec<_>>();
            assert_eq!(all,json!([[1,2],[3,4],[5,6],[7,8],[9,10]]).as_array().unwrap().clone());
            for (index,frame) in out.iter().enumerate() {
                assert_eq!(frame["sequence_no"][0]["value"]["value"],index);
                assert_eq!(frame["generation_id"][0]["value"]["value"],"speech");
                let context:Value=serde_json::from_str(frame["decoder_context"][0]["value"]["value"].as_str().unwrap()).unwrap();
                assert_eq!(context,json!({"model_family":"test","stream":stream}));
                assert_eq!(frame["is_final"][0]["value"]["value"],index+1==out.len());
            }
        }}}
    }
    #[test] fn cadence_preserves_explicit_policy_and_request_initial_override() {
        for (initial,interval,expected) in [(8,24,Some(5)),(40,8,None),(0,64,Some(25)),(50,64,Some(25))] {
            let mut service=service(true,initial,interval);service.config.chunk=25;
            let BusinessReply::Input(out)=prepare(&service,json!({"sampling_params":"{\"temperature\":0.7}"})) else{panic!()};
            if let Some(expected)=expected {
                let sampling:Value=serde_json::from_str(out["value"]["sampling_params"][0]["value"]["value"].as_str().unwrap()).unwrap();
                assert_eq!(sampling["stream_interval"],expected);assert_eq!(sampling["temperature"],0.7);
            }else{assert_eq!(out["value"]["sampling_params"],"{}");}
        }
        for stream in [true,false] {
            let service=service(true,1,8);let BusinessReply::Input(out)=prepare(&service,json!({"sampling_params":{"stream_interval":32},"input_extra_infos":{"tts_request":{"stream":stream}}})) else{panic!()};
            assert_eq!(out["value"]["sampling_params"],"{}");
        }
        for initial in [json!(0),Value::Null,json!("bad"),json!(-2)] {
            let service=service(true,1,8);prepare(&service,json!({"input_extra_infos":{"tts_request":{"initial_codec_chunk_frames":initial}}}));
            let out=frames(service.output("a",json!({"audio_codes":[[1,2],[3,4]]})).unwrap());
            assert_eq!(out[0]["frame_count"][0]["value"]["value"],1);
        }
    }
    #[test] fn missing_metadata_keeps_backend_default_but_invalid_explicit_stream_fails() {
        for streaming in [true,false] {for extra in [Value::Null,json!([]),json!("bad"),json!({"tts_request":"[]"}),json!({"tts_request":{}})] {
            let service=service(streaming,0,1);prepare(&service,json!({"input_extra_infos":extra}));
            assert_eq!(service.states.lock().unwrap()["a"].streaming,streaming);
        }}
        for stream in [Value::Null,json!(0),json!(1),json!("false"),json!([]),json!({})] {
            let service=service(true,0,1);
            assert!(service.prepare("a".into(),json!({}),json!({"kind":"mapping","value":{}}),json!({"input_extra_infos":{"tts_request":{"stream":stream}}})).is_err());
            assert!(service.states.lock().unwrap().is_empty());
        }
        let service=service(false,0,1);prepare(&service,json!({"input_extra_infos":{"tts_request":{"stream":true}}}));
        assert!(!service.states.lock().unwrap()["a"].streaming);
        assert!(service.output("a",json!({"audio_codes":[[-1,-1]],"finish":true})).is_err());
    }
}

/// Terminal token projection for consumers that require a complete, fixed-size
/// token result. Owns business values only; generate owns cancellation and IO.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenResultConfig {
    pub output:String,
    pub metadata_output:String,
    pub count_metadata:String,
    #[serde(default)] pub metadata:Fields,
}
struct TokenResultState {request:Value,expected:usize,ids:Vec<i64>,finished:bool}
#[derive(Clone)]
pub struct TokenResultService {
    config:TokenResultConfig,
    resources:omni_flow_data_flow_v2::sdk::output::OutputBridge,
    states:std::sync::Arc<std::sync::Mutex<BTreeMap<String,TokenResultState>>>,
}
impl TokenResultService {
    pub fn new(config:TokenResultConfig,resources:omni_flow_data_flow_v2::sdk::output::OutputBridge)->Result<Self> {
        if config.output.is_empty() || config.metadata_output.is_empty() || config.count_metadata.is_empty()
            || config.output==config.metadata_output || config.metadata.contains_key(&config.count_metadata) {
            return Err(io::Error::other("invalid terminal token output configuration"));
        }
        Ok(Self {config,resources,states:Default::default()})
    }
    fn count_input(input:&Value)->Result<Fields> {
        let groups=match input["kind"].as_str() {
            Some("mapping")=>vec![&input["value"]],
            Some("grouped")=>input["value"]["groups"].as_array().ok_or_else(||io::Error::other("invalid token result input groups"))?
                .iter().chain(std::iter::once(&input["value"]["extras"])).collect(),
            _=>return Err(io::Error::other("invalid token result input")),
        };
        let mut fields=Fields::new();
        for group in groups {if let Some(value)=group.get("max_new_tokens") {
            if fields.insert("max_new_tokens".into(),value.clone()).is_some() {
                return Err(io::Error::other("duplicate terminal token count"));
            }
        }}
        if fields.is_empty(){return Err(io::Error::other("terminal token result requires max_new_tokens"));}
        Ok(fields)
    }
    fn output(&self,activation:&str,values:Value)->Result<Option<(Value,Vec<i64>,usize)>> {
        let mut states=self.states.lock().unwrap();
        let state=states.get_mut(activation).ok_or_else(||io::Error::other("unknown token result activation"))?;
        if state.finished {return Err(io::Error::other("token output after terminal result"));}
        let full=values.get("full_output_tokens").filter(|value|!value.is_null());
        if let Some(ids)=full.or_else(||values.get("output_tokens").filter(|value|!value.is_null())) {
            let ids=ids.as_array().ok_or_else(||io::Error::other("token result must be an array"))?
                .iter().map(|value|value.as_i64().ok_or_else(||io::Error::other("token result must contain int64 IDs")))
                .collect::<Result<Vec<_>>>()?;
            if full.is_some(){state.ids=ids;}else{state.ids.extend(ids);}
        }
        if state.ids.len()>state.expected {return Err(io::Error::other("token result exceeds requested count"));}
        if !values["finish"].as_bool().unwrap_or(false){return Ok(None);}
        if state.ids.len()!=state.expected {return Err(io::Error::other(format!("generated {} tokens; expected {}",state.ids.len(),state.expected)));}
        state.finished=true;
        Ok(Some((state.request.clone(),std::mem::take(&mut state.ids),state.expected)))
    }
}
impl omni_native_runtime::service_abi::Service for TokenResultService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        use crate::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
        let service=self.clone();Box::pin(async move {
            let result=async {
                let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                if request.version!=1{return Err("unsupported token result version".into());}
                match request.call {
                    BusinessCall::Prepare {activation,context,input}=>{
                        let values=service.resources.materialize(Self::count_input(&input).map_err(|e|e.to_string())?).await.map_err(|e|e.to_string())?;
                        let mut value=&values["max_new_tokens"];
                        while let Some(items)=value.as_array().filter(|items|items.len()==1){value=&items[0];}
                        let expected=usize::try_from(crate::sampling::request_budget(value).map_err(|e|e.to_string())?)
                            .map_err(|_|"terminal token count must be nonnegative")?;
                        if context["request"]["gc_id"].as_str().is_none() || context["request"]["session_id"].as_str().is_none() {
                            return Err("token result request identity missing".into());
                        }
                        let mut states=service.states.lock().unwrap();
                        if states.contains_key(&activation){return Err("duplicate token result activation".into());}
                        states.insert(activation,TokenResultState {request:context["request"].clone(),expected,ids:vec![],finished:false});
                        Ok(BusinessReply::Input(input))
                    },
                    BusinessCall::Output {activation,mut fields}=>{
                        fields.retain(|name,_|matches!(name.as_str(),"output_tokens"|"full_output_tokens"|"finish"));
                        let values=service.resources.materialize(fields).await.map_err(|e|e.to_string())?;
                        let worker=service.clone();
                        let output=omni_native_runtime::task::submit_business_cpu(move||worker.output(&activation,values))
                            .map_err(str::to_owned)?.await.ok_or("token result worker stopped")?.map_err(|e|e.to_string())?;
                        let Some((request,ids,count))=output else{return Ok(BusinessReply::Frames(vec![]));};
                        use omni_flow_data_flow_v2::sdk::{output::ConcatenateRows,graph_output};
                        let mut tensor=graph_output::tensor(vec![ids.len()],omni_flow_data_flow_v2::weight_share::Dtype::I64,Value::Null);
                        tensor["value"]["value"]=json!(ids);
                        let parts=vec![serde_json::from_value(tensor["value"].clone()).map_err(|e|e.to_string())?];
                        let mut frame=service.resources.concatenate_rows(ConcatenateRows {shapes:Default::default(),version:1,operation:"concatenate_rows".into(),
                            request:request["gc_id"].as_str().unwrap().into(),session:Some(request["session_id"].as_str().unwrap().into()),
                            fields:BTreeMap::from([(service.config.output.clone(),parts)]),dtypes:Default::default(),row_selection:Default::default(),
                        }).await.map_err(|e|e.to_string())?;
                        let mut metadata=service.config.metadata.clone();metadata.insert(service.config.count_metadata.clone(),count.into());
                        frame.extend(graph_output::fields(Fields::from_iter([(service.config.metadata_output.clone(),Value::Object(metadata).to_string().into())]))
                            .map_err(|e|e.to_string())?);
                        Ok(BusinessReply::Frames(vec![frame]))
                    },
                    BusinessCall::Finish {activation,..}=>{service.states.lock().unwrap().remove(&activation);Ok(BusinessReply::Complete)},
                    BusinessCall::Cancel {..}=>Ok(BusinessReply::Complete),
                    BusinessCall::Release {context}=>{service.states.lock().unwrap().retain(|_,state|state.request!=context["request"]);Ok(BusinessReply::Complete)},
                }
            }.await;
            serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
        })
    }
}
