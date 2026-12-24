//! Default HTTP request schema. Model metadata declares defaults and optional
//! observation fields; no model/role identity changes execution behavior.
use crate::{Error, Result};
use serde_json::{Map, Value, json};
fn invalid(message: &str)->Error {Error::Protocol(message.into())}
pub fn identifier()->Result<String> {
    let mut bytes=[0u8;16];getrandom::fill(&mut bytes).map_err(|error|Error::Runtime(error.to_string()))?;
    Ok(bytes.iter().map(|byte|format!("{byte:02x}")).collect())
}
pub fn model_config<'a>(models:&'a Value,model:&str)->Option<&'a Map<String,Value>> {
    models.as_array()?.iter().filter_map(Value::as_object).find(|entry|
        entry.get("id").and_then(Value::as_str)==Some(model) || entry.get("aliases").and_then(Value::as_array)
            .is_some_and(|aliases|aliases.iter().any(|alias|alias.as_str()==Some(model))))
}
use crate::chat_request::SAMPLING_FIELDS;
pub fn defaults(mut payload:Map<String,Value>,models:&Value)->Map<String,Value> {
    if let Some(extra) = payload.get("extra_body").and_then(Value::as_object).cloned() {
        for (key,value) in extra {payload.entry(key).or_insert(value);}
    }
    let explicit_sampling:Vec<_>=SAMPLING_FIELDS.iter().filter_map(|&(source,target)|
        payload.get(source).filter(|v|!v.is_null()).map(|_|target)).collect();
    let model=payload.get("model").and_then(Value::as_str).unwrap_or("");
    if let Some(defaults)=model_config(models,model).and_then(|model|model.get("request_defaults")).and_then(Value::as_object) {
        for (key,value) in defaults {
            if payload.contains_key(key) {continue;}
            let mut value=value.clone();
            if key=="sampling_params" {
                if let Some(sampling)=value.as_object_mut() {
                    // Explicit OpenAI fields outrank model defaults even when
                    // the defaults use the nested native sampling schema.
                    for target in &explicit_sampling {sampling.remove(*target);}
                }
            }
            payload.insert(key.clone(),value);
        }
    }
    payload
}
pub fn session_id(payload:&Map<String,Value>)->Result<String> {
    for container in [Some(payload),payload.get("metadata").and_then(Value::as_object),payload.get("extra_body").and_then(Value::as_object)].into_iter().flatten() {
        for key in ["session_id","conversation_id"] {
            if let Some(value)=container.get(key).and_then(Value::as_str).map(str::trim).filter(|value|!value.is_empty()) {return Ok(value.into());}
        }
    }
    identifier()
}
pub fn object(value:Option<&Value>,message:&str)->Result<Map<String,Value>> {
    match value {None|Some(Value::Null)=>Ok(Map::new()),Some(Value::Object(value))=>Ok(value.clone()),_=>Err(invalid(message))}
}
pub fn graph_request(payload:&Map<String,Value>,models:&Value,fields:&[String])->Result<Value> {
    graph_request_owned(payload.clone(), models, fields)
}
pub fn graph_request_owned(payload:Map<String,Value>,models:&Value,fields:&[String])->Result<Value> {
    let mut payload = crate::chat_request::normalize_owned(payload)?;
    let session=session_id(&payload)?;
    let envelope:Map<String,Value>=["timeout","user_meta","session_hold","release_session"].into_iter()
        .filter_map(|name|payload.get(name).map(|value|(name.to_owned(),value.clone()))).collect();
    let messages=payload.get("messages").and_then(Value::as_array).ok_or_else(||invalid("messages must be an array"))?;
    if payload.get("graph_name").is_some_and(|value|!value.is_null() && !value.is_string()) {
        return Err(invalid("graph_name must be a valid graph call name"));
    }
    let graph=payload.get("graph_name").and_then(Value::as_str).filter(|value|!value.is_empty()).unwrap_or("send_request").trim();
    if graph.is_empty() || graph.len()>128 || !graph.bytes().enumerate().all(|(index,value)|value==b'_' || value.is_ascii_alphabetic()
        || (index>0 && (value.is_ascii_digit() || value==b'.' || value==b'-'))) {return Err(invalid("graph_name must be a valid graph call name"));}
    let graph=graph.to_owned();
    let model=payload.get("model").and_then(Value::as_str).unwrap_or("");
    let vla=model_config(models,model).and_then(|model|model.get("vla")).and_then(Value::as_object);
    let mut input=if let Some(vla)=vla {
        if payload.get("tools").is_some_and(|v| !v.is_null() && v != &json!([])) {
            return Err(invalid("observation input schema does not support tools"));
        }
        let user=messages.iter().rev().find(|row|row.get("role").and_then(Value::as_str)==Some("user")).ok_or_else(||invalid("VLA request requires a user message"))?;
        let content=user.get("content").cloned().unwrap_or(Value::Null);
        let parts=if let Value::Array(parts)=content {parts} else {vec![json!({"type":"text","text":content})]};
        let text=parts.iter().filter(|part|part["type"]=="text").map(|part|crate::openai::text(&part["text"]).trim().to_owned()).collect::<Vec<_>>().join("\n").trim().to_owned();
        let images=parts.iter().filter(|part|part["type"]=="image_url").map(|part|crate::openai::text(&part["image_url"]["url"]).trim().to_owned()).collect::<Vec<_>>();
        let cameras=vla.get("camera_names").and_then(Value::as_array).cloned().unwrap_or_default();
        if text.is_empty() || images.len()!=cameras.len() {return Err(invalid("VLA request has invalid task text or camera images"));}
        let mut image_map=Map::new();
        for (camera,image) in cameras.iter().zip(images) {image_map.insert(camera.as_str().ok_or_else(||invalid("camera names must be strings"))?.into(),json!(image));}
        let mut state=payload.get("state").cloned().unwrap_or(Value::Null);
        if let Some(value)=state.as_str() {state=serde_json::from_str(value).map_err(|error|Error::Protocol(error.to_string()))?;}
        let mut input=json!({"model":payload.get("model"),"observation":{"task":text,"state":state,"images":image_map}}).as_object().unwrap().clone();
        for key in ["unnorm_key","seed","reset","inference"] {if let Some(value)=payload.get(key).filter(|value|!value.is_null()){input.insert(key.into(),value.clone());}}
        input
    } else {
        let messages=Value::Array(messages.clone());
        let mut sampling=object(payload.get("sampling_params"),"sampling_params must be an object")?;
        for &(source,target) in SAMPLING_FIELDS {
            if let Some(value)=payload.get(source).filter(|value|!value.is_null()){sampling.entry(target).or_insert_with(||value.clone());}
        }
        let omni=object(payload.get("omni_input"),"omni_input must be an object")?;
        let extras=object(payload.get("input_extra_infos"),"input_extra_infos must be an object")?;
        let allowed_diffusion=payload.get("diffusion_params").and_then(Value::as_object).map(|diffusion|
            diffusion.iter().filter(|(key,_)|fields.contains(key)).map(|(key,value)|(key.clone(),value.clone())).collect::<Map<_,_>>());
        // All policy reads are complete. Preserve explicit-field precedence
        // over omni_input by moving those original values into the final map.
        let mut selected=Map::new();
        for key in fields {
            if selected.contains_key(key) {continue;}
            if let Some(value)=payload.get_mut(key) {selected.insert(key.clone(),value.take());}
        }
        let mut input=payload;
        // HTTP streaming controls are not business request fields. Explicit
        // model streaming semantics remain available through omni_input.
        input.remove("stream");input.remove("stream_options");
        input.extend(omni);
        input.insert("messages".into(),messages);input.insert("sampling_params".into(),json!(sampling));
        input.insert("input_extra_infos".into(),json!(extras));
        for (key,value) in selected {input.insert(key,value);}
        if let Some(action)=input.get("action").and_then(Value::as_str) {
            let parsed=serde_json::from_str(action).map_err(|error|Error::Protocol(error.to_string()))?;input.insert("action".into(),parsed);
        }
        if let Some(allowed)=allowed_diffusion {
            if !allowed.is_empty(){input.insert("diffusion_params".into(),Value::Object(allowed));}
        }
        crate::chat_request::normalize_owned(input)?
    };
    // These fields belong to the graph/HTTP owner, not model inputs.
    for key in ["session_hold", "release_session", "user_meta", "omni_input"] {input.remove(key);}
    let mut request=json!({"name":graph,"meta":{"session_id":session},"input_params":{}});
    request["input_params"].as_object_mut().expect("graph input map")
        .insert("input_request".into(),Value::Object(input));
    let payload=&envelope;
    if let Some(timeout)=payload.get("timeout").filter(|value|!value.is_null()){request["timeout"]=timeout.clone();}
    // Graph ownership controls belong to the envelope, not model inputs.
    // Preserve the native graph route's top-level override precedence.
    if let Some(metadata)=payload.get("user_meta") {
        request["user_meta"]=Value::Object(object(Some(metadata),"request field user_meta must be an object")?);
    }
    for key in ["session_hold","release_session"] {
        if let Some(value)=payload.get(key) {
            if key=="session_hold" && value.is_null() {continue;}
            if !value.is_boolean() {return Err(invalid(&format!("{key} must be boolean")));}
            request[key]=value.clone();
        }
    }
    Ok(request)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chat_preserves_graph_session_controls_and_business_metadata() {
        for enabled in [false, true] {
            let payload=json!({"messages":[], "session_hold":enabled,
                "release_session":!enabled, "user_meta":{"session_hold":!enabled,"business":"value"}});
            let request=graph_request(payload.as_object().unwrap(),&json!([]),&[]).unwrap();
            for key in ["session_hold","release_session","user_meta"] {
                assert_eq!(request[key],payload[key],"lost graph envelope field {key}");
                assert!(request["input_params"]["input_request"].get(key).is_none());
            }
        }
    }
    #[test]
    fn chat_session_controls_validate_types_without_enabling_defaults() {
        let request=graph_request(json!({"messages":[]}).as_object().unwrap(),&json!([]),&[]).unwrap();
        for key in ["session_hold","release_session","user_meta"] {assert!(request.get(key).is_none());}
        let request=graph_request(json!({"messages":[],"session_hold":null,"user_meta":null}).as_object().unwrap(),&json!([]),&[]).unwrap();
        assert!(request.get("session_hold").is_none());
        assert_eq!(request["user_meta"],json!({}));
        for (key,values) in [
            ("session_hold",vec![json!("true"),json!(1),json!([]),json!({})]),
            ("release_session",vec![Value::Null,json!("false"),json!(0),json!([])]),
            ("user_meta",vec![json!("metadata"),json!(1),json!([]),json!(false)]),
        ] {
            for value in values {
                let mut payload=json!({"messages":[]});payload[key]=value;
                assert!(graph_request(payload.as_object().unwrap(),&json!([]),&[]).is_err(),"invalid {key} accepted");
            }
        }
    }
    #[test]
    fn defaults_aliases_and_explicit_sampling_have_stable_precedence() {
        let models=json!([{"id":"declared","aliases":["alias"],"request_defaults":{"max_tokens":8,"temperature":0.5}}]);
        let payload=defaults(json!({"model":"alias","messages":[],"temperature":0.2,"sampling_params":{"max_new_tokens":4},"metadata":{"session_id":" s "}}).as_object().unwrap().clone(),&models);
        let request=graph_request(&payload,&models,&[]).unwrap();
        assert_eq!(request["meta"]["session_id"],"s");
        assert_eq!(request["input_params"]["input_request"]["sampling_params"],json!({"max_new_tokens":4,"temperature":0.2}));
    }
    #[test]
    fn explicit_openai_sampling_overrides_nested_model_defaults() {
        let models=json!([{"id":"declared","request_defaults":{"sampling_params":{
            "max_new_tokens":512,"temperature":0.7,"top_p":0.8}}}]);
        for (explicit,expected) in [
            (json!({"max_tokens":2048,"temperature":0.0}),json!({"max_new_tokens":2048,"temperature":0.0,"top_p":0.8})),
            (json!({}),json!({"max_new_tokens":512,"temperature":0.7,"top_p":0.8})),
            (json!({"max_tokens":2048,"temperature":0.0,"sampling_params":{"max_new_tokens":32,"temperature":0.2}}),json!({"max_new_tokens":32,"temperature":0.2})),
        ] {
            let mut payload=explicit.as_object().unwrap().clone();
            payload.insert("model".into(),json!("declared"));payload.insert("messages".into(),json!([]));
            let payload=defaults(payload,&models);
            let request=graph_request(&payload,&models,&[]).unwrap();
            assert_eq!(request["input_params"]["input_request"]["sampling_params"],expected);
        }
    }
    #[test]
    fn observation_schema_uses_declared_camera_names_and_last_user_message() {
        let models=json!([{"id":"declared","vla":{"camera_names":["front"]}}]);
        let payload=json!({"model":"declared","session_id":"s","messages":[{"role":"user","content":"old"},{"role":"user","content":[{"type":"text","text":"move"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],"state":"[1,2]"});
        let request=graph_request(payload.as_object().unwrap(),&models,&[]).unwrap();
        assert_eq!(request["input_params"]["input_request"]["observation"],json!({"task":"move","state":[1,2],"images":{"front":"data:image/png;base64,AA=="}}));
    }
    #[test]
    fn transport_stream_controls_do_not_replace_business_stream_semantics() {
        for transport in [true, false] {
            let mut payload=json!({"messages":[],"stream":transport,"stream_options":{"include_usage":true}});
            let request=graph_request(payload.as_object().unwrap(),&json!([]),&[]).unwrap();
            let input=&request["input_params"]["input_request"];
            assert!(input.get("stream").is_none());assert!(input.get("stream_options").is_none());
            payload["omni_input"]=json!({"stream":{"mode":"chunk","max_chunks":2}});
            let request=graph_request(payload.as_object().unwrap(),&json!([]),&[]).unwrap();
            assert_eq!(request["input_params"]["input_request"]["stream"],payload["omni_input"]["stream"]);
        }
    }
    #[test]
    fn malformed_graph_names_and_extension_objects_are_rejected() {
        for name in ["../bad"," spaced","1name","x/y"] {
            let payload=json!({"messages":[],"graph_name":name});
            // Leading whitespace is trimmed by the public schema.
            if name==" spaced" {continue;}
            assert!(graph_request(payload.as_object().unwrap(),&json!([]),&[]).is_err());
        }
        assert!(graph_request(json!({"messages":[],"omni_input":[]}).as_object().unwrap(),&json!([]),&[]).is_err());
    }
}

fn normalize_text_messages(payload:&mut Map<String,Value>)->Result<()> {
    let rows=payload.get_mut("messages").and_then(Value::as_array_mut)
        .ok_or_else(||invalid("messages must be a non-empty array"))?;
    rows.retain(Value::is_object);
    for row in rows {
        let row=row.as_object_mut().unwrap();
        let role=row.get("role").and_then(Value::as_str).map(str::trim).unwrap_or("user");
        let role=if ["system","user","assistant","tool"].contains(&role) {role} else {"user"};
        let role=role.to_owned();
        let content=match row.get("content") {
            None|Some(Value::Null)=>String::new(),
            Some(Value::String(text))=>text.clone(),
            Some(Value::Array(parts))=>parts.iter().filter_map(|part|match part.get("type").and_then(Value::as_str) {
                Some("text"|"input_text"|"output_text")=>Some(crate::openai::text(&part["text"])),
                Some("image_url")=>Some("[image]".into()),Some("audio_url")=>Some("[audio]".into()),_=>None,
            }).collect::<String>(),
            Some(value)=>crate::openai::text(value),
        };
        row.insert("role".into(),json!(role));row.insert("content".into(),json!(content));
    }
    Ok(())
}

/// Declarative chat-to-graph conversion for endpoints with a fixed graph and
/// public model catalog. Runtime conversion stays inside the native HTTP owner.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatEnvelope {
    pub graph:String,
    pub models:Value,
    pub timeout:f64,
    /// Text-only endpoints flatten message parts and accept exact token IDs.
    /// Structured/multimodal endpoints retain the default message representation.
    #[serde(default)]
    pub text_only:bool,
}
impl ChatEnvelope {
    pub fn validate(&self)->Result<()> {
        if self.graph.is_empty() || !self.timeout.is_finite() || self.timeout<=0. {
            return Err(invalid("chat envelope requires a graph and positive timeout"));
        }
        if !self.models.as_array().is_some_and(|rows|!rows.is_empty() && rows.iter().all(|row|row.get("id").and_then(Value::as_str).is_some_and(|id|!id.is_empty()))) {
            return Err(invalid("chat envelope requires a model catalog"));
        }
        Ok(())
    }
    pub fn convert(&self,value:Value)->Result<Value> {
        let Value::Object(mut explicit)=value else {return Err(invalid("request body must be a JSON object"));};
        let model=explicit.get("model").and_then(Value::as_str).unwrap_or("").to_owned();
        if model_config(&self.models,&model).is_none(){return Err(invalid("unknown model"));}
        // Consume the owned request; large token arrays need no full clone at
        // the HTTP transform boundary. Top-level fields outrank extra_body.
        for (key,value) in object(explicit.get("extra_body"),"extra_body must be an object")? {
            explicit.entry(key).or_insert(value);
        }
        let pretokenized=explicit.get("input_ids").filter(|v|!v.is_null());
        if let Some(ids)=pretokenized {
            if !self.text_only {return Err(invalid("input_ids requires a declared text-only endpoint"));}
            crate::chat_request::validate_input_ids(&explicit,ids)?;
        }
        let pretokenized=pretokenized.is_some();
        if self.text_only {
            // Explicit OpenAI sampling controls win on the text endpoint;
            // preserve the existing declared text API's precedence.
            let mut sampling=object(explicit.get("sampling_params"),"sampling_params must be an object")?;
            for &(source,target) in SAMPLING_FIELDS.iter().rev() {
                if let Some(value)=explicit.get(source).filter(|v|!v.is_null()).or_else(||
                    explicit.get("extra_body").and_then(Value::as_object).and_then(|extra|extra.get(source)).filter(|v|!v.is_null())) {
                    sampling.insert(target.into(),value.clone());
                }
            }
            explicit.insert("sampling_params".into(),json!(sampling));
            if !explicit.contains_key("raw_text") && explicit.get("tools").and_then(Value::as_array).is_some_and(|v|!v.is_empty()) {
                explicit.insert("raw_text".into(),json!(false));
            }
        }
        let mut payload=defaults(explicit,&self.models);
        if pretokenized {
            payload.insert("messages".into(),json!([]));
            // Text-rendering defaults cannot reinterpret already encoded IDs.
            payload.remove("raw_text");
        } else if self.text_only {
            normalize_text_messages(&mut payload)?;
        }
        // This declared envelope treats catalog sampling as per-field defaults.
        // Keep the legacy generic HTTP defaults contract (explicit nested objects
        // replace that object) unchanged for routes that do not bind this policy.
        let mut sampling=object(payload.get("sampling_params"),"sampling_params must be an object")?;
        if let Some(defaults)=model_config(&self.models,&model).and_then(|m|m.get("request_defaults"))
            .and_then(|m|m.get("sampling_params")).and_then(Value::as_object) {
            for (key,value) in defaults {
                let explicit=SAMPLING_FIELDS.iter().any(|&(source,target)|target==key && payload.get(source).is_some_and(|v|!v.is_null()));
                if !explicit {sampling.entry(key.clone()).or_insert_with(||value.clone());}
            }
        }
        payload.insert("sampling_params".into(),json!(sampling));
        object(payload.get("metadata"),"metadata must be an object")?;
        let messages=payload.get("messages").and_then(Value::as_array).filter(|rows|pretokenized || !rows.is_empty()).ok_or_else(||invalid("messages must be a non-empty array"))?;
        if messages.iter().any(|row|!row.is_object()){return Err(invalid("each messages item must be an object"));}
        let stream=match payload.get("stream") {None=>false,Some(Value::Bool(v))=>*v,_=>return Err(invalid("stream must be a boolean"))};
        payload.insert("graph_name".into(),json!(self.graph));
        payload.entry("timeout").or_insert(json!(self.timeout));
        let mut graph=graph_request_owned(payload,&self.models,&[])?;
        graph["_openai"]=json!({"request_id":format!("chatcmpl-{}",identifier()?),"model":model,"stream":stream});
        Ok(graph)
    }
}

#[cfg(test)]
mod envelope_tests {
    use super::*;
    fn text_policy()->ChatEnvelope {
        serde_json::from_value(json!({"graph":"chat","timeout":600,"text_only":true,
            "models":[{"id":"fixture","request_defaults":{"raw_text":true,
                "sampling_params":{"max_new_tokens":512,"temperature":0.,"top_k":1,"ignore_eos":true}}}]})).unwrap()
    }
    #[test]
    fn text_tokens_preserve_identity_controls_and_explicit_sampling() {
        let policy=text_policy();policy.validate().unwrap();
        for extra in [false,true] {
            let mut value=json!({"model":"fixture","max_tokens":256,"stream":true,
                "sampling_params":{"max_new_tokens":8,"step":3}});
            if extra {value["extra_body"]=json!({"input_ids":[1,0,2,1],"step":61440});}
            else {value["input_ids"]=json!([1,0,2,1]);value["step"]=json!(61440);}
            let converted=policy.convert(value).unwrap();let input=&converted["input_params"]["input_request"];
            assert_eq!(input["input_ids"],json!([1,0,2,1]));assert_eq!(input["step"],61440);
            assert_eq!(input["sampling_params"]["max_new_tokens"],256);
            assert_eq!(input["sampling_params"]["step"],3);
            assert!(input.get("raw_text").is_none());assert_eq!(converted["_openai"]["stream"],true);
        }
    }
    #[test]
    fn text_tokens_reject_ambiguous_inputs_before_graph_admission() {
        let policy=text_policy();
        for ids in [json!([]),json!([-1]),json!([true]),json!([1.0]),json!([2147483648u64]),json!("1"),json!([[1]])] {
            assert!(policy.convert(json!({"model":"fixture","input_ids":ids})).is_err());
        }
        for (key,value) in [("messages",json!([{"role":"user","content":"hello"}])),
            ("messages",json!({})),("tools",json!({})),("tools",json!([{}])),
            ("raw_text",json!(true)),("raw_text",json!(0)),
            ("chat_template_kwargs",json!({"x":1})),("chat_template_kwargs",json!([]))] {
            let mut request=json!({"model":"fixture","input_ids":[1]});request[key]=value;
            assert!(policy.convert(request).is_err(),"{key}");
        }
        let mut structured=text_policy();structured.text_only=false;
        assert!(structured.convert(json!({"model":"fixture","input_ids":[1]})).is_err());
    }
    #[test]
    fn text_content_and_tools_share_the_original_request_owner() {
        let policy=text_policy();
        let result=policy.convert(json!({"model":"fixture","session_id":"s","messages":[
            {"role":"system","content":"follow"},
            {"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url"},{"type":"audio_url"}]},
            {"role":"invalid","content":null},"skip"],"stop":["END"]})).unwrap();
        let input=&result["input_params"]["input_request"];
        assert_eq!(input["messages"],json!([{"role":"system","content":"follow"},
            {"role":"user","content":"hi[image][audio]"},{"role":"user","content":""}]));
        assert_eq!(input["sampling_params"]["stop"],json!(["END"]));assert_eq!(result["meta"]["session_id"],"s");
        let tool=policy.convert(json!({"model":"fixture","messages":[{"role":"user","content":"call"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]})).unwrap();
        assert_eq!(tool["input_params"]["input_request"]["raw_text"],false);
        assert_eq!(tool["input_params"]["input_request"]["tools"][0]["function"]["name"],"lookup");
    }
    #[test]
    fn partial_sampling_and_grammar_keep_full_request() {
        let policy:ChatEnvelope=serde_json::from_value(json!({"graph":"chat","timeout":600,
            "models":[{"id":"fixture","request_defaults":{"sampling_params":{"max_new_tokens":256,"top_p":1.,"temperature":0.}}}]})).unwrap();
        policy.validate().unwrap();
        let value=policy.convert(json!({"model":"fixture","messages":[{"role":"user","content":"hello"}],
            "max_tokens":4,"sampling_params":{"temperature":0.3},"response_format":{"type":"json_object"}})).unwrap();
        let sampling=&value["input_params"]["input_request"]["sampling_params"];
        assert_eq!(sampling["max_new_tokens"],4);assert_eq!(sampling["temperature"],0.3);assert_eq!(sampling["top_p"],1.);
        assert!(sampling["json_schema"].is_string());
        assert_eq!(value["name"],"chat");
    }
}
