//! Shared OpenAI framing and token accounting. No model or transport identity
//! participates in protocol selection; optional fields are declared capabilities.
use crate::{Error, Result};
use crate::tool_output::{Event, ToolParseFailureMode, ToolProtocol, ToolStream};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

fn invalid(message: &str) -> Error { Error::Protocol(message.into()) }
fn ids_count(value: &Value) -> Result<u64> {
    match value {
        Value::Number(number) if number.is_i64() || number.is_u64() => Ok(1),
        Value::Array(values) => values.iter().try_fold(0u64, |count, value| {
            count.checked_add(ids_count(value)?).ok_or_else(|| invalid("output token count overflow"))
        }),
        _ => Err(invalid("output_tokens must contain integer token IDs")),
    }
}
#[derive(Clone, Debug)]
pub struct TokenCounter { pub total: Option<u64>, known: bool, previous: u64 }
impl Default for TokenCounter {
    fn default() -> Self {Self {total:None,known:true,previous:0}}
}
impl TokenCounter {
    pub fn observe(&mut self, payload: &Map<String, Value>, has_output: bool, terminal: bool) -> Result<Option<u64>> {
        let mut cumulative = None;
        if let Some(usage) = payload.get("usage").filter(|value| !value.is_null()) {
            let usage = usage.as_object().ok_or_else(|| invalid("usage must be an object"))?;
            if let Some(value) = usage.get("completion_tokens").filter(|value| !value.is_null()) {
                cumulative = Some(value.as_u64().ok_or_else(|| invalid("completion_tokens must be a nonnegative integer"))?);
            }
        }
        if let Some(ids) = payload.get("full_output_tokens").filter(|value| !value.is_null()) {
            cumulative = Some(ids_count(ids)?);
        } else if terminal && self.known && self.previous == 0 {
            if let Some(ids) = payload.get("output_tokens").filter(|value| !value.is_null()) { cumulative = Some(ids_count(ids)?); }
        }
        let mut delta = if terminal {None} else {payload.get("output_tokens").filter(|value| !value.is_null()).map(ids_count).transpose()?};
        if let Some(cumulative) = cumulative {
            if cumulative < self.previous {return Err(invalid("completion_tokens regressed"));}
            if self.known {
                let counted = cumulative-self.previous;
                if delta.is_some_and(|delta| delta != counted) {return Err(invalid("token delta disagrees with cumulative usage"));}
                delta = Some(counted);
            }
            self.total=Some(cumulative);self.previous=cumulative;self.known=true;
        } else if let Some(delta) = delta.filter(|_|self.known) {
            self.previous=self.previous.checked_add(delta).ok_or_else(||invalid("output token count overflow"))?;
            self.total=Some(self.previous);
        } else if has_output && !terminal {self.known=false;self.total=None;}
        Ok(if terminal {None} else {delta})
    }
}
/// The public graph protocol historically stringifies scalar text values.
pub fn text(value: &Value) -> String {
    match value {
        Value::Null=>String::new(),Value::String(value)=>value.clone(),
        Value::Bool(value)=>if *value {"True"} else {"False"}.into(),
        Value::Array(values)=>values.iter().map(text).collect(),
        other=>other.to_string(),
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatOptions {
    pub request_id:String,pub model:String,pub stream:bool,pub created:u64,
    pub output_text_keys:Vec<String>,pub text_frame_kinds:Vec<String>,
    pub media_fields:Vec<String>,pub media_frame_kinds:Vec<String>,
    pub action_fields:Vec<String>,pub extension_fields:Vec<String>,
    pub reasoning_tags:bool,pub emit_ack:bool,
    #[serde(default)] pub initial_in_reasoning:Option<bool>,
    #[serde(default)] pub reasoning_exit_markers:Vec<String>,
    #[serde(default)] pub preformatted:bool,
    #[serde(default)] pub audio_field:Option<String>,
    #[serde(default)] pub tool_protocol:Option<ToolProtocol>,
    #[serde(default)] pub tool_names:Vec<String>,
    #[serde(default="parallel_default")] pub parallel_tool_calls:bool,
    #[serde(default)] pub tool_parse_failure_mode:ToolParseFailureMode,
}
fn parallel_default()->bool {true}
pub struct ChatState {
    pub options:ChatOptions,
    counter:TokenCounter,usage:Map<String,Value>,
    text:String,reasoning:String,buffer:String,in_reasoning:bool,
    media:Vec<Value>,actions:Vec<Value>,extensions:Vec<Value>,
    error:Option<String>,pub finished:bool,
    audio:super::http_audio::AudioState,
    tools:Option<ToolStream>,
    formatted_calls:Vec<Value>,formatted_reason:Option<String>,
}
impl ChatState {
    pub fn new(options:ChatOptions)->Result<Self> {
        let in_reasoning=options.reasoning_tags
            && !options.preformatted
            && options.initial_in_reasoning.unwrap_or(true);
        let tools=options.tool_protocol.clone().filter(|_|!options.preformatted).map(|protocol|ToolStream::with_failure_mode(protocol,options.tool_names.clone(),
            options.parallel_tool_calls,options.request_id.clone(),options.tool_parse_failure_mode)).transpose()?;
        Ok(Self {options,counter:TokenCounter::default(),usage:Map::new(),text:String::new(),reasoning:String::new(),
            buffer:String::new(),in_reasoning,media:vec![],actions:vec![],extensions:vec![],error:None,finished:false,audio:Default::default(),tools,formatted_calls:vec![],formatted_reason:None})
    }
    fn current_usage(&self)->Value {
        let mut usage=self.usage.clone();
        if let Some(total)=self.counter.total {
            usage.insert("completion_tokens".into(),json!(total));
            if let Some(prompt)=usage.get("prompt_tokens").and_then(Value::as_u64) {
                if let Some(sum)=prompt.checked_add(total) {usage.insert("total_tokens".into(),json!(sum));}
                else {usage.remove("total_tokens");}
            } else if self.usage.get("completion_tokens").and_then(Value::as_u64)!=Some(total) {usage.remove("total_tokens");}
        }
        Value::Object(usage)
    }
    fn chunk(&self,delta:Value,finish:Option<&str>)->Value {
        let mut value=json!({"id":self.options.request_id,"object":"chat.completion.chunk","created":self.options.created,
            "model":self.options.model,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
        if self.counter.total.is_some() {value["usage"]=self.current_usage();}value
    }
    fn tool_events(&mut self,events:Vec<Event>,frames:&mut Vec<Value>) {
        for event in events {
            let delta=match event {
                Event::Text(text)=>{self.text.push_str(&text);json!({"content":text})},
                Event::Call(call)=>json!({"tool_calls":[call]}),
            };
            if self.options.stream {frames.push(self.chunk(delta,None));}
        }
    }
    fn segment(&mut self,segment:String,frames:&mut Vec<Value>)->Result<()> {
        if segment.is_empty(){return Ok(());}
        if !self.in_reasoning {
            if let Some(tools)=&mut self.tools {
                let events=tools.feed(&segment,false)?;self.tool_events(events,frames);return Ok(());
            }
        }
        let delta=if self.in_reasoning {self.reasoning.push_str(&segment);json!({"reasoning_content":segment})}
            else {self.text.push_str(&segment);json!({"content":segment})};
        if self.options.stream {frames.push(self.chunk(delta,None));}Ok(())
    }
    fn emit_text(&mut self,value:&str,final_chunk:bool,frames:&mut Vec<Value>)->Result<()> {
        if !self.options.reasoning_tags {return self.segment(value.into(),frames);}
        self.buffer.push_str(value);
        while !self.buffer.is_empty() {
            // Reasoning is an initial region. Tool argument strings may contain
            // literal think tags and must not reopen reasoning after its end.
            if !self.in_reasoning {let text=std::mem::take(&mut self.buffer);return self.segment(text,frames);}
            if let Some(exit_pos) = self
                .options
                .reasoning_exit_markers
                .iter()
                .filter(|marker| !marker.is_empty())
                .filter_map(|marker| self.buffer.find(marker.as_str()))
                .min()
            {
                if exit_pos > 0 {
                    let prefix = self.buffer[..exit_pos].to_owned();
                    self.buffer.drain(..exit_pos);
                    self.segment(prefix, frames)?;
                }
                self.in_reasoning = false;
                let rest = std::mem::take(&mut self.buffer);
                return self.segment(rest, frames);
            }
            let exit_keep = if final_chunk {
                0
            } else {
                self.options
                    .reasoning_exit_markers
                    .iter()
                    .map(|marker| {
                        (1..marker.len())
                            .rev()
                            .find(|n| {
                                self.buffer.len() >= *n
                                    && self.buffer.is_char_boundary(self.buffer.len() - *n)
                                    && marker.is_char_boundary(*n)
                                    && self.buffer.ends_with(&marker[..*n])
                            })
                            .unwrap_or(0)
                    })
                    .max()
                    .unwrap_or(0)
            };
            let length=match self.buffer.find('<') {
                None if final_chunk=>self.buffer.len(),
                None=>{
                    let count=self.buffer.chars().count();
                    let base=self.buffer.char_indices().nth(count.saturating_sub(11)).map(|(index,_)|index).unwrap_or(self.buffer.len());
                    base.min(self.buffer.len().saturating_sub(exit_keep))
                },
                Some(index) if index>0=>index.min(self.buffer.len().saturating_sub(exit_keep)),
                Some(_)=>match self.buffer.find('>') {None if !final_chunk=>return Ok(()),None=>self.buffer.len(),Some(index)=>index+1},
            };
            if length==0{return Ok(());}
            let segment=self.buffer[..length].to_owned();self.buffer.drain(..length);
            match segment.as_str() {
                "<think>"=>self.in_reasoning=true,
                "</think>"|"<recaption>"|"</recaption>"=>self.in_reasoning=false,
                _=>self.segment(segment,frames)?,
            }
        }
        Ok(())
    }
    pub fn media_candidates(&self,kind:&str,payload:&Value)->Vec<String> {
        if !self.options.media_frame_kinds.iter().any(|value|value==kind) {return vec![];}
        let mut candidates=vec![];
        for key in &self.options.media_fields {
            let Some(value)=payload.get(key).filter(|value|!value.is_null()&&**value!=json!("")&&**value!=json!([])) else {continue;};
            let values=if let Value::Array(values)=value {values.as_slice()} else {std::slice::from_ref(value)};
            for value in values {
                let value=if let Value::Array(values)=value {if values.len()==1{&values[0]}else{value}}else{value};
                candidates.push(text(value));
            }
        }
        candidates
    }
    pub fn frame(&mut self,kind:&str,payload:Value,media:Vec<Value>)->Result<Vec<Value>> {
        let mut frames=vec![];
        if self.finished {return Ok(frames);}
        if kind=="error" {
            self.error=Some(text(&payload));
            if self.options.stream {frames.push(json!({"error":{"message":self.error,"type":"server_error"}}));}
            return Ok(frames);
        }
        if kind=="ack" && self.options.emit_ack {
            if self.options.stream {frames.push(self.chunk(json!({"role":"assistant","content":""}),None));}
            return Ok(frames);
        }
        let Some(payload)=payload.as_object() else {return Ok(frames);};
        if kind=="finish" {
            if let Some(marker)=payload.get("__system_finish__") {
                if marker!=&json!([]) {return Err(invalid("invalid physical SYSTEM_FINISH marker"));}
                if self.options.stream {
                    frames.push(self.chunk(json!({"content":[{"type":"omni_event","name":"__system_finish__","data":[]}]}),None));
                }
            }
        }
        let output=self.options.output_text_keys.iter().filter_map(|key|payload.get(key)).map(text).find(|value|!value.is_empty()).unwrap_or_default();
        let delta=self.counter.observe(payload,!output.is_empty(),kind=="finish")?;
        if let Some(usage)=payload.get("usage").and_then(Value::as_object) {self.usage.extend(usage.clone());}
        let is_text=self.options.text_frame_kinds.iter().any(|value|value==kind);
        let is_media=self.options.media_frame_kinds.iter().any(|value|value==kind);
        if is_text && self.options.preformatted {
            if let Some(deltas)=payload.get("response_deltas").and_then(Value::as_array) {
                for choice in deltas {
                    if let Some(reason)=choice.get("finish_reason").and_then(Value::as_str) {self.formatted_reason=Some(reason.into());}
                    let delta=choice.get("delta").and_then(Value::as_object).ok_or_else(||invalid("formatted result delta must be an object"))?;
                    if let Some(text)=delta.get("content").and_then(Value::as_str) {self.text.push_str(text);}
                    if let Some(text)=delta.get("reasoning_content").and_then(Value::as_str) {self.reasoning.push_str(text);}
                    if let Some(calls)=delta.get("tool_calls").and_then(Value::as_array) {
                        for call in calls {
                            let index=call.get("index").and_then(Value::as_u64).and_then(|n|usize::try_from(n).ok()).ok_or_else(||invalid("tool delta requires index"))?;
                            if index>self.formatted_calls.len(){return Err(invalid("tool delta index gap"));}
                            if index==self.formatted_calls.len(){self.formatted_calls.push(json!({"id":call["id"],"type":"function","function":{"name":call["function"]["name"],"arguments":""}}));}
                            if let Some(arguments)=call["function"]["arguments"].as_str() {
                                let prior=self.formatted_calls[index]["function"]["arguments"].as_str().unwrap();
                                self.formatted_calls[index]["function"]["arguments"]=json!(format!("{prior}{arguments}"));
                            }
                        }
                    }
                    if self.options.stream && !delta.is_empty(){frames.push(self.chunk(Value::Object(delta.clone()),None));}
                }
            }
        }
        if is_text && !self.options.preformatted {
            self.emit_text(&output,false,&mut frames)?;
            if self.options.stream && kind=="wait" && delta.is_some_and(|value|value>0) && output.is_empty() {
                frames.push(self.chunk(json!({"content":""}),None));
            }
        }
        if is_media {
            for part in media {if !self.media.contains(&part) {
                self.media.push(part.clone());if self.options.stream {frames.push(self.chunk(json!({"content":[part]}),None));}
            }}
        }
        if is_text || is_media {
            if let Some(part)=self.options.audio_field.as_ref().and_then(|key|payload.get(key)).filter(|part|!part.is_null()) {
                self.audio.append(part,!self.options.stream)?;
                if self.options.stream {frames.push(self.chunk(json!({"audio":part}),None));}
            }
            for key in &self.options.action_fields {
                let Some(value)=payload.get(key).filter(|value|!value.is_null()) else {continue;};
                let value=value.as_str().and_then(|value|serde_json::from_str::<Value>(value).ok()).unwrap_or_else(||value.clone());
                let part=json!({"type":"action","action":value});
                if !self.actions.contains(&part) {self.actions.push(part.clone());if self.options.stream {frames.push(self.chunk(json!({"content":[part]}),None));}}
            }
            for key in &self.options.extension_fields {
                if let Some(value)=payload.get(key).filter(|value|!value.is_null() && **value!=json!("")) {
                    let value=value.as_str().and_then(|value|serde_json::from_str::<Value>(value).ok()).unwrap_or_else(||value.clone());
                    let part=json!({"type":"omni_event","name":key,"data":value});self.extensions.push(part.clone());
                    if self.options.stream {frames.push(self.chunk(json!({"content":[part]}),None));}
                }
            }
        }
        Ok(frames)
    }
    pub fn has_error(&self)->bool {self.error.is_some()}
    pub fn finish(&mut self)->Vec<Value> {
        if self.finished {return vec![];}self.finished=true;
        let mut frames=vec![];
        if self.error.is_none() {
            let flushed=self.emit_text("",true,&mut frames).and_then(|_| {
                let events=self.tools.as_mut().map(|tools|tools.feed("",true)).transpose()?.unwrap_or_default();
                self.tool_events(events,&mut frames);Ok(())
            });
            if let Err(error)=flushed {
                self.error=Some(error.to_string());
                if self.options.stream {frames.push(json!({"error":{"message":error.to_string(),"type":"server_error"}}));}
            }
        }
        let calls=if self.options.preformatted {self.formatted_calls.as_slice()}else{self.tools.as_ref().map(|tools|tools.calls()).unwrap_or(&[])};
        let finish_reason=if self.error.is_some(){"error"}else if !calls.is_empty(){"tool_calls"}else{self.formatted_reason.as_deref().unwrap_or("stop")};
        if self.options.stream {frames.push(self.chunk(json!({}),Some(finish_reason)));return frames;}
        if let Some(error)=&self.error {return vec![json!({"error":{"message":error,"type":"server_error"}})];}
        let mut content=json!(self.text);
        if !self.media.is_empty() || !self.actions.is_empty() || !self.extensions.is_empty() {
            let mut parts=vec![];if !self.text.is_empty(){parts.push(json!({"type":"text","text":self.text}));}
            parts.extend(self.media.clone());parts.extend(self.actions.clone());parts.extend(self.extensions.clone());content=json!(parts);
        }
        let mut message=json!({"role":"assistant","content":content});
        if !calls.is_empty(){message["tool_calls"]=json!(calls);if self.text.is_empty(){message["content"]=Value::Null;}}
        if !self.reasoning.is_empty(){message["reasoning_content"]=json!(self.reasoning);}
        if let Some(audio)=self.audio.finish(){message["audio"]=audio;}
        let mut response=json!({"id":self.options.request_id,"object":"chat.completion","created":self.options.created,"model":self.options.model,
            "choices":[{"index":0,"message":message,"finish_reason":finish_reason}]});
        if self.counter.total.is_some(){response["usage"]=self.current_usage();}frames.push(response);frames
    }
    pub fn encode(&self,frames:Vec<Value>,done:bool)->Vec<u8> {
        let mut output=vec![];
        for frame in frames {
            if self.options.stream {output.extend_from_slice(b"data: ");}
            serde_json::to_writer(&mut output,&frame).expect("JSON values serialize");
            if self.options.stream {output.extend_from_slice(b"\n\n");}
        }
        if done && self.options.stream {output.extend_from_slice(b"data: [DONE]\n\n");}output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state(stream:bool)->ChatState { ChatState::new(ChatOptions {
        request_id:"request".into(),model:"model".into(),stream,created:1,
        output_text_keys:vec!["output_text".into()],text_frame_kinds:vec!["wait".into()],
        media_fields:vec!["image".into()],media_frame_kinds:vec!["wait".into(),"finish".into()],
        action_fields:vec!["action_response".into()],extension_fields:vec!["video_event".into()],
        reasoning_tags:false,emit_ack:true,initial_in_reasoning:None,reasoning_exit_markers:vec![],preformatted:false,audio_field:None,tool_protocol:None,tool_names:vec![],parallel_tool_calls:true,tool_parse_failure_mode:ToolParseFailureMode::Error,
    }).unwrap()}
    fn delta(frame:&Value)->&Value { &frame["choices"][0]["delta"] }
    #[test]
    fn real_batches_and_empty_text_events_preserve_aligned_token_usage() {
        let mut state=state(true);
        let first=state.frame("wait",json!({"output_text":"a","output_tokens":[1]}),vec![]).unwrap();
        let second=state.frame("wait",json!({"output_text":"","output_tokens":[2,3]}),vec![]).unwrap();
        assert_eq!(first[0]["usage"]["completion_tokens"],1);
        assert_eq!(second[0]["usage"]["completion_tokens"],3);
        assert_eq!(delta(&second[0]),&json!({"content":""}));
        assert!(state.frame("finish",json!({"full_output_tokens":[1,2,3]}),vec![]).unwrap().is_empty());
        let finish=state.finish();assert_eq!(finish[0]["usage"]["completion_tokens"],3);
        assert_eq!(finish[0]["choices"][0]["finish_reason"],"stop");
        assert!(state.finish().is_empty());
    }
    #[test]
    fn business_and_system_results_do_not_emit_two_public_finales() {
        for failed in [false,true] {
            let mut state=state(true);
            state.frame("wait",json!({"output_text":"one","output_tokens":[1]}),vec![]).unwrap();
            state.frame("finish",json!({"business":true}),vec![]).unwrap();
            if failed {state.frame("error",json!("late physical error"),vec![]).unwrap();}
            else {state.frame("finish",json!({"__system_finish__":[]}),vec![]).unwrap();}
            let final_frames=state.finish();
            assert_eq!(final_frames.last().unwrap()["choices"][0]["finish_reason"],if failed {"error"} else {"stop"});
            assert!(state.finish().is_empty());
        }
    }
    #[test]
    fn only_physical_finish_payload_projects_a_native_proof() {
        let mut state=state(true);
        assert!(state.frame("finish",json!({"business":true}),vec![]).unwrap().is_empty());
        let proof=state.frame("finish",json!({"__system_finish__":[]}),vec![]).unwrap();
        assert_eq!(proof[0]["choices"][0]["delta"]["content"][0],json!({"type":"omni_event","name":"__system_finish__","data":[]}));
        assert!(state.frame("finish",json!({"__system_finish__":true}),vec![]).is_err());
    }
    #[test]
    fn counters_reject_invalid_conflicting_and_regressing_counts() {
        for value in [json!(true),json!(-1),json!(2.5),json!("32")] {
            let mut state=state(true);
            assert!(state.frame("wait",json!({"usage":{"completion_tokens":value}}),vec![]).is_err());
        }
        let mut state=state(true);
        state.frame("wait",json!({"usage":{"completion_tokens":4}}),vec![]).unwrap();
        assert!(state.frame("wait",json!({"usage":{"completion_tokens":3}}),vec![]).is_err());
        assert!(state.frame("wait",json!({"output_tokens":[1],"usage":{"completion_tokens":6}}),vec![]).is_err());
    }
    #[test]
    fn unknown_prefix_and_terminal_totals_do_not_invent_output_timing() {
        let mut state=state(true);
        let first=state.frame("wait",json!({"output_text":"unknown"}),vec![]).unwrap();
        assert!(first[0].get("usage").is_none());
        assert!(state.frame("finish",json!({"usage":{"completion_tokens":512}}),vec![]).unwrap().is_empty());
        assert_eq!(state.finish()[0]["usage"],json!({"completion_tokens":512}));
    }
    #[test]
    fn prompt_totals_and_nonstreaming_content_follow_actual_deltas() {
        let mut state=state(false);
        state.frame("wait",json!({"output_text":"a","usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}),vec![]).unwrap();
        state.frame("wait",json!({"output_text":"b","output_tokens":[7,8,9]}),vec![]).unwrap();
        let finished=state.finish();
        assert_eq!(finished[0]["usage"],json!({"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}));
        assert_eq!(finished[0]["choices"][0]["message"],json!({"role":"assistant","content":"ab"}));
    }
    #[test]
    fn actions_media_and_repeated_events_have_distinct_dedup_contracts() {
        let mut state=state(false);let media=json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}});
        for _ in 0..2 {state.frame("wait",json!({"output_text":"done","action_response":{"actions":[1,2]},"video_event":{"type":"completed"}}),vec![media.clone()]).unwrap();}
        let finished=state.finish();let content=finished[0]["choices"][0]["message"]["content"].as_array().unwrap();
        assert_eq!(content.len(),5);assert_eq!(content[0],json!({"type":"text","text":"donedone"}));
        assert_eq!(content[1],media);assert_eq!(content[2],json!({"type":"action","action":{"actions":[1,2]}}));
        assert_eq!(content[3],content[4]);
    }
    #[test]
    fn split_reasoning_tags_and_unicode_flush_correctly() {
        let mut state=state(true);state.options.reasoning_tags=true;state.in_reasoning=true;
        let mut frames=vec![];
        for text in ["<thi","nk>思考","</thi","nk>回答🙂"] {frames.extend(state.frame("wait",json!({"output_text":text}),vec![]).unwrap());}
        frames.extend(state.finish());
        let reasoning:String=frames.iter().filter_map(|v|delta(v)["reasoning_content"].as_str()).collect();
        let output:String=frames.iter().filter_map(|v|delta(v)["content"].as_str()).collect();
        assert_eq!(reasoning,"思考");assert_eq!(output,"回答🙂");
    }
    #[test]
    fn pcm_stream_and_complete_response_share_samples() {
        let first=super::super::http_audio::pcm_part(&[1,2],24000,1).unwrap();
        let second=super::super::http_audio::pcm_part(&[3,4],24000,1).unwrap();
        for stream in [false,true] {
            let mut state=super::tests::state(stream);
            state.options.audio_field=Some("samples".into());
            let frames=state.frame("wait",json!({"samples":first}),vec![]).unwrap();
            state.frame("wait",json!({"samples":second}),vec![]).unwrap();
            if stream {assert_eq!(frames[0]["choices"][0]["delta"]["audio"],first);}
            else {assert!(frames.is_empty());}
            let finish=state.finish();
            if !stream {
                let data=finish[0]["choices"][0]["message"]["audio"]["data"].as_str().unwrap();
                assert_eq!(&base64::decode(data).unwrap()[44..],&[1,2,3,4]);
            }
            assert!(state.frame("wait",json!({"samples":first}),vec![]).unwrap().is_empty());
        }
    }
    #[test]
    fn acknowledgement_error_and_final_sse_shape_are_stable() {
        let mut state=state(true);let ack=state.frame("ack",json!({}),vec![]).unwrap();
        assert_eq!(ack[0]["object"],"chat.completion.chunk");assert_eq!(delta(&ack[0]),&json!({"role":"assistant","content":""}));
        let errors=state.frame("error",json!("failed"),vec![]).unwrap();assert_eq!(errors[0]["error"]["message"],"failed");
        let finish=state.finish();assert_eq!(finish[0]["choices"][0]["finish_reason"],"error");
        assert!(state.encode(finish,true).ends_with(b"data: [DONE]\n\n"));
        let mut state=super::tests::state(false);state.frame("error",json!("failed"),vec![]).unwrap();
        assert_eq!(state.finish(),vec![json!({"error":{"message":"failed","type":"server_error"}})]);
    }
}

/// Transcription framing shares the native graph stream terminal ownership.
#[derive(Default)]
pub struct TranscriptionState {
    counter: TokenCounter,
    text: String,
    timestamps: Option<Value>,
    error: Option<String>,
    finished: bool,
}
impl TranscriptionState {
    pub fn frame(&mut self, kind: &str, payload: &Value) {
        if self.finished { return; }
        if kind == "error" { self.error=Some(text(payload)); }
        else if let Some(payload)=payload.as_object() {
            let has_output=payload.get("output_text").is_some_and(|value|!text(value).is_empty());
            if let Err(error)=self.counter.observe(payload,has_output,kind=="finish") {
                self.error=Some(error.to_string());
                return;
            }
            if let Some(value)=payload.get("output_text") { self.text.push_str(&text(value)); }
            if let Some(value)=payload.get("timestamps").filter(|value|!value.is_null()) { self.timestamps=Some(value.clone()); }
        }
    }
    pub fn write(&mut self, bytes: &[u8]) {
        for line in String::from_utf8_lossy(bytes).lines() {
            if let Ok(frame)=serde_json::from_str::<Value>(line) {
                self.frame(frame["kind"].as_str().unwrap_or(""), &frame["data"]);
            }
        }
    }
    pub fn finish(&mut self) -> Option<Value> {
        if self.finished { return None; }
        self.finished=true;
        Some(if let Some(error)=self.error.as_ref().filter(|error|!error.is_empty()) {
            json!({"error":{"message":error,"type":"server_error"}})
        } else {
            let mut result=json!({"text":self.text});
            if let Some(total)=self.counter.total { result["usage"]=json!({"completion_tokens":total}); }
            if let Some(timestamps)=&self.timestamps { result["timestamps"]=timestamps.clone(); }
            result
        })
    }
}
#[cfg(test)]
mod transcription_tests {
    use super::*;
    #[test]
    fn accumulation_timestamps_and_finish_are_owned_once() {
        let mut state=TranscriptionState::default();
        state.frame("wait",&json!({"output_text":["你","好"],"timestamps":[1]}));
        state.write(b"invalid\n{\"kind\":\"finish\",\"data\":{\"timestamps\":[2]}}\n");
        assert_eq!(state.finish(),Some(json!({"text":"你好","timestamps":[2]})));
        state.frame("wait",&json!({"output_text":"late"}));
        assert_eq!(state.finish(),None);
    }
    #[test]
    fn real_token_ids_are_counted_once_and_terminal_usage_is_authoritative() {
        let mut state=TranscriptionState::default();
        state.frame("wait",&json!({"output_text":"hello", "output_tokens":[10,11]}));
        state.frame("wait",&json!({"output_text":" world", "output_tokens":[12]}));
        state.frame("finish",&json!({"full_output_tokens":[10,11,12]}));
        let response=state.finish().unwrap();
        assert_eq!(response["text"],"hello world");
        assert_eq!(response["usage"]["completion_tokens"],3);
    }
    #[test]
    fn unknown_counts_are_not_invented_and_final_usage_can_restore_them() {
        let mut unknown=TranscriptionState::default();
        unknown.frame("wait",&json!({"output_text":"many characters"}));
        assert!(unknown.finish().unwrap().get("usage").is_none());
        let mut final_usage=TranscriptionState::default();
        final_usage.frame("wait",&json!({"output_text":"many characters"}));
        final_usage.frame("finish",&json!({"usage":{"completion_tokens":2}}));
        assert_eq!(final_usage.finish().unwrap()["usage"]["completion_tokens"],2);
    }
    #[test]
    fn invalid_or_regressing_token_usage_is_an_error() {
        for value in [json!(-1),json!(2)] {
            let mut state=TranscriptionState::default();
            state.frame("wait",&json!({"output_text":"a","usage":{"completion_tokens":3}}));
            state.frame("finish",&json!({"usage":{"completion_tokens":value}}));
            assert!(state.finish().unwrap().get("error").is_some());
        }
    }
    #[test]
    fn error_supersedes_partial_transcript() {
        let mut state=TranscriptionState::default();
        state.frame("wait",&json!({"output_text":"partial"}));
        state.frame("error",&json!("failed"));
        assert_eq!(state.finish(),Some(json!({"error":{"message":"failed","type":"server_error"}})));
    }
    #[test]
    fn business_finish_preserves_late_error_until_single_transcription_response() {
        let mut state=TranscriptionState::default();
        state.frame("wait",&json!({"output_text":"one"}));
        state.frame("finish",&json!({"timestamps":[1]}));
        state.frame("error",&json!("late physical error"));
        assert_eq!(state.finish().unwrap()["error"]["message"],"late physical error");
        assert!(state.finish().is_none());
    }

}
