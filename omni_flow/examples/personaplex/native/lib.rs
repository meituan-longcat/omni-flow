//! Moshi frame semantics only. Admission, history IO and physical completion
//! belong to Compute Flow's generate owner, not this session business state.
mod service;
use std::io::{Error,ErrorKind,Result};
pub const CODEBOOKS:usize=8;
pub const AUDIO_INITIAL_TOKEN:i64=2048;
pub type Codes=[i64;CODEBOOKS];
fn invalid(message:&str)->Error {Error::new(ErrorKind::InvalidInput,message)}

#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Pending {
    pub sequence:u64,
    pub text:i32,
    pub model:Codes,
    pub user:Codes,
    pub history_len:usize,
}
#[derive(Debug,PartialEq,Eq)]
pub struct Tail {
    /// One-row overwrite. Never truncate+append the historical sequence.
    pub start:usize,
    pub history_len:usize,
    pub kv_prefix:usize,
    pub text:i32,
    pub hash:i32,
    pub model:Codes,
    pub user:Codes,
}
/// Exactly the Python int64 rolling hash over semantic ID, model then user.
/// Wrapping arithmetic retains torch's signed-int64 overflow semantics.
pub fn row_hash(text:i32,model:&Codes,user:&Codes)->i32 {
    const MODULUS:i64=2_147_483_647;
    let mut hash=(i64::from(text)+2).rem_euclid(MODULUS);
    for code in model.iter().chain(user) {
        hash=hash.wrapping_mul(1_000_003).wrapping_add(*code).wrapping_add(2).rem_euclid(MODULUS);
    }
    hash as i32
}
impl Pending {
    pub fn complete(&self,sequence:u64,history_len:usize,current_user:Codes)->Result<Tail> {
        if self.sequence.checked_add(1)!=Some(sequence) || self.history_len!=history_len || history_len==0 {
            return Err(invalid("pending frame sequence/history boundary mismatch"));
        }
        let mut model=self.model;let mut user=self.user;
        if sequence==1 {
            model[1..].fill(AUDIO_INITIAL_TOKEN);user[1..].fill(AUDIO_INITIAL_TOKEN);
        }
        user[0]=current_user[0];
        Ok(Tail {start:history_len-1,history_len,kv_prefix:history_len-1,text:self.text,
            hash:row_hash(self.text,&model,&user),model,user})
    }
}
#[derive(Default)]
pub struct Session {
    pending:Option<Pending>,
    delayed:Option<Codes>,
    output_sequence:u64,
    reset_required:bool,
    decoder_reset:bool,
    conditioning:Option<(String,String)>,
}
#[derive(Debug,PartialEq,Eq)]
pub struct Audio {
    pub sequence:u64,
    pub codes:Codes,
    pub reset_decoder:bool,
}
impl Session {
    /// Called only after the shared owner has completed the requested reset.
    pub fn reset(&mut self) {*self=Self::default();}
    pub fn check(&self)->Result<()> {
        if self.reset_required {return Err(invalid("cancelled/failed frame requires explicit reset"));} Ok(())
    }
    /// Initial conditioning is committed only after its real input IO fence.
    pub fn conditioning_completed(&mut self,voice:String,persona:String)->Result<()> {
        self.check()?;self.conditioning=Some((voice,persona));self.decoder_reset=true;Ok(())
    }
    pub fn validate_conditioning(&self,voice:&str,persona:&str)->Result<()> {
        self.check()?;
        if (!voice.is_empty() || !persona.is_empty()) && self.conditioning.as_ref().is_some_and(|(v,p)|
            v!=if voice.is_empty(){"NATF2.pt"}else{voice} ||
            p!=if persona.is_empty(){"You are a helpful, natural spoken-dialogue assistant."}else{persona}) {
            return Err(invalid("voice/persona cannot change inside a live session; reset first"));
        }
        Ok(())
    }
    /// Fallback is read by the shared native history provider. A held session
    /// may never substitute an MM snapshot for missing private pending state.
    pub fn tail(&self,sequence:u64,history_len:usize,current_user:Codes,held:bool,
        fallback:Option<&Pending>)->Result<Tail> {
        self.check()?;
        let cached=self.pending.as_ref().filter(|row|row.sequence.checked_add(1)==Some(sequence)
            && row.history_len==history_len);
        if held && cached.is_none() {return Err(invalid("held continuation requires consecutive pending state"));}
        cached.or(fallback).ok_or_else(||invalid("missing pending history row"))?
            .complete(sequence,history_len,current_user)
    }
    /// The caller exhausts generate and validates all publication receipts
    /// before committing this state and exposing the resulting audio frame.
    pub fn generated(&mut self,sequence:u64,text:i32,model:Codes,user:Codes,
        history_len:usize,final_frame:bool)->Result<Option<Audio>> {
        self.check()?;
        let history_len=history_len.checked_add(1).ok_or_else(||invalid("history length overflow"))?;
        let aligned=if let Some(previous)=self.delayed {
            let next=self.output_sequence.checked_add(1).ok_or_else(||invalid("audio sequence overflow"))?;
            let mut codes=model;codes[0]=previous[0];
            let audio=Audio {sequence:self.output_sequence,codes,reset_decoder:self.decoder_reset};
            self.output_sequence=next;Some(audio)
        }else if final_frame {
            self.cancel();return Err(invalid("cannot finalize before Moshi has a successor frame"));
        }else{None};
        self.delayed=Some(model);
        self.pending=Some(Pending {sequence,text,model,user,history_len});
        if aligned.is_some() {self.decoder_reset=false;}
        if final_frame {self.pending=None;self.delayed=None;self.output_sequence=0;self.reset_required=true;}
        Ok(aligned)
    }
    /// Also applies to idle sessions between two graph activations.
    pub fn cancel(&mut self) {self.pending=None;self.reset_required=true;}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tail_replaces_exact_row_and_preserves_delayed_columns() {
        let pending=Pending {sequence:0,text:17,model:[1,2,3,4,5,6,7,8],user:[11,12,13,14,15,16,17,18],history_len:24};
        let tail=pending.complete(1,24,[21;8]).unwrap();
        assert_eq!((tail.start,tail.kv_prefix,tail.history_len),(23,23,24));
        assert_eq!(tail.model,[1,2048,2048,2048,2048,2048,2048,2048]);
        assert_eq!(tail.user,[21,2048,2048,2048,2048,2048,2048,2048]);
        assert_eq!(pending.model[1],2);
        let later=Pending {sequence:1,..pending};
        let tail=later.complete(2,24,[21;8]).unwrap();
        assert_eq!(tail.user,[21,12,13,14,15,16,17,18]);
        assert!(later.complete(3,24,[21;8]).is_err());
        assert!(later.complete(2,23,[21;8]).is_err());
    }
    #[test]
    fn hash_matches_python_torch_signed_integer_semantics() {
        // Reference: compute_flow.llm.tts.modeling.hash_audio_code_rows.
        assert_eq!(row_hash(17,&[1,2048,2048,2048,2048,2048,2048,2048],
            &[21,2048,2048,2048,2048,2048,2048,2048]),2_008_039_549);
        assert_eq!(row_hash(-1,&[-1;8],&[2048;8]),1_948_518_661);
        assert_eq!(row_hash(i32::MAX,&[i64::MAX;8],&[i64::MIN;8]),1_414_160_123);
    }
    #[test]
    fn hold_requires_private_pending_and_cancel_requires_reset() {
        let fallback=Pending {sequence:0,text:17,model:[1;8],user:[2;8],history_len:24};
        let mut state=Session::default();
        assert!(state.tail(1,24,[3;8],true,Some(&fallback)).is_err());
        assert!(state.tail(1,24,[3;8],false,Some(&fallback)).is_ok());
        state.generated(0,17,[1;8],[2;8],23,false).unwrap();
        assert!(state.tail(1,24,[3;8],true,None).is_ok());
        state.cancel();assert!(state.check().is_err());
        state.reset();assert!(state.check().is_ok());
    }
    #[test]
    fn acoustic_delay_owns_values_and_finalization_needs_successor() {
        let mut state=Session::default();
        state.conditioning_completed("NATF2.pt".into(),"persona".into()).unwrap();
        assert!(state.validate_conditioning("other.pt","persona").is_err());
        assert!(state.generated(0,7,[1;8],[3;8],10,false).unwrap().is_none());
        let audio=state.generated(1,8,[2;8],[4;8],11,true).unwrap().unwrap();
        assert_eq!(audio,Audio {sequence:0,codes:[1,2,2,2,2,2,2,2],reset_decoder:true});
        assert!(state.check().is_err());
        state.reset();assert!(state.generated(0,7,[1;8],[3;8],10,true).is_err());
        assert!(state.check().is_err());
    }
}

/// Per-frame data projected into the ordinary generate contract. This is not
/// another generate implementation: the shared engine still runs admission,
/// prefill/decode, publication validation and cancellation.
pub struct Frame {
    pub sequence:u64,
    pub generation:String,
    pub final_frame:bool,
    pub history_len:usize,
    pub kv_prefix:usize,
    pub actual_prefill:bool,
    pub user:Codes,
}
impl Frame {
    pub fn prepare(&self,mut inputs:serde_json::Map<String,serde_json::Value>,
        mut sampling:serde_json::Map<String,serde_json::Value>,
        mut extra:serde_json::Map<String,serde_json::Value>)->Result<serde_json::Map<String,serde_json::Value>> {
        use serde_json::json;
        if self.kv_prefix>self.history_len {return Err(invalid("invalid PersonaPlex KV prefix boundary"));}
        // Preserve only prepared history inputs, exactly as _generate_admitted.
        inputs.retain(|name,_|matches!(name.as_str(),"input_start_len"|"joined_input_ids"|
            "joined_hash_ids"|"joined_emb"|"moshi_user_codes"|"moshi_model_codes"));
        sampling.insert("max_new_tokens".into(),json!(1));
        extra.insert("moshi_current_user_codes".into(),json!(self.user));
        extra.insert("moshi_frame_sequence_no".into(),json!(self.sequence));
        extra.insert("moshi_requested_prefill".into(),json!(self.actual_prefill));
        extra.insert("moshi_generation_id".into(),json!(self.generation));
        inputs.extend([
            ("prefill_len".into(),json!(self.history_len)),("kv_prefix_len".into(),json!(self.kv_prefix)),
            ("max_new_tokens".into(),json!(1)),("sampling_params".into(),json!(serde_json::Value::Object(sampling).to_string())),
            ("input_extra_infos".into(),json!(serde_json::Value::Object(extra).to_string())),
        ]);
        Ok(inputs)
    }
    /// Called after base generate has produced its terminal frame AND joined
    /// all publication receipts. Returned values use ordinary graph encoding.
    pub fn completed(&self,state:&mut Session,text:String,tokens:Vec<i32>,model:Option<Codes>)
        ->Result<serde_json::Map<String,serde_json::Value>> {
        use serde_json::json;
        let result=(|| {
            let model=model.ok_or_else(||invalid("external model did not publish audio_codes"))?;
            let token=*tokens.last().ok_or_else(||invalid("generation produced no text token for pending row"))?;
            let audio=state.generated(self.sequence,token,model,self.user,self.history_len,self.final_frame)?;
            let mut output=serde_json::Map::from_iter([
                ("output_text".into(),json!(text)),("output_tokens".into(),json!(tokens)),
                ("text_sequence_no".into(),json!(self.sequence)),
                ("model_metadata".into(),json!(json!({"schema_version":1,"history_position":self.history_len,
                    "prefill":self.actual_prefill,"warmup":audio.is_none(),"user_codes":self.user}).to_string())),
            ]);
            if let Some(audio)=audio {
                output.extend([
                    ("audio_codes".into(),json!(audio.codes)),("sequence_no".into(),json!(audio.sequence)),
                    ("is_final".into(),json!(self.final_frame)),("frame_count".into(),json!(1)),
                    ("generation_id".into(),json!(self.generation)),
                    ("decoder_context".into(),json!(json!({"sample_rate":24000,"frame_samples":1920,
                        "generation_id":self.generation,"reset_stream":audio.reset_decoder}).to_string())),
                ]);
            }
            Ok(output)
        })();
        if result.is_err() {state.cancel();}
        result
    }
}

#[cfg(test)]
mod frame_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn frame_uses_one_temporal_position_and_preserves_sampling_policy() {
        let frame=Frame {sequence:4,generation:"stream".into(),final_frame:false,
            history_len:9,kv_prefix:8,actual_prefill:false,user:[3;8]};
        let inputs=frame.prepare(serde_json::from_value(json!({"joined_input_ids":[7],
            "input_start_len":8,"moshi_user_codes":vec![[3;8]],"unrelated":true})).unwrap(),
            serde_json::from_value(json!({"temperature":0.7,"max_new_tokens":99})).unwrap(),
            serde_json::from_value(json!({"business":"kept"})).unwrap()).unwrap();
        assert!(!inputs.contains_key("unrelated"));
        assert_eq!(inputs["max_new_tokens"],1);assert_eq!(inputs["prefill_len"],9);
        let sampling:serde_json::Value=serde_json::from_str(inputs["sampling_params"].as_str().unwrap()).unwrap();
        assert_eq!(sampling,json!({"temperature":0.7,"max_new_tokens":1}));
        let extra:serde_json::Value=serde_json::from_str(inputs["input_extra_infos"].as_str().unwrap()).unwrap();
        assert_eq!(extra["business"],"kept");assert_eq!(extra["moshi_current_user_codes"],json!(vec![3;8]));
    }
    #[test]
    fn terminal_projection_matches_warmup_then_audio_and_rejects_missing_results() {
        let mut state=Session::default();
        state.conditioning_completed("NATF2.pt".into(),"persona".into()).unwrap();
        let mut frame=Frame {sequence:0,generation:"stream".into(),final_frame:false,
            history_len:10,kv_prefix:0,actual_prefill:true,user:[3;8]};
        let first=frame.completed(&mut state,"a".into(),vec![7],Some([1;8])).unwrap();
        assert!(!first.contains_key("audio_codes"));
        frame.sequence=1;frame.actual_prefill=false;frame.history_len=11;frame.kv_prefix=10;
        let second=frame.completed(&mut state,"b".into(),vec![8],Some([2;8])).unwrap();
        assert_eq!(second["audio_codes"],json!([1,2,2,2,2,2,2,2]));
        assert_eq!(second["sequence_no"],0);assert_eq!(second["frame_count"],1);
        let context:serde_json::Value=serde_json::from_str(second["decoder_context"].as_str().unwrap()).unwrap();
        assert_eq!(context["reset_stream"],true);
        assert!(frame.completed(&mut state,String::new(),vec![],Some([2;8])).is_err());
        assert!(state.check().is_err());
    }
}
