//! Explicit benchmark-only tokenization mask. No alternate MM lifecycle.
use super::*;
use serde::Deserialize;
use serde_json::{json,Value};
#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FixedTokens {pub tokens:usize,pub token_id:i32}
impl FixedTokens {
 pub fn validate(&self)->Result<()> {
  if self.tokens==0 || self.tokens>omni_native_runtime::DEFAULT_MAX_FRAME_BYTES/8-1024 || self.token_id<0 {
   return Err(invalid("fixed token benchmark requires bounded positive rows and nonnegative token ID"));
  } Ok(())
 }
 pub fn prepare(&self,parser:&Parser,mut fields:Fields)->Result<graph_output::DenseFields> {
  // Explicitly mask only text/tokenization inputs. Sampling, step and extra
  // controls still use the original parser; large JSON token arrays are absent.
  let request=fields.get_mut("input_request").and_then(Value::as_object_mut)
   .ok_or_else(||invalid("fixed token benchmark requires an object request"))?;
  for name in ["messages","tools","raw_text","chat_template_kwargs","input_ids"] {request.remove(name);}
  if let Some(extra)=request.get_mut("extra_body").and_then(Value::as_object_mut) {
   for name in ["messages","tools","raw_text","chat_template_kwargs","input_ids"] {extra.remove(name);}
  }
  let controls=parser.parse_borrowed_tokens(fields,&json!([self.token_id])).map_err(invalid)?;
  let mut dense=graph_output::dense_fields(controls,&[]).map_err(invalid)?;
  let token=i64::from(self.token_id).to_le_bytes();
  let mut bytes=Vec::with_capacity(self.tokens*8);
  for _ in 0..self.tokens {bytes.extend_from_slice(&token);}
  dense.tensors.insert("full_text_ids".into(),output::DenseTensor {
   spec:omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(Dtype::I64,vec![self.tokens]),bytes});
  Ok(dense)
 }
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test]
 fn fixed_tensor_uses_controls_and_owned_bytes() {
  let tokenizer=tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::builder()
   .vocab([("[UNK]".into(),0)].into_iter().collect()).unk_token("[UNK]".into()).build().unwrap());
  let parser=Parser::new(Config {tokenizer_json:tokenizer.to_string(false).unwrap(),
   chat_template:Some("{{ raise_exception('tokenizer must be masked') }}".into()),
   chat_templates:Default::default(),special_tokens:Default::default(),
   content_formats:std::collections::HashMap::from([("chat".into(),"string".into())])}).unwrap();
  let fixed=FixedTokens {tokens:64,token_id:7};fixed.validate().unwrap();
  let fields=json!({"input_request":{"messages":[{"role":"user","content":"text"}],"step":9,
    "sampling_params":{"max_new_tokens":256},"input_extra_infos":{"test":true}}}).as_object().unwrap().clone();
  let dense=fixed.prepare(&parser,fields).unwrap();
  let tensor=&dense.tensors["full_text_ids"];
  assert_eq!(tensor.spec.shape,[64]);assert_eq!(tensor.spec.dtype,Dtype::I64);
  assert_eq!(tensor.bytes.len(),512);assert!(tensor.bytes.chunks_exact(8).all(|v|v==7i64.to_le_bytes()));
  for config in [FixedTokens{tokens:0,token_id:1},FixedTokens{tokens:1,token_id:-1},FixedTokens{tokens:usize::MAX,token_id:1}] {assert!(config.validate().is_err());}
 }
}
