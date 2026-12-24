//! SmolVLA camera/text/state layout and action normalization metadata.
use omni_flow_compute_entry::{tokenizer::RequestCodec, Error, Result};
use omni_flow_compute_entry_graph::{vla, RequestContext, RequestParser};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::Arc;
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    tokenizer_json: String,
    tokenizer_max_length: usize,
    camera_names: Vec<String>,
    num_steps: u64,
    action_dim: usize,
    adapt_to_pi_aloha: bool,
    stats: Map<String, Value>,
}
struct Parser {
    codec: RequestCodec,
    c: Config,
    packed: bool,
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn tensor_dtypes(&self) -> &'static [(&'static str, omni_flow_compute_entry_graph::Dtype)] {
        &[
            ("full_text_ids", omni_flow_compute_entry_graph::Dtype::I32),
            (
                "language_attention_mask",
                omni_flow_compute_entry_graph::Dtype::Bool,
            ),
            (
                "normalized_state",
                omni_flow_compute_entry_graph::Dtype::F32,
            ),
        ]
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        self.parse_with_context(fields, &RequestContext::default())
    }
    fn parse_with_context(
        &self,
        fields: Map<String, Value>,
        context: &RequestContext,
    ) -> Result<Vec<Map<String, Value>>> {
        let r = vla::parse(fields, "smolvla")?;
        let encoded=self.codec.process(&json!({"text":format!("{}\n",r.task.trim_end_matches('\n')),"add_special_tokens":true,"return_attention_mask":true,"padding":true,"max_length":self.c.tokenizer_max_length,"truncation":true,"truncation_side":"left","padding_side":"right","pad_token_id":2})).map_err(invalid)?;
        let mut order = self
            .c
            .camera_names
            .iter()
            .filter(|k| r.images.contains_key(*k))
            .cloned()
            .collect::<Vec<_>>();
        let mut rest = r
            .images
            .keys()
            .filter(|k| !order.contains(k))
            .cloned()
            .collect::<Vec<_>>();
        rest.sort();
        order.extend(rest);
        let request_id = r.request_id.as_deref().unwrap_or(&context.request_id);
        let mut frames = vec![];
        let modality_count = if self.packed {
            let cameras: Vec<Value> = order.iter().map(|k| r.images[k].clone()).collect();
            frames.push(json!({
                "vit_image": {"cameras": cameras},
                "modality_offset": 0,
                "modality_source_length": order.len(),
                "hash_id": vla::hash31(&json!({"cameras": order, "request": request_id})),
                "pad_token_id": 2
            }).as_object().unwrap().clone());
            1usize
        } else {
            for (i, k) in order.iter().enumerate() {
                frames.push(json!({"vit_image":r.images[k],"modality_offset":i,"modality_source_length":1,"hash_id":vla::hash31(&json!({"camera":k,"request":request_id})),"pad_token_id":2}).as_object().unwrap().clone());
            }
            order.len()
        };
        let mut ids = vec![json!(2); order.len()];
        ids.extend(encoded["input_ids"].as_array().unwrap().clone());
        ids.push(json!(2));
        let mask = encoded["attention_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap_or(0) != 0)
            .collect::<Vec<_>>();
        let seed = r.seed.unwrap_or_else(|| {
            vla::hash31(&json!(format!(
                "{}:{}",
                context.session_id, context.request_id
            ))) as i64
        });
        let mut diffusion = r.inference;
        diffusion
            .entry("num_steps")
            .or_insert(json!(self.c.num_steps));
        let (key, stats) = vla::select_stats(&self.c.stats, r.unnorm_key.as_deref())?;
        let state = r.state.iter().map(|v| *v as f32).collect::<Vec<_>>();
        frames.push(json!({"full_text_ids":ids,"modality_count":modality_count,"normalized_state":state,"language_attention_mask":mask,"state_hash_id":vla::hash31(&json!(r.state)),"action_seed":seed,
        "diffusion_params":json!(diffusion).to_string(),"decode_context":json!({"action_dim":self.c.action_dim,"adapt_to_pi_aloha":self.c.adapt_to_pi_aloha,"normalization_mode":"mean_std","action_stats":{"mean":stats["mean"],"std":stats["std"]},"unnorm_key":key}).to_string()}).as_object().unwrap().clone());
        Ok(frames)
    }
}
impl Transform for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, mut v: Value) -> omni_flow_control::Result<Value> {
        let ctx = RequestContext {
            session_id: v
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .into(),
            request_id: v
                .get("request_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .into(),
        };
        let f = v
            .as_object_mut()
            .ok_or_else(|| omni_flow_control::Error::Protocol("expected fields".into()))?;
        f.remove("session_id");
        f.remove("request_id");
        self.parse_with_context(f.clone(), &ctx)
            .map(|v| json!(v))
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
fn parser(v: Value, packed: bool) -> omni_flow_control::Result<Parser> {
    let c: Config =
        serde_json::from_value(v).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
    let codec = RequestCodec::new(&c.tokenizer_json, None, None)
        .map_err(omni_flow_control::Error::Protocol)?;
    Ok(Parser { codec, c, packed })
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "smolvla.prepare_request",
        Arc::new(|v| Ok(Implementation::Transform(Arc::new(parser(v, false)?)))),
    )?;
    r.register_with_context(
        "smolvla.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v, false)?),
                c,
            )
        }),
    )?;
    r.register_with_context(
        "smolvla.parse_request_packed",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v, true)?),
                c,
            )
        }),
    )
}
