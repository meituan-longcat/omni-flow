//! OpenVLA discrete and OFT action-prefix policies.
use omni_flow_compute_entry::{tokenizer::RequestCodec, Error, Result};
use omni_flow_compute_entry_graph::{vla, RequestParser};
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
    pad_token_id: u32,
    stats: Map<String, Value>,
    #[serde(default)]
    vocab_size: u64,
    #[serde(default)]
    n_action_bins: u64,
}
struct Assets {
    codec: RequestCodec,
    config: Config,
}
impl Assets {
    fn new(v: Value) -> omni_flow_control::Result<Self> {
        let c: Config = serde_json::from_value(v)
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
        let codec = RequestCodec::new(&c.tokenizer_json, None, None)
            .map_err(omni_flow_control::Error::Protocol)?;
        Ok(Self { codec, config: c })
    }
    fn prompt(&self, task: &str) -> Result<Vec<Value>> {
        let result=self.codec.process(&json!({"text":format!("In: What action should the robot take to {}?\nOut:",task.to_lowercase()),"add_special_tokens":true})).map_err(invalid)?;
        let mut ids = result["input_ids"].as_array().unwrap().clone();
        if ids.is_empty() {
            return Err(invalid("OpenVLA prompt cannot be empty"));
        }
        if ids.last() != Some(&json!(29871)) {
            ids.push(json!(29871));
        }
        Ok(ids)
    }
    fn image(
        &self,
        name: &str,
        payload: &Value,
        offset: usize,
        count: usize,
    ) -> Map<String, Value> {
        json!({"vit_image":payload,"modality_offset":offset,"modality_source_length":1,"modality_count":count,
    "hash_id":vla::hash31(&json!({"camera":name,"image":payload})),"pad_token_id":self.config.pad_token_id}).as_object().unwrap().clone()
    }
}
struct Discrete(Assets);
struct Oft(Assets);
impl RequestParser for Discrete {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn tensor_dtypes(&self) -> &'static [(&'static str, omni_flow_compute_entry_graph::Dtype)] {
        &[("full_text_ids", omni_flow_compute_entry_graph::Dtype::I32)]
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let r = vla::parse(fields, "openvla")?;
        if r.images.len() != 1 {
            return Err(invalid("vanilla OpenVLA requires exactly one image"));
        }
        let (name, image) = r.images.iter().next().unwrap();
        let mut ids = self.0.prompt(&r.task)?;
        ids.insert(1, json!(self.0.config.pad_token_id));
        let (key, stats) = vla::select_stats(&self.0.config.stats, r.unnorm_key.as_deref())?;
        let action = stats
            .get("action")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("statistics must contain action"))?;
        let dim = action
            .get("q01")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("action statistics require q01"))?
            .len();
        let action: Map<String, Value> = action
            .iter()
            .filter(|(k, _)| ["q01", "q99", "mask"].contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let context = json!({"action_dim":dim,"vocab_size":self.0.config.vocab_size,"n_action_bins":self.0.config.n_action_bins,"action_stats":action,"unnorm_key":key});
        Ok(vec![self.0.image(name,image,1,1),json!({"full_text_ids":ids,"modality_count":1,"request_step":-1,"max_new_tokens":dim,"vit_count":1,
        "sampling_params":json!({"temperature":0.,"max_new_tokens":dim,"skip_special_tokens":false}).to_string(),"decode_context":context.to_string()}).as_object().unwrap().clone()])
    }
}
impl RequestParser for Oft {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn tensor_dtypes(&self) -> &'static [(&'static str, omni_flow_compute_entry_graph::Dtype)] {
        &[
            ("full_text_ids", omni_flow_compute_entry_graph::Dtype::I32),
            (
                "action_token_mask",
                omni_flow_compute_entry_graph::Dtype::Bool,
            ),
            (
                "normalized_proprio",
                omni_flow_compute_entry_graph::Dtype::F32,
            ),
        ]
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let r = vla::parse(fields, "openvla-oft")?;
        let primary: Vec<_> = ["full_image", "image", "camera1"]
            .into_iter()
            .filter(|k| r.images.contains_key(*k))
            .map(str::to_owned)
            .collect();
        let mut wrist: Vec<_> = r
            .images
            .keys()
            .filter(|k| k.to_lowercase().contains("wrist"))
            .cloned()
            .collect();
        wrist.sort();
        let mut remainder: Vec<_> = r
            .images
            .keys()
            .filter(|k| !primary.contains(k) && !wrist.contains(k))
            .cloned()
            .collect();
        remainder.sort();
        let mut order = primary.into_iter().take(1).collect::<Vec<_>>();
        order.extend(wrist);
        order.extend(remainder);
        if order.len() != 2 {
            return Err(invalid(
                "LIBERO OpenVLA-OFT requires exactly two images (primary + wrist)",
            ));
        }
        let mut ids = self.0.prompt(&r.task)?;
        let prompt_len = ids.len();
        let mut mask = vec![false; prompt_len];
        ids.extend(vec![json!(1); 56]);
        ids.push(json!(2));
        mask.extend(vec![true; 56]);
        mask.push(false);
        for _ in 0..3 {
            ids.insert(1, json!(self.0.config.pad_token_id));
            mask.insert(1, false);
        }
        let (key, stats) = vla::select_stats(&self.0.config.stats, r.unnorm_key.as_deref())?;
        let action = stats
            .get("action")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("OFT statistics must contain action"))?;
        let action: Map<String, Value> = action
            .iter()
            .filter(|(k, _)| ["q01", "q99", "mask"].contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let proprio = stats
            .get("proprio")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("OFT statistics must contain proprio"))?;
        let vector = |name: &str| -> Result<Vec<f32>> {
            proprio
                .get(name)
                .and_then(Value::as_array)
                .filter(|v| v.len() == 8)
                .ok_or_else(|| invalid("OFT proprio statistics must have 8 values"))?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .map(|v| v as f32)
                        .ok_or_else(|| invalid("proprio statistics must be numeric"))
                })
                .collect()
        };
        if r.state.len() != 8 {
            return Err(invalid("OpenVLA-OFT proprio must have 8 values"));
        }
        let low = vector("q01")?;
        let high = vector("q99")?;
        let state: Vec<f32> = r
            .state
            .iter()
            .enumerate()
            .map(|(i, v)| {
                (2f32 * (*v as f32 - low[i]) / (high[i] - low[i] + 1e-8f32) - 1f32).clamp(-1., 1.)
            })
            .collect();
        let mut frames = order
            .iter()
            .enumerate()
            .map(|(i, k)| self.0.image(k, &r.images[k], i + 1, 2))
            .collect::<Vec<_>>();
        frames.push(json!({"full_text_ids":ids,"action_token_mask":mask,"modality_count":2,"request_step":-1,"max_new_tokens":1,"vit_count":2,
        "sampling_params":json!({"temperature":0.,"max_new_tokens":1}).to_string(),"normalized_proprio":state,"proprio_hash_id":vla::hash31(&json!(r.state)),
        "decode_context":json!({"action_dim":7,"chunk_size":8,"normalization_mode":"quantiles","action_stats":action,"unnorm_key":key}).to_string()}).as_object().unwrap().clone());
        Ok(frames)
    }
}
struct Adapter(Arc<dyn RequestParser>);
impl Transform for Adapter {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        self.0.execution_contract()
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        self.0
            .parse(
                v.as_object()
                    .ok_or_else(|| omni_flow_control::Error::Protocol("expected fields".into()))?
                    .clone(),
            )
            .map(|v| json!(v))
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "openvla.prepare_request",
        Arc::new(|v| {
            Ok(Implementation::Transform(Arc::new(Adapter(Arc::new(
                Discrete(Assets::new(v)?),
            )))))
        }),
    )?;
    r.register(
        "openvla_oft.prepare_request",
        Arc::new(|v| {
            Ok(Implementation::Transform(Arc::new(Adapter(Arc::new(Oft(
                Assets::new(v)?,
            ))))))
        }),
    )?;
    r.register_with_context(
        "openvla.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(Discrete(Assets::new(v)?)),
                c,
            )
        }),
    )?;
    r.register_with_context(
        "openvla_oft.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(Oft(Assets::new(v)?)),
                c,
            )
        }),
    )
}
