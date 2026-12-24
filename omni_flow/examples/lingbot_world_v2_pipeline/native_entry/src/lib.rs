//! LingBot video input contract; action/camera computation stays on the model.
use omni_flow_compute_entry::{Error, Result};
use omni_flow_compute_entry_graph::{request, RequestParser};
use omni_flow_control::extensions::Registry;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::Arc;
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    max_frames: u64,
}
struct Parser(Config);
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn blocking_io(&self) -> bool {
        true
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let allowed = [
            "prompt",
            "image",
            "action_path",
            "interactive",
            "pause_when_idle",
            "num_frames",
            "fps",
            "seed",
            "generation_id",
        ];
        let r = request::strict_business_object(fields, &allowed)?;
        let common = request::parse_common_video_fields(
            &r,
            request::VideoCommonSpec {
                default_frames: 81,
                min_frames: 5,
                max_frames: self.0.max_frames,
                default_fps: 16.0,
                default_seed: 42,
                max_prompt_chars: 32000,
            },
        )?;
        request::validate_nonempty_prompt(&common.prompt, 32000)?;
        let image = request::local_path(&request::optional_string(&r, "image")?, false)?;
        let action = request::optional_string(&r, "action_path")?;
        let action = if action.is_empty() {
            action
        } else {
            request::local_path(&action, true)?
        };
        if common.interactive == !action.is_empty() {
            return Err(invalid(
                "choose exactly one of interactive=true or action_path",
            ));
        }
        let pause = r
            .get("pause_when_idle")
            .unwrap_or(&json!(false))
            .as_bool()
            .ok_or_else(|| invalid("pause_when_idle must be a boolean"))?;
        if pause && !common.interactive {
            return Err(invalid("pause_when_idle requires interactive=true"));
        }
        request::timed_video_frame(
            json!({"prompt":common.prompt,"image":image,"action_path":action,"interactive":common.interactive,
        "pause_when_idle":pause,"num_frames":common.num_frames,"fps":common.fps,"seed":common.seed,"generation_id":common.generation_id}),
        )
    }
}
fn parser(v: Value) -> omni_flow_control::Result<Parser> {
    serde_json::from_value(v)
        .map(Parser)
        .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register_with_context(
        "lingbot_world.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v)?),
                c,
            )
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_http_envelope_preserves_strict_video_contract() {
        let path = std::env::temp_dir().join(format!("lingbot_world_v2_pipeline-http-contract-{}", std::process::id()));
        std::fs::write(&path, b"parser only validates file existence").unwrap();
        let business = json!({"prompt":"a scene", "image":path.to_str().unwrap(), "interactive":true,
            "num_frames":13, "fps":16.0, "seed":42, "generation_id":"test"});
        let parser = Parser(Config { max_frames: 1021 });
        let direct = parser.parse(business.as_object().unwrap().clone()).unwrap();
        let payload = json!({"model":"declared", "messages":[{"role":"user","content":""}],
            "omni_input":business, "seed":42, "stream":true, "graph_name":"generate",
            "metadata":{"session_id":"s"}, "timeout":60});
        let envelope = omni_flow_compute_entry::http_request::graph_request(
            payload.as_object().unwrap(), &json!([]), &[]).unwrap();
        let from_http = parser.parse(envelope["input_params"].as_object().unwrap().clone()).unwrap();
        let normalized = |frames: &[Map<String,Value>]| -> Value {
            serde_json::from_str::<Value>(frames[0]["normalized_request"].as_str().unwrap()).unwrap()["request"].clone()
        };
        assert_eq!(normalized(&direct), normalized(&from_http));
        let mut invalid = business.as_object().unwrap().clone();
        invalid.insert("misspelled_option".into(), json!(1));
        assert!(parser.parse(invalid).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
