//! Full Hunyuan graph request lowering. IO and CPU stages share the graph owner.
use super::{invalid, Result};
use omni_flow_compute_entry::tokenizer::RequestCodec;
use omni_flow_compute_entry_graph::{media, request, RequestContext, RequestParser};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use omni_flow_data_flow_v2::sdk::blob::read_service::BlobReader;
use serde_json::{json, Map, Value};
use std::sync::Arc;
struct Parser {
    assets: Value,
    codec: RequestCodec,
    compiler: Arc<dyn Transform>,
    policy: Arc<dyn Transform>,
    gen: Arc<dyn Transform>,
    cond: Arc<dyn Transform>,
    cot: Arc<dyn Transform>,
    joint: Arc<dyn Transform>,
    control: Arc<dyn Transform>,
    reader: Option<BlobReader>,
}
fn call(t: &Arc<dyn Transform>, v: Value) -> Result<Value> {
    t.execution_contract().require_native_framework("Entry request transform execution",false).map_err(|error| invalid(&error))?;
    t.transform(v).map_err(|e| invalid(&e.to_string()))
}
fn number(v: &Value, default: u32) -> u32 {
    v.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .unwrap_or(default)
}
fn sources(messages: &Value) -> Vec<Value> {
    let mut out = vec![];
    if let Some(messages) = messages.as_array() {
        for m in messages {
            if let Some(parts) = m["content"].as_array() {
                for p in parts {
                    if p["type"] == "image_url" {
                        let value = &p["image_url"];
                        let uri = if value.is_object() {
                            &value["url"]
                        } else {
                            value
                        };
                        if uri.as_str().is_some_and(|s| !s.is_empty()) {
                            out.push(value.clone());
                        }
                    }
                }
            }
        }
    }
    out
}
fn uri(source: &Value) -> Option<&str> {
    if source.is_object() {
        source["url"].as_str()
    } else {
        source.as_str()
    }
}
fn prompt(messages: &Value) -> Result<String> {
    let mut out = String::new();
    for message in messages
        .as_array()
        .ok_or_else(|| invalid("messages must be an array"))?
    {
        if message["role"] != "user" {
            continue;
        }
        if let Some(text) = message["content"].as_str() {
            out.push_str(text)
        } else if let Some(parts) = message["content"].as_array() {
            for part in parts {
                if part["type"] == "text" {
                    out.push_str(part["text"].as_str().unwrap_or(""));
                }
            }
        }
    }
    Ok(out)
}
impl Parser {
    fn lower(&self, mut req: Value, dimensions: &[(Value, Value)]) -> Result<Value> {
        let flow = req["_hunyuan_flow"].clone();
        if !flow.is_object() {
            return Ok(req);
        }
        let mut images = sources(&req["messages"]);
        let plan = call(
            &self.policy,
            json!({"operation":"plan","flow":flow,"messages":req["messages"],"has_images":!images.is_empty()}),
        )?;
        let task = plan["task"].as_str().unwrap();
        if task == "understand" {
            let flat = call(
                &self.policy,
                json!({"operation":"flatten","messages":req["messages"]}),
            )?;
            req = json!({"messages":flat["messages"],"sampling_params":req["sampling_params"]});
            images = sources(&req["messages"]);
            if images.is_empty() {
                return Ok(
                    call(&self.policy, json!({"operation":"chat","request":req}))?["request"]
                        .clone(),
                );
            }
            req["raw_text"] = json!(false);
            req["input_extra_infos"] = json!({"mode":"gen_text","cond_image_type":"vae_vit","system_prompt":null,"height":1024,"width":1024});
            return Ok(req);
        }
        let mut diffusion = req
            .get("diffusion_params")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut size = (
            number(
                &diffusion.get("height").cloned().unwrap_or(Value::Null),
                1024,
            ),
            number(
                &diffusion.get("width").cloned().unwrap_or(Value::Null),
                1024,
            ),
        );
        if plan["infer_align_image_size"] == true {
            if let Some(source) = images.first() {
                if let Some((_, dims)) = dimensions.iter().find(|(s, _)| s == source) {
                    if let Ok(d) = serde_json::from_value::<(u32, u32)>(dims.clone()) {
                        size = d;
                    }
                }
            }
        }
        if task == "auto_llm" {
            let selected = call(&self.gen, json!({"size":size}))?;
            size = (
                number(&selected["height"], 1024),
                number(&selected["width"], 1024),
            );
        }
        let mut bot = plan["bot_task"].clone();
        let mut cot = Value::Null;
        if task == "auto_dit" {
            let tokens = flow["cot_tokens"]
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| invalid("auto_dit requires cot_tokens"))?;
            size = serde_json::from_value(call(
                &self.cond,
                json!({"tokens":tokens,"ratio_ids":self.assets["compiler"]["ratios"]}),
            )?)
            .map_err(|_| invalid("invalid CoT resolution"))?;
            let bot_name = bot.as_str().unwrap_or("image");
            let end = if bot_name.contains("recaption") {
                &self.assets["end_recaption"]
            } else {
                &self.assets["end_think"]
            };
            let prefix = if bot_name.split('_').next() == Some("think") {
                &self.assets["think_token"]
            } else {
                &self.assets["recaption_token"]
            };
            cot = call(
                &self.cot,
                json!({"tokens":tokens,"end_id":end,"prefix":prefix,"cleanup":self.assets["cleanup"]}),
            )?;
            bot = json!("image");
        }
        diffusion.insert("height".into(), json!(size.0));
        diffusion.insert("width".into(), json!(size.1));
        call(
            &self.policy,
            json!({"operation":"generation","task":task,"flow":flow,"messages":req["messages"],"diffusion":diffusion,"sampling":req["sampling_params"],"bot_task":bot,"system_prompt":plan["system_prompt"],"cot_text":cot}),
        )
    }
    fn compile_request(
        &self,
        mut req: Value,
        dimensions: Vec<(Value, Value)>,
    ) -> Result<Vec<Map<String, Value>>> {
        req = self.lower(req, &dimensions)?;
        let mut extra = req
            .get("input_extra_infos")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mode = extra
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("gen_text")
            .to_owned();
        let bot = extra
            .get("bot_task")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let images = sources(&req["messages"]);
        let structured = mode == "gen_image"
            || !images.is_empty()
            || ["think", "recaption", "think_recaption"].contains(&bot.as_str());
        let mut compiled = json!({});
        let mut kinds = vec![];
        let mut frames = vec![];
        let ids = if !structured {
            self.codec
                .process(&json!({"text":prompt(&req["messages"])? ,"add_special_tokens":true}))
                .map_err(|e| invalid(&e))?["input_ids"]
                .clone()
        } else {
            let mut diffusion = req
                .get("diffusion_params")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let height = number(
                diffusion
                    .get("height")
                    .or_else(|| extra.get("height"))
                    .unwrap_or(&Value::Null),
                1024,
            );
            let width = number(
                diffusion
                    .get("width")
                    .or_else(|| extra.get("width"))
                    .unwrap_or(&Value::Null),
                1024,
            );
            let generation = if mode == "gen_image" {
                let selected = call(&self.gen, json!({"size":[height,width]}))?;
                for key in ["height", "width", "token_height", "token_width"] {
                    diffusion.insert(key.into(), selected[key].clone());
                }
                req["diffusion_params"] = json!(diffusion);
                json!({"token_height":selected["token_height"],"token_width":selected["token_width"],"base_size":self.assets["gen_base"],"ratio_index":selected["index"]})
            } else {
                Value::Null
            };
            let mut metadata = vec![];
            for source in &images {
                let size = dimensions
                    .iter()
                    .find(|(s, _)| s == source)
                    .map(|(_, v)| v.clone())
                    .filter(|v| v.is_array())
                    .unwrap_or(json!([height, width]));
                let selected = call(&self.cond, json!({"size":size}))?;
                metadata.push(json!({"vae_token_h":selected["token_height"],"vae_token_w":selected["token_width"],"vit_token_count":1024,"image_h":size[0],"image_w":size[1],"base_size":self.assets["cond_base"],"ratio_index":selected["index"]}));
            }
            let cfg = number(extra.get("cfg_factor").unwrap_or(&Value::Null), 1);
            let cot_ar = mode == "gen_text"
                && ["think", "recaption", "think_recaption"].contains(&bot.as_str());
            let result = call(
                &self.compiler,
                json!({"prompt":prompt(&req["messages"])? ,"images":metadata,"mode":mode,
            "bot_task":if mode=="gen_image"{if bot.is_empty(){"image"}else{&bot}}else if cot_ar{bot.split('_').next().unwrap()}else{"auto"},
            "cfg_factor":cfg,"system_prompt":extra.get("system_prompt"),"cond_image_type":extra.get("cond_image_type").filter(|v|!v.is_null()).unwrap_or(&self.assets["cond_image_type"]),
            "cond_timestep":true,"joint":mode!="gen_image"||self.assets["cond_joint"]==true,
            "cot_text":extra.get("cot_text"),"generation":generation}),
            )?;
            let rows = result["rows"]
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| invalid("compiler returned no rows"))?;
            let mut ids = rows[0]
                .as_array()
                .ok_or_else(|| invalid("compiler row must be an array"))?
                .clone();
            if cfg >= 2 && rows.len() >= 2 {
                compiled["_omni_flow_uncond_ids"] = rows[1].clone();
            }
            if mode == "gen_image" {
                let segment = result["segments"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|s| s["kind"] == "gen_trailing")
                    .ok_or_else(|| invalid("missing generation segment"))?;
                let start = segment["start"].as_u64().unwrap() as usize;
                let meta = 1 + usize::from(extra.get("cfg_distilled") == Some(&json!(true)));
                let start = start
                    .checked_sub(meta)
                    .ok_or_else(|| invalid("invalid dynamic start"))?;
                let end = segment["start"].as_u64().unwrap() as usize
                    + generation["token_height"].as_u64().unwrap() as usize
                        * generation["token_width"].as_u64().unwrap() as usize;
                let mut dynamic = vec![];
                for row in rows {
                    let row = row.as_array().unwrap();
                    dynamic.push(
                        row.get(start..end)
                            .ok_or_else(|| invalid("dynamic range exceeds row"))?
                            .to_vec(),
                    );
                }
                compiled["_omni_flow_full_ids_rows"] = json!(rows);
                compiled["_omni_flow_dynamic_ids_rows"] = json!(dynamic);
                ids.truncate(start);
            }
            for segment in result["segments"].as_array().unwrap() {
                let kind = segment["kind"].as_str().unwrap();
                if kind == "gen_trailing" {
                    continue;
                }
                let start = segment["start"].as_u64().unwrap() as usize;
                let end = segment["end"].as_u64().unwrap() as usize;
                let run = ids
                    .get(start..end)
                    .ok_or_else(|| invalid("condition segment exceeds immutable prefix"))?;
                let source = images
                    .get(segment["source_index"].as_u64().unwrap() as usize)
                    .ok_or_else(|| invalid("condition source index"))?;
                let frame = if kind == "cond_joint_image" {
                    let mut payload = segment.clone();
                    payload["url"] = source.clone();
                    call(
                        &self.joint,
                        json!({"start":start,"ids":run,"payload":payload,"separator":self.assets["compiler"]["ids"]["joint_img_sep"]}),
                    )?
                } else {
                    let field = if kind == "cond_vae_image" {
                        "vae_image"
                    } else {
                        "vit_image"
                    };
                    let hash = omni_flow_compute_entry_graph::multimodal::content_hash(
                        &json!({"version":"modality-content-v1","modality":kind,"pad_token_id":run[0],"payload":source,"input_extra_infos":extra,"diffusion_params":req.get("diffusion_params").cloned().unwrap_or(json!({}))}),
                    )?;
                    json!({"pad_token_id":run[0],"hash_id":hash,"modality_offset":start,"modality_source_length":end-start,field:source})
                };
                kinds.push(json!(kind));
                frames.push(frame.as_object().unwrap().clone());
            }
            json!(ids)
        };
        req["input_extra_infos"] = json!(std::mem::take(&mut extra));
        let req = req.as_object().unwrap();
        let mut controls = request::controls(req, ids)?;
        controls.insert("modality_count".into(), json!(frames.len()));
        controls.extend(
            call(
                &self.control,
                json!({"request":compiled,"modalities":kinds}),
            )?
            .as_object()
            .unwrap()
            .clone(),
        );
        frames.push(controls);
        Ok(frames)
    }
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        [&self.compiler,&self.policy,&self.gen,&self.cond,&self.cot,&self.joint,&self.control]
            .into_iter().fold(omni_flow_control::extensions::ExecutionContract::NATIVE,
                |contract,transform|contract.union(transform.execution_contract()))
    }
    fn prepare<'a>(
        &'a self,
        fields: Map<String, Value>,
        context: &'a RequestContext,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Map<String, Value>>> + Send + 'a>>
    {
        Box::pin(async move {
            let req = request::object(fields)?;
            request::reject_tools(&req)?;
            let mut dimensions = vec![];
            for source in sources(req.get("messages").unwrap()) {
                let size = media::image_size(
                    uri(&source)
                        .ok_or_else(|| invalid("image URI must be a string"))?
                        .into(),
                    self.reader.as_ref(),
                    context,
                )
                .await?;
                dimensions.push((source, json!(size)));
            }
            Ok(json!({"request":req,"dimensions":dimensions})
                .as_object()
                .unwrap()
                .clone())
        })
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let dimensions =
            serde_json::from_value(fields.get("dimensions").cloned().unwrap_or(json!([])))
                .map_err(|_| invalid("invalid prepared dimensions"))?;
        self.compile_request(
            fields
                .get("request")
                .cloned()
                .ok_or_else(|| invalid("native request IO preparation required"))?,
            dimensions,
        )
    }
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register_with_context(
        "hunyuan.parse_request",
        Arc::new(|assets, context| {
            let resolve =
                |name: &str, config: Value| -> omni_flow_control::Result<Arc<dyn Transform>> {
                    match omni_flow_control::extensions::linked_registry().resolve(name, config)? {
                        Implementation::Transform(t) => {
                            t.execution_contract().require_native_framework("Entry request sub-transform",false)
                                .map_err(omni_flow_control::Error::Protocol)?;
                            Ok(t)
                        },
                        _ => Err(omni_flow_control::Error::Protocol(
                            "expected request transform".into(),
                        )),
                    }
                };
            let source = assets["compiler"]["tokenizer_json"]
                .as_str()
                .ok_or_else(|| {
                    omni_flow_control::Error::Protocol("missing tokenizer JSON".into())
                })?;
            let parser = Parser {
                codec: RequestCodec::new(source, None, None)
                    .map_err(omni_flow_control::Error::Protocol)?,
                compiler: resolve("hunyuan.compile_prompt", assets["compiler"].clone())?,
                policy: resolve("hunyuan.request_policy", assets["policy"].clone())?,
                gen: resolve("hunyuan.resolution", assets["gen_resolution"].clone())?,
                cond: resolve("hunyuan.resolution", assets["cond_resolution"].clone())?,
                cot: resolve("hunyuan.cot", json!({"tokenizer_json":source}))?,
                joint: resolve("hunyuan.joint_frame", json!({}))?,
                control: resolve("hunyuan.control_frame", json!({}))?,
                reader: context.forward.as_ref().map(|service|service.native_only("Entry media metadata reader",false)
                    .map(BlobReader::new).map_err(|error|omni_flow_control::Error::Protocol(error))).transpose()?,
                assets,
            };
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser),
                context,
            )
        }),
    )
}
