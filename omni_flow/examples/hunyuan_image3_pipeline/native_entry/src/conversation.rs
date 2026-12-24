//! Example assistant-message schema on the shared native conversation store.
use omni_flow_compute_entry::conversation::ConversationStore;
use omni_flow_control::{extensions::Transform, Error, Result};
use serde_json::{json, Value};
#[derive(Default)]
pub struct History {
    store: ConversationStore,
}
fn invalid(message: &str) -> Error {
    Error::Protocol(message.into())
}
impl Transform for History {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> Result<Value> {
        let session = value
            .get("session_id")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("session_id must be a nonempty string"))?;
        match value.get("op").and_then(Value::as_str) {
            Some(op @ ("read" | "prepare")) => {
                let new_messages = if op == "prepare" {
                    let messages = value
                        .get("messages")
                        .and_then(Value::as_array)
                        .ok_or_else(|| invalid("messages must be an array"))?;
                    if messages.iter().any(|message| !message.is_object()) {
                        return Err(invalid("messages must be objects"));
                    }
                    messages.clone()
                } else {
                    vec![]
                };
                let mut messages = self
                    .store
                    .snapshot(session)
                    .map_err(|e| invalid(&e.to_string()))?;
                messages.extend(new_messages);
                Ok(json!({"messages":messages}))
            }
            Some("commit") => {
                let mut messages = value
                    .get("messages")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid("messages must be an array"))?
                    .clone();
                let optional_text = |key: &str| -> Result<Option<&str>> {
                    match value.get(key) {
                        None | Some(Value::Null) => Ok(None),
                        Some(value) => value
                            .as_str()
                            .map(Some)
                            .ok_or_else(|| invalid(&format!("{key} must be a string"))),
                    }
                };
                let image = optional_text("image_path")?.filter(|v| !v.is_empty());
                let text = optional_text("text")?.unwrap_or("");
                let mut content = vec![];
                if let Some(path) = image {
                    if let Some(media) = value.get("media").filter(|v| !v.is_null()) {
                        if !media.is_object()
                            || media["type"] != "image_url"
                            || !media["image_url"]["url"].is_string()
                        {
                            return Err(invalid("history media must be an image_url part"));
                        }
                        content.push(media.clone());
                    }
                    content
                        .push(json!({"type":"text","text":format!("[generated image @ {path}]")}));
                } else if !text.is_empty() {
                    content.push(json!({"type":"text","text":text}));
                }
                if !content.is_empty() {
                    messages.push(json!({"role":"assistant","content":content}));
                }
                let count = self
                    .store
                    .append_turn(session.to_owned(), messages)
                    .map_err(|e| invalid(&e.to_string()))?;
                Ok(json!({"message_count":count}))
            }
            _ => Err(invalid("history operation must be read, prepare or commit")),
        }
    }
}
