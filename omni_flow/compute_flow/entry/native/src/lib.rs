//! Compute Flow Entry business policies, independent of transport and graph ownership.
pub mod playback;
pub mod pcm;
pub mod http_audio;
pub mod http_graph;
pub mod http_request;
pub mod chunked_reload;
pub mod chat_request;
pub mod openai;
pub mod detokenize;
pub mod tool_output;
pub mod http_transcription;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("protocol invariant: {0}")]
    Protocol(String),
    #[error("runtime invariant: {0}")]
    Runtime(String),
}
pub type Result<T> = std::result::Result<T, Error>;

pub mod tokenizer;
pub mod fast_bpe;
mod template_json;
mod decode;
pub mod text_request;

pub mod result_formatter;

pub mod tts_request;

pub fn cache_identity_json(value:&serde_json::Value)->String {template_json::cache_json(value)}

pub mod terminal_fields;

pub mod http_media;
pub mod media_layout;

pub mod conversation;

pub fn affinity_identity_json(value:&serde_json::Value)->String {template_json::affinity_json(value)}

/// Python-compatible UTF-8 JSON used by text-template protocol adapters.
pub fn request_identity_json(value:&serde_json::Value)->String {template_json::request_json(value)}

pub fn sorted_identity_json(value:&serde_json::Value)->String {template_json::sorted_json(value)}

pub fn prompt_json(value:&serde_json::Value)->String {template_json::prompt_json(value)}

pub mod vad;

pub mod video;

#[cfg(feature = "python")]
pub mod python;
