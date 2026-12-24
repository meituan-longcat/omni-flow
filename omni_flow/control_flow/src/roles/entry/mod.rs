//! Entry protocol compatibility exports share one owner in Compute Flow.
//! Re-export the modules themselves so existing roles::http_* paths remain valid.
pub use omni_flow_compute_entry::{chunked_reload, detokenize, tool_output, chat_request, http_audio, http_graph, http_request, http_transcription, openai};
