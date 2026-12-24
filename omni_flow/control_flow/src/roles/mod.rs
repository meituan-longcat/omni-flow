//! Role-facing ownership, lifecycle and business-boundary contracts.
//! Explicit source paths preserve the public Rust module API.
pub mod models;

// Graph-call ownership and session serialization.
#[path = "graph_call/owner.rs"]
pub mod graph_call;
#[path = "graph_call/service.rs"]
pub mod service;
#[path = "graph_call/session_serial.rs"]
pub mod session_serial;

// Cancellation and actual business hooks.
#[path = "cancellation/coordinator.rs"]
pub mod cancel_coordinator;
#[path = "cancellation/state.rs"]
pub mod cancellation;
#[path = "cancellation/hooks.rs"]
pub mod hooks;
#[path = "cancellation/owner.rs"]
pub(crate) mod cancel_owner;
#[path = "cancellation/ordered_cache.rs"]
mod ordered_cache;

// Resource release, leases and subscriber ownership.
#[path = "resources/manager.rs"]
pub mod resources;
#[path = "resources/context_initialization.rs"]
pub(crate) mod context_initialization;
#[path = "resources/lease.rs"]
pub mod lease;
#[path = "resources/lease_boundary.rs"]
pub mod lease_boundary;
#[path = "resources/subscribers.rs"]
pub mod subscribers;

// Startup, shutdown and common configuration.
#[path = "lifecycle/config.rs"]
pub mod config;
#[path = "lifecycle/startup.rs"]
pub mod startup;
#[path = "lifecycle/shutdown.rs"]
pub mod shutdown;

// Entry protocols (Python-feature compatibility re-exports) and realtime adaptation.
#[cfg(feature = "python")]
mod entry;
#[path = "entry/realtime.rs"]
pub mod realtime;
#[path = "entry/realtime_queue.rs"]
pub mod realtime_queue;
#[cfg(feature = "python")]
pub use entry::{chunked_reload, detokenize, tool_output, chat_request, http_audio, http_graph, http_request, http_transcription, openai};

pub mod media_scopes;
