//! Transport preserves token-path/v3 negotiation, ACK and physical completion.
//! Routing does not depend on token-path contents.
pub mod models;

// Wire delivery, acknowledgement and retained ownership.
#[path = "delivery/codec.rs"]
pub mod codec;
#[path = "delivery/ack.rs"]
pub mod delivery;
#[path = "delivery/inflight.rs"]
pub mod inflight;
#[path = "delivery/pending.rs"]
pub mod pending;
#[path = "delivery/retention.rs"]
mod retention;

// Endpoint routing and registration lifetime.
#[path = "routing/endpoint_number.rs"]
mod endpoint_number;
#[path = "routing/routes.rs"]
pub mod routing;
#[path = "lifecycle/registration.rs"]
pub mod lifecycle;
#[path = "lifecycle/handlers.rs"]
pub mod registry;

// Concrete transports and their execution adapters.
#[cfg(unix)]
#[path = "backends/engine_adapter.rs"]
pub mod engine_adapter;
#[cfg(unix)]
#[path = "backends/local_attempt.rs"]
pub(crate) mod local_attempt;
#[path = "backends/memory.rs"]
pub mod memory;
#[path = "backends/memory_engine.rs"]
pub mod memory_engine;
#[cfg(unix)]
#[path = "backends/network.rs"]
pub mod network;

// Request/reply services.
#[path = "rpc/http.rs"]
pub mod http;
#[cfg(unix)]
#[path = "rpc/mod.rs"]
pub mod rpc;

pub use endpoint_number::EndpointNumber;
pub use models::*;
