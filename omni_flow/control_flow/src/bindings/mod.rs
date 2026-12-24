//! Domain-grouped PyO3 bindings for `omni-flow-control-core`.
//!
//! Re-exports preserve existing crate-internal `crate::python_*` module names
//! and public `python_lease` / `python_lease_mailbox` modules while keeping
//! `src/lib.rs` focused on native control-flow domain boundaries.

// Core registration & adapters
pub(crate) mod python;
pub(crate) mod python_adapters;
pub(crate) mod python_extensions;
pub(crate) mod python_support;
#[path = "result_binding.rs"]
pub(crate) mod python_graph_result;

// Discovery bindings
#[path = "discovery/python_discovery.rs"]
pub(crate) mod python_discovery;
#[path = "discovery/python_sdk_discovery.rs"]
pub(crate) mod python_sdk_discovery;
#[path = "discovery/python_sdk_registry.rs"]
pub(crate) mod python_sdk_registry;
#[path = "discovery/python_verification.rs"]
pub(crate) mod python_verification;

// Execution bindings
#[path = "execution/python_execution.rs"]
pub(crate) mod python_execution;

// Graph bindings
#[path = "graph/python_compiled_views.rs"]
pub(crate) mod python_compiled_views;
#[path = "graph/python_deterministic.rs"]
pub(crate) mod python_deterministic;
#[path = "graph/python_graph_collection.rs"]
pub(crate) mod python_graph_collection;
#[path = "graph/python_graph_define.rs"]
pub(crate) mod python_graph_define;

// HTTP / Entry bindings
#[path = "http/python_entry_playback.rs"]
pub(crate) mod python_entry_playback;
#[path = "http/python_http.rs"]
pub(crate) mod python_http;
#[path = "http/python_http_graph.rs"]
pub(crate) mod python_http_graph;
#[path = "http/python_native_http_route.rs"]
pub(crate) mod python_native_http_route;
#[path = "http/python_realtime.rs"]
pub(crate) mod python_realtime;

// Observability bindings
#[path = "observability/python_observability.rs"]
pub(crate) mod python_observability;
#[path = "observability/python_timeline_sdk.rs"]
pub(crate) mod python_timeline_sdk;

// Payload bindings
#[path = "payload/python_allocation.rs"]
pub(crate) mod python_allocation;
#[path = "payload/python_payload.rs"]
pub(crate) mod python_payload;
#[path = "payload/python_record.rs"]
pub(crate) mod python_record;

// Protocol bindings
#[path = "protocol/python_protocol.rs"]
pub(crate) mod python_protocol;
#[path = "protocol/python_protocol_values.rs"]
pub(crate) mod python_protocol_values;

// Role bindings
#[path = "roles/python_admission.rs"]
pub(crate) mod python_admission;
#[path = "roles/python_batching.rs"]
pub(crate) mod python_batching;
#[path = "roles/python_cancel.rs"]
pub(crate) mod python_cancel;
#[path = "roles/python_graph_call.rs"]
pub(crate) mod python_graph_call;
#[path = "roles/python_hooks.rs"]
pub(crate) mod python_hooks;
#[path = "roles/python_lease.rs"]
pub mod python_lease;
#[path = "roles/python_lease_mailbox.rs"]
pub mod python_lease_mailbox;
#[path = "roles/python_no_resources.rs"]
pub(crate) mod python_no_resources;
#[path = "roles/python_resources.rs"]
pub(crate) mod python_resources;
#[path = "roles/python_role_config.rs"]
pub(crate) mod python_role_config;
#[path = "roles/python_role_lifecycle.rs"]
pub(crate) mod python_role_lifecycle;
#[path = "roles/python_roles.rs"]
pub(crate) mod python_roles;
#[path = "roles/python_session_lock.rs"]
pub(crate) mod python_session_lock;
#[path = "roles/python_shutdown.rs"]
pub(crate) mod python_shutdown;
#[path = "roles/python_startup.rs"]
pub(crate) mod python_startup;
#[path = "roles/python_subscribers.rs"]
pub(crate) mod python_subscribers;

// Runtime bindings
#[path = "runtime/python_runtime_activity.rs"]
pub(crate) mod python_runtime_activity;
#[path = "runtime/python_runtime_buckets.rs"]
pub(crate) mod python_runtime_buckets;
#[path = "runtime/python_runtime_codec.rs"]
pub(crate) mod python_runtime_codec;
#[path = "runtime/python_runtime_diagnostics.rs"]
pub(crate) mod python_runtime_diagnostics;
#[path = "runtime/python_runtime_forward.rs"]
pub(crate) mod python_runtime_forward;
#[path = "runtime/python_runtime_ledgers.rs"]
pub(crate) mod python_runtime_ledgers;
#[path = "runtime/python_runtime_results.rs"]
pub(crate) mod python_runtime_results;
#[path = "runtime/python_runtime_values.rs"]
pub(crate) mod python_runtime_values;

// Transport bindings
#[path = "transport/python_public_transport.rs"]
pub(crate) mod python_public_transport;
#[path = "transport/python_registered_handlers.rs"]
pub(crate) mod python_registered_handlers;
#[path = "transport/python_transport.rs"]
pub(crate) mod python_transport;
