//! Shared control-plane route paths and internal wire marker keys.

pub const ROUTE_OMNI_FLOW: &str = "/_omni_flow_";
pub const ROUTE_CONTROL_FLOW_SETTLEMENT: &str = "/_control_flow_settlement_";
pub const ROUTE_CONTROL_FLOW_LEASE: &str = "/_control_flow_lease_";
pub const ROUTE_CONTROL_FLOW_WORK: &str = "/_control_flow_work_";
pub const ROUTE_GRAPH_CALL_CALLBACK: &str = "/_graph_call_callback_";
pub const ROUTE_CANCEL_GRAPH_CALL: &str = "/_cancel_graph_call_";
pub const ROUTE_STATUS: &str = "/_role_status_";
pub const ROUTE_DRAIN: &str = "/_role_drain_";
pub const ROUTE_NATIVE_SNAPSHOT: &str = "/_native_snapshot_";
pub const ROUTE_TIMELINE_CTRL: &str = "/_timeline_ctrl_";
pub const ROUTE_TIMELINE_DUMP: &str = "/_timeline_dump_";
pub const ROUTE_TIMELINE_REQUEST_TRACE: &str = "/_timeline_request_trace_";

pub const PY_OBJECT_REF_KEY: &str = "__omni_flow_python_object__";
pub const CONTROL_SCALAR_KEY: &str = "__omni_flow_control_scalar__";
pub const TIMELINE_FLOAT_KEY: &str = "__omni_flow_timeline_float__";
pub const TRANSPORT_ADAPTER_TAG: &str = omni_native_runtime::limits::TRANSPORT_ADAPTER_TAG;
