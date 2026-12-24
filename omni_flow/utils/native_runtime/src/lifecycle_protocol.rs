//! A Compute admission fence around the Control owner's actual Tmp release.
//! Tickets retain an original scheduling lease; they do not own MM resources.
use serde::{Deserialize,Serialize};
pub const PROTOCOL:&str="omni.compute.release.v1";
#[derive(Serialize,Deserialize)]
#[serde(tag="command",rename_all="snake_case",deny_unknown_fields)]
pub enum Command {
    Describe,
    Begin {session:String,request:String},
    Complete {ticket:u64},
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {pub protocol:String,pub body:Command}
#[derive(Serialize,Deserialize)]
#[serde(tag="response",rename_all="snake_case",deny_unknown_fields)]
pub enum Response {
    Capabilities {protocol:String},
    Ready {ticket:Option<u64>},
    Completed,
    Rejected {error:String},
}

/// Business cancellation across the same service ABI. Independent negotiation
/// keeps streaming-only providers valid and rejects unsupported idle cleanup.
pub mod cancellation {
    use serde::{Deserialize,Serialize};
    pub const PROTOCOL:&str="omni.compute.cancel.v1";
    #[derive(Serialize,Deserialize)]
    #[serde(tag="command",rename_all="snake_case",deny_unknown_fields)]
    pub enum Command { Describe, Cancel {context:serde_json::Value} }
    #[derive(Serialize,Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Envelope {pub protocol:String,pub body:Command}
    #[derive(Serialize,Deserialize)]
    #[serde(tag="response",rename_all="snake_case",deny_unknown_fields)]
    pub enum Response {
        Capabilities {protocol:String,physical_join:bool,idle_cleanup:bool},
        Completed,
        Rejected {error:String},
    }
}
