//! Versioned commands for the existing generation preparation/control owner.
//! Only bytes cross a native service ABI; IDs address that exact exported
//! owner and never constitute an MM capability or an independent resource map.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const PROTOCOL: &str = "omni.compute.generation.v1";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub rid: String,
    pub group: Option<(String, String)>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    // A struct variant makes serde enforce unknown-field rejection. A unit
    // variant silently accepts extra fields even with deny_unknown_fields.
    Describe {},
    Admit {
        identity: Identity,
        metadata: Map<String, Value>,
    },
    Ready {
        id: u64,
    },
    Terminal {
        id: u64,
        cancelled: bool,
    },
    /// Sent by the original TP/transport owner after its actual terminal
    /// agreement. Receiving a Ready or Terminal frame alone never sends this.
    Retire {
        id: u64,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub protocol: String,
    pub body: Command,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    Invalid,
    Exhausted,
    Capacity,
    RemoteBusy,
    DeviceCapacity,
    Busy,
    Stale,
    NotFound,
    MissingReplica,
    Stopping,
    Cancelled,
    Transfer,
    OperationFailed,
    Quarantined,
    Metadata,
    Io,
    Protocol,
}

/// Lossless classification/grouping of native errors. Diagnostic messages do
/// not prove physical completion. Python exceptions are not a wire variant.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "error", rename_all = "snake_case", deny_unknown_fields)]
pub enum Failure {
    Native {
        kind: ErrorKind,
        message: String,
    },
    Group {
        context: String,
        failures: Vec<Failure>,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "response", rename_all = "snake_case", deny_unknown_fields)]
pub enum Response {
    Capabilities {
        protocol: String,
        owned_admission: bool,
        ready_is_observation: bool,
        physical_terminal: bool,
        explicit_retirement: bool,
    },
    /// Exact ID is returned even when typed planning has already failed. A
    /// missing response after submission means Unknown, never NotAdmitted.
    Admitted {
        id: u64,
    },
    Ready {
        id: u64,
    },
    PreparationFailed {
        id: u64,
        failure: Failure,
    },
    /// Every admitted physical task has joined. Primary errors are independent
    /// request outcomes, and remain errors despite successful resource drain.
    Terminal {
        id: u64,
        primary: Vec<Failure>,
        cancelled: bool,
        publication_errors: Vec<String>,
        output_metadata: Value,
    },
    TerminalUnconfirmed {
        id: u64,
        failure: Failure,
    },
    Retired {
        id: u64,
    },
    /// A command-level rejection. Existing IDs are never physically ACKed by
    /// this response, including stale/unknown Ready or Retire calls.
    Rejected {
        failure: Failure,
    },
}

#[cfg(test)]
mod command_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn every_command_rejects_unknown_fields() {
        let bodies = [
            json!({"command":"describe"}),
            json!({"command":"admit","identity":{"rid":"r","group":null},"metadata":{}}),
            json!({"command":"ready","id":1}),
            json!({"command":"terminal","id":1,"cancelled":false}),
            json!({"command":"retire","id":1}),
        ];
        for body in bodies {
            assert!(serde_json::from_value::<Command>(body.clone()).is_ok());
            let mut unknown = body;
            unknown
                .as_object_mut()
                .unwrap()
                .insert("extra".into(), json!(1));
            assert!(serde_json::from_value::<Command>(unknown).is_err());
        }
    }

    #[test]
    fn describe_keeps_the_existing_wire_shape() {
        assert_eq!(
            serde_json::to_value(Command::Describe {}).unwrap(),
            json!({"command":"describe"})
        );
    }
}
