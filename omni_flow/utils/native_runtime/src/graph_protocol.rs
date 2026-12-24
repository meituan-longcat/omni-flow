//! Shared streaming wire schema for native Compute Flow providers and graph
//! consumers. Domain input/invocation types remain typed on each side; only
//! serialized bytes cross the versioned native service ABI.
use serde::{de, Deserialize, Deserializer, Serialize};

pub const PROTOCOL: &str = "omni.graph.forward.v2";
#[derive(Serialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command<I, V> {
    Describe,
    Open {
        input: I,
        invocation: V,
    },
    Next {
        operation: String,
    },
    Ack {
        operation: String,
        sequence: u64,
    },
    /// The frame was received but never passed to graph emission. This only
    /// returns the provider's output ticket, not an MM publication receipt.
    Discard {
        operation: String,
        sequence: u64,
    },
    /// An emission failed or panicked; do not infer physical completion. The
    /// provider must fail the original output wait and retain uncertain backing.
    FrameFailed {
        operation: String,
        sequence: u64,
        error: String,
    },
    Cancel {
        operation: String,
    },
    Join {
        operation: String,
    },
    /// Forget the protocol handle only after the caller received Joined. Does
    /// not release MM resources or stand in for framework temporary retirement.
    Retire {
        operation: String,
    },
}
impl<'de, I: Deserialize<'de>, V: Deserialize<'de>> Deserialize<'de> for Command<I, V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<I, V>(std::marker::PhantomData<(I, V)>);
        impl<'de, I: Deserialize<'de>, V: Deserialize<'de>> de::Visitor<'de> for Visitor<I, V> {
            type Value = Command<I, V>;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a graph command object")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut command: Option<String> = None;
                let mut input: Option<I> = None;
                let mut invocation: Option<V> = None;
                let mut operation: Option<String> = None;
                let mut sequence: Option<u64> = None;
                let mut error: Option<String> = None;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "command" => {
                            if command.is_some() { return Err(de::Error::duplicate_field("command")); }
                            command = Some(map.next_value()?);
                        }
                        "input" => {
                            if input.is_some() { return Err(de::Error::duplicate_field("input")); }
                            input = Some(map.next_value()?);
                        }
                        "invocation" => {
                            if invocation.is_some() { return Err(de::Error::duplicate_field("invocation")); }
                            invocation = Some(map.next_value()?);
                        }
                        "operation" => {
                            if operation.is_some() { return Err(de::Error::duplicate_field("operation")); }
                            operation = Some(map.next_value()?);
                        }
                        "sequence" => {
                            if sequence.is_some() { return Err(de::Error::duplicate_field("sequence")); }
                            sequence = Some(map.next_value()?);
                        }
                        "error" => {
                            if error.is_some() { return Err(de::Error::duplicate_field("error")); }
                            error = Some(map.next_value()?);
                        }
                        other => return Err(de::Error::unknown_field(other, &["command", "input", "invocation", "operation", "sequence", "error"])),
                    }
                }
                let command = command.ok_or_else(|| de::Error::missing_field("command"))?;
                match command.as_str() {
                    "describe" => {
                        if input.is_some() || invocation.is_some() || operation.is_some() || sequence.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for describe command"));
                        }
                        Ok(Command::Describe)
                    }
                    "open" => {
                        if operation.is_some() || sequence.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for open command"));
                        }
                        Ok(Command::Open {
                            input: input.ok_or_else(|| de::Error::missing_field("input"))?,
                            invocation: invocation.ok_or_else(|| de::Error::missing_field("invocation"))?,
                        })
                    }
                    "next" => {
                        if input.is_some() || invocation.is_some() || sequence.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for next command"));
                        }
                        Ok(Command::Next { operation: operation.ok_or_else(|| de::Error::missing_field("operation"))? })
                    }
                    "ack" => {
                        if input.is_some() || invocation.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for ack command"));
                        }
                        Ok(Command::Ack {
                            operation: operation.ok_or_else(|| de::Error::missing_field("operation"))?,
                            sequence: sequence.ok_or_else(|| de::Error::missing_field("sequence"))?,
                        })
                    }
                    "discard" => {
                        if input.is_some() || invocation.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for discard command"));
                        }
                        Ok(Command::Discard {
                            operation: operation.ok_or_else(|| de::Error::missing_field("operation"))?,
                            sequence: sequence.ok_or_else(|| de::Error::missing_field("sequence"))?,
                        })
                    }
                    "frame_failed" => {
                        if input.is_some() || invocation.is_some() {
                            return Err(de::Error::custom("unexpected field for frame_failed command"));
                        }
                        Ok(Command::FrameFailed {
                            operation: operation.ok_or_else(|| de::Error::missing_field("operation"))?,
                            sequence: sequence.ok_or_else(|| de::Error::missing_field("sequence"))?,
                            error: error.ok_or_else(|| de::Error::missing_field("error"))?,
                        })
                    }
                    "cancel" => {
                        if input.is_some() || invocation.is_some() || sequence.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for cancel command"));
                        }
                        Ok(Command::Cancel { operation: operation.ok_or_else(|| de::Error::missing_field("operation"))? })
                    }
                    "join" => {
                        if input.is_some() || invocation.is_some() || sequence.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for join command"));
                        }
                        Ok(Command::Join { operation: operation.ok_or_else(|| de::Error::missing_field("operation"))? })
                    }
                    "retire" => {
                        if input.is_some() || invocation.is_some() || sequence.is_some() || error.is_some() {
                            return Err(de::Error::custom("unexpected field for retire command"));
                        }
                        Ok(Command::Retire { operation: operation.ok_or_else(|| de::Error::missing_field("operation"))? })
                    }
                    other => Err(de::Error::unknown_variant(other, &["describe", "open", "next", "ack", "discard", "frame_failed", "cancel", "join", "retire"])),
                }
            }
        }
        deserializer.deserialize_map(Visitor(std::marker::PhantomData))
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope<I, V> {
    pub protocol: String,
    pub body: Command<I, V>,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "response", rename_all = "snake_case", deny_unknown_fields)]
pub enum Response<F> {
    Capabilities {
        protocol: String,
        graph_ack: bool,
        cancel_wakes_next: bool,
        physical_join: bool,
        grouped_inputs: bool,
        owned_open: bool,
        explicit_frame_retirement: bool,
    },
    Opened {
        operation: String,
    },
    Frame {
        sequence: u64,
        fields: F,
    },
    /// Rejection never asserts physical completion of an existing operation.
    Rejected {
        error: String,
    },
    End,
    Accepted,
    /// Error still means physically drained; uncertain completion MUST fail the
    /// ABI call itself and retain provider ownership, never manufacture Joined.
    Joined {
        error: Option<String>,
    },
}
