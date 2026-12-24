//! Lightweight sparse-row span primitive shared by direct-input assembly.
//! Describes logical row coverage only, never storage allocation or ownership.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceSpan {
    pub offset: usize,
    pub rows: usize,
}
