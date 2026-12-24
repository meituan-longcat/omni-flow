//! Common restore endpoints, independent of allocator, backend and model identity.
//! Run against metadata first, then again against physically acquired payloads.
use crate::types::{DataFlowError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_MEMBERS: usize = 4096;
const MAX_ENDPOINTS: usize = 65536;
fn invalid(message: &str) -> DataFlowError {
    DataFlowError::Invalid(message.into())
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentKey {
    pub field: String,
    pub rank: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestoreKind {
    Prefix,
    Checkpoint,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreMember {
    pub key: ComponentKey,
    pub kind: RestoreKind,
    /// A semantically absent field can be omitted only if declared at construction.
    /// A missing payload is never treated as semantic absence.
    #[serde(default)]
    pub optional: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RestoreCoverage {
    Prefix { end: u64 },
    Checkpoints { ends: Vec<u64> },
    Unavailable {},
    NotApplicable {},
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreEvidence {
    pub key: ComponentKey,
    pub coverage: RestoreCoverage,
}
#[derive(Clone, Debug)]
pub struct RestoreContract {
    members: BTreeMap<ComponentKey, RestoreMember>,
}
impl RestoreContract {
    pub fn new(members: Vec<RestoreMember>) -> Result<Self> {
        if members.is_empty() || members.len() > MAX_MEMBERS {
            return Err(invalid("restore member bound"));
        }
        let mut indexed = BTreeMap::new();
        for member in members {
            if member.key.field.is_empty() || member.key.field.len() > 128 {
                return Err(invalid("restore component identity"));
            }
            if indexed.insert(member.key.clone(), member).is_some() {
                return Err(invalid("duplicate restore component"));
            }
        }
        Ok(Self { members: indexed })
    }
    /// Latest endpoint all active requirements support. None means cold start.
    /// Prefix bounds include every shorter endpoint; checkpoint sets support
    /// only exact endpoints (taking their minimum would invent missing state).
    /// All evidence must describe the same content chain and accepted cursor;
    /// the publication/reader owner validates those identities, not this solver.
    pub fn select(&self, max_end: u64, evidence: &[RestoreEvidence]) -> Result<Option<u64>> {
        Ok(self.candidates(max_end, evidence)?.next())
    }

    /// Common endpoints in descending order, validated once before iteration.
    /// A metadata owner can reject a physically unavailable checkpoint and
    /// continue without reconstructing the logical restore contract. Prefix-only
    /// evidence yields its maximal bound; it does not invent checkpoint state.
    pub fn candidates<'a>(&self, max_end: u64, evidence: &'a [RestoreEvidence])
        -> Result<impl Iterator<Item = u64> + 'a>
    {
        if evidence.len() != self.members.len() {
            return Err(invalid("restore field/rank coverage"));
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut bound = max_end;
        let mut missing = false;
        let mut active = 0usize;
        let mut count = 0usize;
        let mut checkpoints = Vec::new();
        for item in evidence {
            let member = self
                .members
                .get(&item.key)
                .ok_or_else(|| invalid("unknown restore component"))?;
            if !seen.insert(&item.key) {
                return Err(invalid("duplicate restore evidence"));
            }
            match &item.coverage {
                RestoreCoverage::Prefix { end } if member.kind == RestoreKind::Prefix => {
                    bound = bound.min(*end);
                    active += 1;
                }
                RestoreCoverage::Checkpoints { ends } if member.kind == RestoreKind::Checkpoint => {
                    count = count
                        .checked_add(ends.len())
                        .filter(|n| *n <= MAX_ENDPOINTS)
                        .ok_or_else(|| invalid("restore endpoint bound"))?;
                    if ends.first() == Some(&0) || ends.windows(2).any(|p| p[0] >= p[1]) {
                        return Err(invalid(
                            "restore endpoints must be positive and strictly ordered",
                        ));
                    }
                    checkpoints.push(ends);
                    active += 1;
                }
                RestoreCoverage::Unavailable {} => {
                    missing = true;
                    active += 1;
                }
                RestoreCoverage::NotApplicable {} if member.optional => {}
                _ => {
                    return Err(invalid(
                        "restore evidence conflicts with construction contract",
                    ))
                }
            }
        }
        // Validate the complete batch before interpreting a miss. Otherwise a
        // missing early field could conceal malformed/foreign later evidence.
        let eligible = !missing && active != 0 && bound != 0;
        let smallest = checkpoints.iter().min_by_key(|ends| ends.len()).copied();
        let prefix = (eligible && smallest.is_none()).then_some(bound);
        Ok(prefix.into_iter().chain(
            smallest.into_iter().flat_map(|ends| ends.iter().rev().copied())
                .filter(move |end| eligible && *end <= bound && checkpoints.iter()
                    .all(|ends| ends.binary_search(end).is_ok())),
        ))
    }
}
