//! Data-only error contract shared by resource-specific planners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContractError(pub &'static str);

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for ContractError {}
