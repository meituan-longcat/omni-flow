//! CPU weights with explicit loading authority and immutable ready publications.
pub mod mapped;
mod types;
mod registry;
pub use types::{WeightKey, WeightSpec, Dtype, WeightLimits, LoadToken, LoadTicket, WeightStatus};
pub use registry::{WeightShare, WeightLease};
pub use registry::tensor::{TensorWeightKey,TensorWeightLease,TensorWeightStatus,TensorWeightWriter};
