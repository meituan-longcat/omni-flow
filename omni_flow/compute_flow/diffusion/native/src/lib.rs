//! Native scheduling, lifecycle, program-cursor and paged-resource planners for diffusion_v2.
pub mod admission;
pub mod batch_lifecycle;
pub mod execution_state;
pub mod fairness;
pub mod identity;
pub mod lifecycle;
pub mod output_buffer;
pub mod owned_values;
pub mod paged_resources;
pub mod program_cursor;
pub mod program_traversal;
pub mod resource_ledger;
pub mod scheduler;
pub mod terminal;
