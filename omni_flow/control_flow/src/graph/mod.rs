//! Native graph representation and field-sensitive static compiler.
//!
//! Python graph evaluation is an optional input boundary. The structured graph
//! and every semantic compilation decision below work without a Python runtime.
pub mod collection;
pub mod compiler;
pub mod model;
pub mod parser;
pub mod queries;
pub mod topology;
pub use compiler::{compile_graph, validate_static_plan, CompileError, CompiledGraph};
pub use model::{Dependency, Node, StructuredGraph};
pub use parser::{build_structured_graph, RecordedGraph};
