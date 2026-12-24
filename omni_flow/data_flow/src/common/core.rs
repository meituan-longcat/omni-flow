//! Pure Data Flow V2 contracts and planners shared by the daemon and PyO3
//! extension. This module includes publication/lifecycle reducers and
//! validated layout/Host kernels.
//! Runtime adapters must authorize publication, physical release and registered
//! device/remote I/O; passing a pure planner does not establish those rights.
#[path="contracts/mod.rs"] pub mod contract;
#[path="../lifecycle/contracts/state/mod.rs"] pub mod lifecycle;
#[path="../memory/contracts/layout/mod.rs"] pub mod layout;
#[path="../memory/contracts/mod.rs"] pub mod memory;
#[path="../lifecycle/contracts/completion/mod.rs"] pub mod completion;
