//! Narrow phase: GJK, EPA and analytic distance between shape pairs.
//!
//! Port of coal `include/coal/narrowphase/` and `src/narrowphase/`.

pub mod distance;
pub mod gjk;
pub mod gjk_solver;
pub mod intersect;
pub mod minkowski_difference;
pub mod narrowphase_defaults;
pub mod support_functions;
