//! Linear algebra types and helpers.
//!
//! Port of coal `include/coal/data_types.h`, `include/coal/math/transform.h`
//! and `include/coal/internal/tools.h`.

pub mod data_types;
pub mod tools;
pub mod transform;

pub use data_types::*;
pub use transform::Transform3s;
