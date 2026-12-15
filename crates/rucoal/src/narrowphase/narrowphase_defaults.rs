//! Default parameters of GJK and EPA.
//!
//! Port of coal `include/coal/narrowphase/narrowphase_defaults.h`.

/// Default maximum number of GJK iterations.
pub const GJK_DEFAULT_MAX_ITERATIONS: usize = 128;
/// Default GJK tolerance.
pub const GJK_DEFAULT_TOLERANCE: f64 = 1e-6;
/// Smallest GJK tolerance accepted.
pub const GJK_MINIMUM_TOLERANCE: f64 = 1e-6;
/// Default maximum number of EPA iterations.
pub const EPA_DEFAULT_MAX_ITERATIONS: usize = 64;
/// Default EPA tolerance.
pub const EPA_DEFAULT_TOLERANCE: f64 = 1e-6;
/// Smallest EPA tolerance accepted.
pub const EPA_MINIMUM_TOLERANCE: f64 = 1e-6;
