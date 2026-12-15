//! Bindings of rucoal's bounding volumes: `AABB` and the other bounding volumes of coal's `collision-geometries.cc`.
//! Empty until track C fills it.

use pyo3::prelude::*;

/// Adds the bounding volumes classes to the module.
#[expect(
    clippy::unnecessary_wraps,
    reason = "keeps the signature every area's register has"
)]
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
