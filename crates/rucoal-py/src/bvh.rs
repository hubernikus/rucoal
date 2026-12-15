//! Bindings of rucoal's BVH models: `BVHModel` of coal's `collision-geometries.cc`.
//! Empty until track D fills it.

use pyo3::prelude::*;

/// Adds the BVH models classes to the module.
#[expect(
    clippy::unnecessary_wraps,
    reason = "keeps the signature every area's register has"
)]
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
