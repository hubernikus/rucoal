//! Bindings of rucoal's GJK and Minkowski difference: coal's `python/gjk.cc`.
//! Empty until track A fills it.

use pyo3::prelude::*;

/// Adds the GJK and Minkowski difference classes to the module.
#[expect(
    clippy::unnecessary_wraps,
    reason = "keeps the signature every area's register has"
)]
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
