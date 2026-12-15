//! Bindings of rucoal's broad phase collision managers: coal's `python/broadphase/`.
//! Empty until track K fills it.

use pyo3::prelude::*;

/// Adds the broad phase collision managers classes to the module.
#[expect(
    clippy::unnecessary_wraps,
    reason = "keeps the signature every area's register has"
)]
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
