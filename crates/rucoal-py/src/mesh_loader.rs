//! Bindings of rucoal's mesh loading: `MeshLoader` and `CachedMeshLoader` of coal's `python/coal.cc`.
//! Empty until track H fills it.

use pyo3::prelude::*;

/// Adds the mesh loading classes to the module.
#[expect(
    clippy::unnecessary_wraps,
    reason = "keeps the signature every area's register has"
)]
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
