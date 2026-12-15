//! Bindings of mesh loading: `MeshLoader` and `CachedMeshLoader`.
//!
//! Only the constructors: `load` returns a BVH model and `loadOctree` an octree, which the
//! bindings do not have yet.

use pyo3::prelude::*;
use rucoal::mesh_loader::{CachedMeshLoader, MeshLoader};

use crate::shape::PyNodeType;

/// Python `MeshLoader`.
#[pyclass(name = "MeshLoader", module = "rucoal", subclass)]
pub(crate) struct PyMeshLoader(
    #[expect(dead_code, reason = "read by load, which needs BVHModel")] MeshLoader,
);

#[pymethods]
impl PyMeshLoader {
    #[new]
    #[pyo3(signature = (node_type = PyNodeType::BvObbrss))]
    fn new(node_type: PyNodeType) -> Self {
        Self(MeshLoader::new(node_type.into()))
    }
}

/// Python `CachedMeshLoader`.
#[pyclass(name = "CachedMeshLoader", module = "rucoal", extends = PyMeshLoader, subclass)]
pub(crate) struct PyCachedMeshLoader(
    #[expect(dead_code, reason = "read by load, which needs BVHModel")] CachedMeshLoader,
);

#[pymethods]
impl PyCachedMeshLoader {
    #[new]
    #[pyo3(signature = (node_type = PyNodeType::BvObbrss))]
    fn new(node_type: PyNodeType) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyMeshLoader::new(node_type))
            .add_subclass(Self(CachedMeshLoader::new(node_type.into())))
    }
}

/// Adds the mesh loading classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMeshLoader>()?;
    m.add_class::<PyCachedMeshLoader>()
}
