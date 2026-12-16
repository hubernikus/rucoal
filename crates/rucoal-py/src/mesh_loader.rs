//! Bindings of mesh loading: `MeshLoader` and `CachedMeshLoader`.

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rucoal::mesh_loader::{CachedMeshLoader, Error, MeshLoader};

use crate::bvh::wrap;
use crate::math::vec3;
use crate::octree::PyOcTree;
use crate::shape::PyNodeType;

/// Converts a mesh loading error into a Python `ValueError`.
#[expect(clippy::needless_pass_by_value, reason = "used as map_err(load_error)")]
fn load_error(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Python `MeshLoader`.
#[pyclass(name = "MeshLoader", module = "rucoal", subclass)]
pub(crate) struct PyMeshLoader(MeshLoader);

#[pymethods]
impl PyMeshLoader {
    #[new]
    #[pyo3(signature = (node_type = PyNodeType::BvObbrss))]
    fn new(node_type: PyNodeType) -> Self {
        Self(MeshLoader::new(node_type.into()))
    }

    /// BVH model of the STL or OBJ file at `filename`, with vertices scaled per axis.
    #[pyo3(signature = (filename, scale = [1.0; 3]))]
    fn load(&self, py: Python<'_>, filename: PathBuf, scale: [f64; 3]) -> PyResult<Py<PyAny>> {
        wrap(py, self.0.load(filename, &vec3(scale)).map_err(load_error)?)
    }

    /// Octree of the `.bt` file at `filename`.
    #[pyo3(name = "loadOctree")]
    fn load_octree(&self, py: Python<'_>, filename: PathBuf) -> PyResult<Py<PyOcTree>> {
        let tree = self.0.load_octree(filename).map_err(load_error)?;
        Py::new(py, PyOcTree::init(tree))
    }
}

/// Python `CachedMeshLoader`.
#[pyclass(name = "CachedMeshLoader", module = "rucoal", extends = PyMeshLoader, subclass)]
pub(crate) struct PyCachedMeshLoader(CachedMeshLoader);

#[pymethods]
impl PyCachedMeshLoader {
    #[new]
    #[pyo3(signature = (node_type = PyNodeType::BvObbrss))]
    fn new(node_type: PyNodeType) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyMeshLoader::new(node_type))
            .add_subclass(Self(CachedMeshLoader::new(node_type.into())))
    }

    /// The cached BVH model of `filename` while the file is unchanged, else loads it.
    ///
    /// Each call returns a new Python object; the vertex and triangle arrays are shared
    /// with the cache until either side changes them.
    #[pyo3(signature = (filename, scale = [1.0; 3]))]
    fn load(
        mut slf: PyRefMut<'_, Self>,
        filename: PathBuf,
        scale: [f64; 3],
    ) -> PyResult<Py<PyAny>> {
        let model = slf.0.load(filename, &vec3(scale)).map_err(load_error)?;
        wrap(slf.py(), (*model).clone())
    }
}

/// Adds the mesh loading classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMeshLoader>()?;
    m.add_class::<PyCachedMeshLoader>()
}
