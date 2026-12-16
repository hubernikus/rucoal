//! Bindings of `rucoal::bvh`: `BVHModelBase` and the `BVHModelOBB` and `BVHModelOBBRSS`
//! classes built from Python.

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyTuple, PyType};
use rucoal::bvh::bvh_internal::{BvhError, return_code};
use rucoal::bvh::{AnyBvhModel, BvhBuildState, BvhModelType};
use rucoal::collision::NodeType;
use rucoal::math::{Triangle, Vec3s};
use rucoal::shape::geometric_shapes_utility::MassProperties;

use crate::bv::PyAabb;
use crate::math::{PyTriangle, list3, rows3, vec3};
use crate::shape::{
    PyCollisionGeometry, PyConvex, PyConvexBase, PyNodeType, PyObjectType, shape_init,
};
use crate::{Reduced, deprecated, from_state, no_overload, not_instantiable, py_error, reduce};

py_enum!(PyBvhModelType = BvhModelType, "BVHModelType" {
    Unknown = "BVH_MODEL_UNKNOWN",
    Triangles = "BVH_MODEL_TRIANGLES",
    PointCloud = "BVH_MODEL_POINTCLOUD",
});

py_enum!(PyBvhBuildState = BvhBuildState, "BVHBuildState" {
    Empty = "BVH_BUILD_STATE_EMPTY",
    Begun = "BVH_BUILD_STATE_BEGUN",
    Processed = "BVH_BUILD_STATE_PROCESSED",
    UpdateBegun = "BVH_BUILD_STATE_UPDATE_BEGUN",
    Updated = "BVH_BUILD_STATE_UPDATED",
    ReplaceBegun = "BVH_BUILD_STATE_REPLACE_BEGUN",
});

const VERTICES_DEPRECATED: &std::ffi::CStr =
    c"This class member has been marked as deprecated and will be removed in a future release.";

/// Python `BVHModelBase`, base of the BVH model classes; not constructible.
#[pyclass(name = "BVHModelBase", module = "rucoal", extends = PyCollisionGeometry, subclass)]
pub(crate) struct PyBvhModelBase(pub(crate) AnyBvhModel);

/// Python `BVHModelOBB`.
#[pyclass(name = "BVHModelOBB", module = "rucoal", extends = PyBvhModelBase)]
pub(crate) struct PyBvhModelObb;

/// Python `BVHModelOBBRSS`.
#[pyclass(name = "BVHModelOBBRSS", module = "rucoal", extends = PyBvhModelBase)]
pub(crate) struct PyBvhModelObbrss;

/// Python object of the class matching `model`'s bounding volume type; `BVHModelBase` for
/// the types without a class of their own.
pub(crate) fn wrap(py: Python<'_>, model: AnyBvhModel) -> PyResult<Py<PyAny>> {
    let node_type = model.node_type();
    let init = PyClassInitializer::from(PyCollisionGeometry::default())
        .add_subclass(PyBvhModelBase(model));
    Ok(match node_type {
        NodeType::BvObb => Bound::new(py, init.add_subclass(PyBvhModelObb))?.into_any(),
        NodeType::BvObbrss => Bound::new(py, init.add_subclass(PyBvhModelObbrss))?.into_any(),
        _ => Bound::new(py, init)?.into_any(),
    }
    .unbind())
}

/// Model of a new `BVHModelOBB` or `BVHModelOBBRSS`: `()` or a copy of `(other)`.
fn new_model(
    class: &str,
    node_type: NodeType,
    args: &Bound<'_, PyTuple>,
) -> PyResult<PyClassInitializer<PyBvhModelBase>> {
    let model = match args.len() {
        0 => AnyBvhModel::new(node_type),
        1 => args
            .get_item(0)?
            .cast::<PyBvhModelBase>()
            .ok()
            .map(|m| m.borrow().0.clone())
            .filter(|m| m.node_type() == node_type),
        _ => None,
    }
    .ok_or_else(|| no_overload(class, args))?;
    Ok(
        PyClassInitializer::from(PyCollisionGeometry::default())
            .add_subclass(PyBvhModelBase(model)),
    )
}

#[pymethods]
impl PyBvhModelObb {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        Ok(new_model("BVHModelOBB", NodeType::BvObb, args)?.add_subclass(Self))
    }
}

#[pymethods]
impl PyBvhModelObbrss {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        Ok(new_model("BVHModelOBBRSS", NodeType::BvObbrss, args)?.add_subclass(Self))
    }
}

/// Triangles from a sequence of `Triangle` objects or index triples, such as an `n x 3`
/// integer array.
fn triangles(seq: &Bound<'_, PyAny>) -> PyResult<Vec<Triangle>> {
    // Negative indices take the generic path, which raises the extraction error.
    if let Some(rows) = array_rows::<i64>(seq)
        && let Some(tris) = rows
            .iter()
            .map(|r| {
                let [a, b, c] = r.map(usize::try_from);
                Some(Triangle::new(a.ok()?, b.ok()?, c.ok()?))
            })
            .collect()
    {
        return Ok(tris);
    }
    seq.try_iter()?
        .map(|t| {
            let t = t?;
            if let Ok(t) = t.cast::<PyTriangle>() {
                return Ok(t.borrow().0);
            }
            let [a, b, c]: [usize; 3] = t.extract()?;
            Ok(Triangle::new(a, b, c))
        })
        .collect()
}

/// Rows of an `n x 3` numpy array of `T`, copied out of its buffer at once; `None` for
/// any other object, including numpy subclasses and other buffers, which iterate
/// differently.
fn array_rows<T: Element>(obj: &Bound<'_, PyAny>) -> Option<Vec<[T; 3]>> {
    static NDARRAY: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let py = obj.py();
    let ndarray = NDARRAY.import(py, "numpy", "ndarray").ok()?;
    if !obj.get_type().is(ndarray) {
        return None;
    }
    let buf = PyBuffer::<T>::get(obj).ok()?;
    // The buffer's element check takes '>' for native order on little-endian hosts, so any
    // byte-order prefix, which numpy writes only for non-native arrays, takes the generic path.
    let native = buf
        .format()
        .to_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphabetic);
    if !native || buf.shape().len() != 2 || buf.shape()[1] != 3 {
        return None;
    }
    Some(buf.to_vec(py).ok()?.as_chunks::<3>().0.to_vec())
}

/// Points from a sequence of 3-vectors or an `n x 3` array.
fn points(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec3s>> {
    let rows = match array_rows::<f64>(obj) {
        Some(rows) => rows,
        None => obj.extract::<Vec<[f64; 3]>>()?,
    };
    Ok(rows.into_iter().map(vec3).collect())
}

#[pymethods]
impl PyBvhModelBase {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        not_instantiable(py)
    }

    fn vertex(&self, index: usize) -> PyResult<[f64; 3]> {
        self.0
            .base()
            .vertices()
            .get(index)
            .map(list3)
            .ok_or_else(|| PyIndexError::new_err("index is out of range"))
    }

    /// All vertices, or with `index` the deprecated form returning that one vertex.
    #[pyo3(signature = (index = None))]
    fn vertices<'py>(&self, py: Python<'py>, index: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(i) = index {
            deprecated(py, VERTICES_DEPRECATED)?;
            return self.vertex(i)?.into_pyobject(py).map(Bound::into_any);
        }
        let all: Vec<[f64; 3]> = self.0.base().vertices().iter().map(list3).collect();
        all.into_pyobject(py)
    }

    fn tri_indices(&self, index: usize) -> PyResult<PyTriangle> {
        self.0
            .base()
            .triangles()
            .get(index)
            .map(|&t| PyTriangle(t))
            .ok_or_else(|| PyIndexError::new_err("index is out of range"))
    }

    #[getter]
    fn num_vertices(&self) -> usize {
        self.0.base().num_vertices()
    }

    #[getter]
    fn num_tris(&self) -> usize {
        self.0.base().num_tris()
    }

    #[getter]
    fn build_state(&self) -> PyBvhBuildState {
        self.0.base().build_state.into()
    }

    /// The convex representation: a `Convex` with triangles, a `ConvexBase` without, or
    /// `None` before one is built.
    #[getter]
    fn convex(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(c) = &self.0.base().convex else {
            return Ok(None);
        };
        let init = shape_init(PyConvexBase(c.clone()));
        let obj = if c.polygons.is_some() {
            Bound::new(py, init.add_subclass(PyConvex))?.into_any()
        } else {
            Bound::new(py, init)?.into_any()
        };
        Ok(Some(obj.unbind()))
    }

    #[pyo3(name = "buildConvexRepresentation")]
    fn build_convex_representation(&mut self, share_memory: bool) -> PyResult<()> {
        self.0
            .base_mut()
            .build_convex_representation(share_memory)
            .map_err(py_error)
    }

    #[pyo3(name = "buildConvexHull", signature = (keepTriangle, qhullCommand = None))]
    #[expect(non_snake_case, reason = "argument names of the Python API")]
    fn build_convex_hull(
        &mut self,
        keepTriangle: bool,
        qhullCommand: Option<&str>,
    ) -> PyResult<bool> {
        self.0
            .base_mut()
            .build_convex_hull(keepTriangle, qhullCommand)
            .map_err(py_error)
    }

    #[pyo3(name = "beginModel", signature = (num_tris = 0, num_vertices = 0))]
    fn begin_model(&mut self, num_tris: u32, num_vertices: u32) -> PyResult<i32> {
        match self.0.begin_model(num_tris as usize, num_vertices as usize) {
            Err(BvhError::ModelOutOfMemory) => Err(PyMemoryError::new_err(())),
            r => Ok(return_code(r)),
        }
    }

    #[pyo3(name = "addVertex")]
    fn add_vertex(&mut self, p: [f64; 3]) -> i32 {
        return_code(self.0.base_mut().add_vertex(&vec3(p)))
    }

    #[pyo3(name = "addVertices")]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "pyo3 hands converted arguments over by value"
    )]
    fn add_vertices(&mut self, #[pyo3(from_py_with = points)] ps: Vec<Vec3s>) -> i32 {
        return_code(self.0.base_mut().add_vertices(&ps))
    }

    #[pyo3(name = "addTriangle")]
    fn add_triangle(&mut self, p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> i32 {
        let base = self.0.base_mut();
        return_code(base.add_triangle(&vec3(p1), &vec3(p2), &vec3(p3)))
    }

    #[pyo3(name = "addTriangles")]
    fn add_triangles(&mut self, ts: &Bound<'_, PyAny>) -> PyResult<i32> {
        Ok(return_code(
            self.0.base_mut().add_triangles(&triangles(ts)?),
        ))
    }

    /// Adds `ps`, and with `ts` triangles indexing them, as one sub-model.
    #[pyo3(name = "addSubModel", signature = (ps, ts = None))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "pyo3 hands converted arguments over by value"
    )]
    fn add_sub_model(
        &mut self,
        #[pyo3(from_py_with = points)] ps: Vec<Vec3s>,
        ts: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<i32> {
        let base = self.0.base_mut();
        Ok(return_code(match ts {
            Some(ts) => base.add_sub_model(&ps, &triangles(ts)?),
            None => base.add_sub_model_points(&ps),
        }))
    }

    #[pyo3(name = "endModel")]
    fn end_model(&mut self) -> i32 {
        return_code(self.0.end_model())
    }

    #[pyo3(name = "beginReplaceModel")]
    fn begin_replace_model(&mut self) -> i32 {
        return_code(self.0.base_mut().begin_replace_model())
    }

    #[pyo3(name = "replaceVertex")]
    fn replace_vertex(&mut self, p: [f64; 3]) -> i32 {
        return_code(self.0.base_mut().replace_vertex(&vec3(p)))
    }

    #[pyo3(name = "replaceTriangle")]
    fn replace_triangle(&mut self, p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> i32 {
        let base = self.0.base_mut();
        return_code(base.replace_triangle(&vec3(p1), &vec3(p2), &vec3(p3)))
    }

    #[pyo3(name = "replaceSubModel")]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "pyo3 hands converted arguments over by value"
    )]
    fn replace_sub_model(&mut self, #[pyo3(from_py_with = points)] ps: Vec<Vec3s>) -> i32 {
        return_code(self.0.base_mut().replace_sub_model(&ps))
    }

    #[pyo3(name = "endReplaceModel", signature = (refit = true, bottomup = true))]
    fn end_replace_model(&mut self, refit: bool, bottomup: bool) -> i32 {
        return_code(self.0.end_replace_model(refit, bottomup))
    }

    #[pyo3(name = "getModelType")]
    fn get_model_type(&self) -> PyBvhModelType {
        self.0.base().model_type().into()
    }

    #[pyo3(name = "getNodeType")]
    fn get_node_type(&self) -> PyNodeType {
        self.0.node_type().into()
    }

    #[pyo3(name = "getObjectType")]
    fn get_object_type(&self) -> PyObjectType {
        self.0.base().object_type().into()
    }

    #[pyo3(name = "getNumBVs")]
    fn get_num_bvs(&self) -> usize {
        self.0.get_num_bvs()
    }

    #[pyo3(name = "makeParentRelative")]
    fn make_parent_relative(&mut self) {
        self.0.make_parent_relative();
    }

    /// Bytes used by the model; `msg`, which asks for a printed summary, is ignored.
    #[pyo3(name = "memUsage", signature = (msg = false))]
    #[expect(unused_variables, reason = "argument of the Python API")]
    fn mem_usage(&self, msg: bool) -> usize {
        self.0.mem_usage()
    }

    #[pyo3(name = "clone")]
    fn py_clone(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        wrap(py, self.0.clone())
    }

    #[pyo3(name = "computeLocalAABB")]
    fn compute_local_aabb(&mut self) {
        self.0.base_mut().compute_local_aabb();
    }

    #[getter]
    fn aabb_local(&self) -> PyAabb {
        self.0.base().aabb_local.into()
    }

    #[setter]
    fn set_aabb_local(&mut self, aabb: &Bound<'_, PyAabb>) {
        self.0.base_mut().aabb_local = aabb.get().get();
    }

    #[getter]
    fn aabb_center(&self) -> [f64; 3] {
        list3(&self.0.base().aabb_center)
    }

    #[setter]
    fn set_aabb_center(&mut self, c: [f64; 3]) {
        self.0.base_mut().aabb_center = vec3(c);
    }

    #[getter]
    fn aabb_radius(&self) -> f64 {
        self.0.base().aabb_radius
    }

    #[setter]
    fn set_aabb_radius(&mut self, r: f64) {
        self.0.base_mut().aabb_radius = r;
    }

    #[pyo3(name = "computeVolume")]
    fn compute_volume(&self) -> f64 {
        self.0.base().compute_volume()
    }

    #[pyo3(name = "computeCOM")]
    fn compute_com(&self) -> [f64; 3] {
        list3(&self.0.base().compute_com())
    }

    #[pyo3(name = "computeMomentofInertia")]
    fn compute_moment_of_inertia(&self) -> [[f64; 3]; 3] {
        rows3(&self.0.base().compute_moment_of_inertia())
    }

    #[pyo3(name = "computeMomentofInertiaRelatedToCOM")]
    fn compute_moment_of_inertia_related_to_com(&self) -> [[f64; 3]; 3] {
        rows3(&self.0.base().compute_moment_of_inertia_related_to_com())
    }

    /// Same bounding volume type, vertices, previous vertices, triangles and hierarchy.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|o| o.borrow().0 == self.0)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        match &slf.borrow().0 {
            AnyBvhModel::Obb(m) => reduce(slf.as_any(), m),
            AnyBvhModel::Obbrss(m) => reduce(slf.as_any(), m),
            _ => Err(PyValueError::new_err(
                "only BVHModelOBB and BVHModelOBBRSS can be pickled",
            )),
        }
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
        let model = match &slf.borrow().0 {
            AnyBvhModel::Obb(_) => AnyBvhModel::Obb(from_state(slf.as_any(), state)?),
            AnyBvhModel::Obbrss(_) => AnyBvhModel::Obbrss(from_state(slf.as_any(), state)?),
            _ => {
                return Err(PyValueError::new_err(
                    "only BVHModelOBB and BVHModelOBBRSS can be unpickled",
                ));
            }
        };
        slf.borrow_mut().0 = model;
        Ok(())
    }
}

/// Adds the BVH model classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::add_enum::<PyBvhModelType>(m)?;
    crate::add_enum::<PyBvhBuildState>(m)?;
    m.add_class::<PyBvhModelBase>()?;
    m.add_class::<PyBvhModelObb>()?;
    m.add_class::<PyBvhModelObbrss>()
}
