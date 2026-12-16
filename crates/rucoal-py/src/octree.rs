//! Bindings of `rucoal::octree`: the `OcTree` class and `makeOctree`.
//!
//! The local box lives in the `CollisionGeometry` base, which queries read; the class
//! copies it into and out of its octree where it computes or compares it.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rucoal::octree::{OcTree, make_octree};

use crate::bv::PyAabb;
use crate::math::vec3;
use crate::shape::{PyCollisionGeometry, PyNodeType, PyObjectType};

/// Python `OcTree`.
#[pyclass(name = "OcTree", module = "rucoal", extends = PyCollisionGeometry)]
pub(crate) struct PyOcTree(pub(crate) OcTree);

impl PyOcTree {
    /// Copy of the octree with the geometry data of the `CollisionGeometry` base.
    fn snapshot(slf: &PyRef<'_, Self>) -> OcTree {
        let mut tree = slf.0.clone();
        tree.base = slf.as_super().0;
        tree
    }

    pub(crate) fn init(tree: OcTree) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyCollisionGeometry(tree.base)).add_subclass(Self(tree))
    }
}

#[pymethods]
impl PyOcTree {
    #[new]
    fn new(resolution: f64) -> PyClassInitializer<Self> {
        Self::init(OcTree::new(resolution))
    }

    /// Copy sharing the occupancy tree.
    #[pyo3(name = "clone")]
    fn py_clone<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        Bound::new(slf.py(), Self::init(Self::snapshot(&slf.borrow())))
    }

    #[pyo3(name = "getTreeDepth")]
    fn get_tree_depth(&self) -> u32 {
        self.0.tree_depth()
    }

    fn size(&self) -> usize {
        self.0.size()
    }

    #[pyo3(name = "getResolution")]
    fn get_resolution(&self) -> f64 {
        self.0.resolution()
    }

    #[pyo3(name = "getOccupancyThres")]
    fn get_occupancy_thres(&self) -> f64 {
        self.0.occupancy_thres()
    }

    #[pyo3(name = "getFreeThres")]
    fn get_free_thres(&self) -> f64 {
        self.0.free_thres()
    }

    #[pyo3(name = "getDefaultOccupancy")]
    fn get_default_occupancy(&self) -> f64 {
        self.0.default_occupancy()
    }

    #[pyo3(name = "setCellDefaultOccupancy")]
    fn set_cell_default_occupancy(&mut self, d: f64) {
        self.0.set_cell_default_occupancy(d);
    }

    #[pyo3(name = "setOccupancyThres")]
    fn set_occupancy_thres(&mut self, d: f64) {
        self.0.set_occupancy_thres(d);
    }

    #[pyo3(name = "setFreeThres")]
    fn set_free_thres(&mut self, d: f64) {
        self.0.set_free_thres(d);
    }

    #[pyo3(name = "getRootBV")]
    fn get_root_bv(&self) -> PyAabb {
        PyAabb(self.0.root_bv())
    }

    /// `[x, y, z, size, occupancy, threshold]` of each occupied leaf.
    #[pyo3(name = "toBoxes")]
    fn to_boxes(&self) -> Vec<[f64; 6]> {
        self.0.to_boxes()
    }

    /// Centres of the occupied leaves as native-endian doubles, 24 bytes per leaf.
    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.to_bytes())
    }

    #[pyo3(name = "getNodeType")]
    fn get_node_type(&self) -> PyNodeType {
        self.0.node_type().into()
    }

    #[pyo3(name = "getObjectType")]
    fn get_object_type(&self) -> PyObjectType {
        self.0.object_type().into()
    }

    /// Sets the local box of the `CollisionGeometry` base from the leaf centres.
    #[pyo3(name = "computeLocalAABB")]
    fn compute_local_aabb(mut slf: PyRefMut<'_, Self>) {
        slf.0.compute_local_aabb();
        let computed = slf.0.base;
        let mut base = slf.into_super();
        base.0.aabb_local = computed.aabb_local;
        base.0.aabb_center = computed.aabb_center;
        base.0.aabb_radius = computed.aabb_radius;
    }

    /// Zero: an octree has no volume of its own.
    #[pyo3(name = "computeVolume")]
    fn compute_volume(_slf: PyRef<'_, Self>) -> f64 {
        0.0
    }

    /// The origin.
    #[pyo3(name = "computeCOM")]
    fn compute_com(_slf: PyRef<'_, Self>) -> [f64; 3] {
        [0.0; 3]
    }

    /// Undefined: all NaN.
    #[pyo3(name = "computeMomentofInertia")]
    fn compute_moment_of_inertia(_slf: PyRef<'_, Self>) -> [[f64; 3]; 3] {
        [[f64::NAN; 3]; 3]
    }

    /// Undefined: all NaN.
    #[pyo3(name = "computeMomentofInertiaRelatedToCOM")]
    fn compute_moment_of_inertia_related_to_com(_slf: PyRef<'_, Self>) -> [[f64; 3]; 3] {
        [[f64::NAN; 3]; 3]
    }

    /// Same geometry data, the same tree or equal occupied boxes, and equal thresholds.
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|o| {
            let (a, b) = (Self::snapshot(&slf.borrow()), Self::snapshot(&o.borrow()));
            a.base == b.base && a == b
        })
    }
}

/// Octree with leaf size `resolution` whose leaves holding a point of `point_cloud` are
/// occupied.
#[pyfunction]
#[pyo3(name = "makeOctree")]
fn py_make_octree(
    py: Python<'_>,
    point_cloud: Vec<[f64; 3]>,
    resolution: f64,
) -> PyResult<Py<PyOcTree>> {
    let points: Vec<_> = point_cloud.into_iter().map(vec3).collect();
    Py::new(py, PyOcTree::init(make_octree(&points, resolution)))
}

/// Adds the octree class and functions to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOcTree>()?;
    m.add_function(wrap_pyfunction!(py_make_octree, m)?)
}
