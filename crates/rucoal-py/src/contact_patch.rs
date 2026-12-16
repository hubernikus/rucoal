//! Bindings of `rucoal::collision::contact_patch`: patches, their request and result, and
//! the queries.

use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::collision::{
    CollisionGeometryRef, ComputeContactPatch, ContactPatch, ContactPatchRequest,
    ContactPatchResult, ContactPatchSolver, PatchDirection,
};
use rucoal::math::{Transform3s, Vec2s};

use crate::collision::{Geometry, PyCollisionRequest, PyCollisionResult};
use crate::math::{PyTransform3s, list3, vec3};
use crate::py_error;
use crate::shape::PyCollisionGeometry;

py_enum!(PyContactPatchDirection = PatchDirection, "ContactPatchDirection" {
    Default = "DEFAULT",
    Inverted = "INVERTED",
});

/// Sizes up to this are not probed: they fail to allocate only when the process is out of
/// memory, where the allocation aborts like every other small allocation of the library.
const PROBE_MIN_BYTES: usize = 1 << 20;

/// Raises the error a C++ container raises where a Rust one would abort: `RuntimeError`
/// for more than `isize::MAX` bytes, `MemoryError` if they cannot be allocated.
fn check_alloc(bytes: Option<usize>) -> PyResult<()> {
    match bytes.filter(|&b| isize::try_from(b).is_ok()) {
        None => Err(PyRuntimeError::new_err(
            "cannot allocate more than isize::MAX bytes",
        )),
        Some(b) if b <= PROBE_MIN_BYTES => Ok(()),
        Some(b) => Vec::<u8>::new()
            .try_reserve_exact(b)
            .map_err(|_| PyMemoryError::new_err(())),
    }
}

/// [`check_alloc`] of the most a query with `request` reserves: the patches of the result
/// and the three support sets of the solver.
fn check_request_alloc(request: &ContactPatchRequest) -> PyResult<()> {
    let n = request.num_samples_curved_shapes();
    let patches = n
        .checked_mul(size_of::<Vec2s>())
        .and_then(|b| b.checked_add(size_of::<ContactPatch>()))
        .and_then(|b| b.checked_mul(request.max_num_patch));
    let supports = n.checked_mul(6 * size_of::<Vec2s>());
    check_alloc(patches.zip(supports).and_then(|(a, b)| a.checked_add(b)))
}

/// Python `ContactPatch`.
#[pyclass(name = "ContactPatch", module = "rucoal")]
pub(crate) struct PyContactPatch {
    patch: ContactPatch,
    /// Shared with Python so that `patch.tf.setTranslation(...)` moves the patch;
    /// copied into `patch.tf` before every use.
    tf: Py<PyTransform3s>,
}

impl PyContactPatch {
    fn wrap(py: Python<'_>, patch: ContactPatch) -> PyResult<Self> {
        let tf = Py::new(py, PyTransform3s(patch.tf))?;
        Ok(Self { patch, tf })
    }

    fn synced(&mut self, py: Python<'_>) -> &mut ContactPatch {
        self.patch.tf = self.tf.borrow(py).0;
        &mut self.patch
    }

    /// Syncs both patches, which may be the same object, then compares them.
    fn compare(
        a: &Bound<'_, Self>,
        b: &Bound<'_, Self>,
        f: impl Fn(&ContactPatch, &ContactPatch) -> bool,
    ) -> bool {
        a.borrow_mut().synced(a.py());
        b.borrow_mut().synced(b.py());
        f(&a.borrow().patch, &b.borrow().patch)
    }
}

#[pymethods]
impl PyContactPatch {
    #[new]
    #[pyo3(signature = (preallocated_size = ContactPatch::DEFAULT_PREALLOCATED_SIZE))]
    fn new(py: Python<'_>, preallocated_size: usize) -> PyResult<Self> {
        check_alloc(preallocated_size.checked_mul(size_of::<Vec2s>()))?;
        Self::wrap(py, ContactPatch::new(preallocated_size))
    }

    /// The frame itself: changing it changes the patch.
    #[getter]
    fn tf(&self, py: Python<'_>) -> Py<PyTransform3s> {
        self.tf.clone_ref(py)
    }

    #[setter]
    fn set_tf(&self, tf: &Bound<'_, PyTransform3s>) {
        let value = tf.borrow().0;
        self.tf.borrow_mut(tf.py()).0 = value;
    }

    #[getter]
    fn direction(&self) -> PyContactPatchDirection {
        self.patch.direction.into()
    }

    #[setter]
    fn set_direction(&mut self, v: PyContactPatchDirection) {
        self.patch.direction = v.into();
    }

    #[getter]
    const fn penetration_depth(&self) -> f64 {
        self.patch.penetration_depth
    }

    #[setter]
    const fn set_penetration_depth(&mut self, v: f64) {
        self.patch.penetration_depth = v;
    }

    const fn size(&self) -> usize {
        self.patch.size()
    }

    #[pyo3(name = "getNormal")]
    fn get_normal(&mut self, py: Python<'_>) -> [f64; 3] {
        list3(&self.synced(py).get_normal())
    }

    #[pyo3(name = "addPoint")]
    fn add_point(&mut self, py: Python<'_>, point_3d: [f64; 3]) {
        self.synced(py).add_point(&vec3(point_3d));
    }

    #[pyo3(name = "getPoint")]
    fn get_point(&mut self, py: Python<'_>, i: usize) -> PyResult<[f64; 3]> {
        Ok(list3(&self.synced(py).get_point(i).map_err(py_error)?))
    }

    #[pyo3(name = "getPointShape1")]
    fn get_point_shape1(&mut self, py: Python<'_>, i: usize) -> PyResult<[f64; 3]> {
        Ok(list3(
            &self.synced(py).get_point_shape1(i).map_err(py_error)?,
        ))
    }

    #[pyo3(name = "getPointShape2")]
    fn get_point_shape2(&mut self, py: Python<'_>, i: usize) -> PyResult<[f64; 3]> {
        Ok(list3(
            &self.synced(py).get_point_shape2(i).map_err(py_error)?,
        ))
    }

    fn clear(&mut self, py: Python<'_>) {
        self.patch.clear();
        self.tf.borrow_mut(py).0 = self.patch.tf;
    }

    #[pyo3(name = "isSame")]
    fn is_same(slf: &Bound<'_, Self>, other: &Bound<'_, Self>, tol: f64) -> bool {
        Self::compare(slf, other, |a, b| a.is_same(b, tol))
    }

    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| Self::compare(slf, o, PartialEq::eq))
    }
}

/// Python `ContactPatchRequest`.
#[pyclass(name = "ContactPatchRequest", module = "rucoal", eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyContactPatchRequest(ContactPatchRequest);

#[pymethods]
impl PyContactPatchRequest {
    /// The first argument is `max_num_patch` or a `CollisionRequest`, whose
    /// `num_max_contacts` it takes.
    #[new]
    #[pyo3(signature = (
        max_num_patch = None,
        num_samples_curved_shapes = ContactPatch::DEFAULT_PREALLOCATED_SIZE,
        patch_tolerance = 1e-3,
    ))]
    fn new(
        max_num_patch: Option<&Bound<'_, PyAny>>,
        num_samples_curved_shapes: usize,
        patch_tolerance: f64,
    ) -> PyResult<Self> {
        let max_num_patch = match max_num_patch {
            None => 1,
            Some(arg) => match arg.cast::<PyCollisionRequest>() {
                Ok(request) => request.borrow().0.num_max_contacts,
                Err(_) => arg.extract()?,
            },
        };
        Ok(Self(ContactPatchRequest::new(
            max_num_patch,
            num_samples_curved_shapes,
            patch_tolerance,
        )))
    }

    #[getter]
    const fn max_num_patch(&self) -> usize {
        self.0.max_num_patch
    }

    #[setter]
    const fn set_max_num_patch(&mut self, v: usize) {
        self.0.max_num_patch = v;
    }

    #[pyo3(name = "getNumSamplesCurvedShapes")]
    const fn get_num_samples_curved_shapes(&self) -> usize {
        self.0.num_samples_curved_shapes()
    }

    #[pyo3(name = "setNumSamplesCurvedShapes")]
    fn set_num_samples_curved_shapes(&mut self, num_samples_curved_shapes: usize) {
        self.0
            .set_num_samples_curved_shapes(num_samples_curved_shapes);
    }

    #[pyo3(name = "getPatchTolerance")]
    const fn get_patch_tolerance(&self) -> f64 {
        self.0.patch_tolerance()
    }

    #[pyo3(name = "setPatchTolerance")]
    const fn set_patch_tolerance(&mut self, patch_tolerance: f64) {
        self.0.set_patch_tolerance(patch_tolerance);
    }
}

/// Python `ContactPatchResult`.
#[pyclass(name = "ContactPatchResult", module = "rucoal", eq)]
#[derive(PartialEq)]
pub(crate) struct PyContactPatchResult(ContactPatchResult);

#[pymethods]
impl PyContactPatchResult {
    #[new]
    #[pyo3(signature = (request = None))]
    fn new(request: Option<PyRef<'_, PyContactPatchRequest>>) -> PyResult<Self> {
        let Some(request) = request else {
            return Ok(Self(ContactPatchResult::default()));
        };
        check_request_alloc(&request.0)?;
        Ok(Self(ContactPatchResult::new(&request.0)))
    }

    #[pyo3(name = "numContactPatches")]
    const fn num_contact_patches(&self) -> usize {
        self.0.num_contact_patches()
    }

    /// Appends a cleared patch and returns a copy of it.
    #[pyo3(name = "getUnusedContactPatch")]
    fn get_unused_contact_patch(&mut self, py: Python<'_>) -> PyResult<PyContactPatch> {
        PyContactPatch::wrap(py, self.0.get_unused_contact_patch().clone())
    }

    /// A copy of patch `i`.
    #[pyo3(name = "getContactPatch")]
    fn get_contact_patch(&self, py: Python<'_>, i: usize) -> PyResult<PyContactPatch> {
        PyContactPatch::wrap(py, self.0.get_contact_patch(i).map_err(py_error)?.clone())
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    fn set(&mut self, request: &Bound<'_, PyContactPatchRequest>) -> PyResult<()> {
        check_request_alloc(&request.borrow().0)?;
        self.0.set(&request.borrow().0);
        Ok(())
    }

    fn check(&self, request: &Bound<'_, PyContactPatchRequest>) -> bool {
        self.0.check(&request.borrow().0)
    }
}

/// `computeContactPatch(o1, o2, collision_result, request, result)` on objects or
/// `computeContactPatch(o1, tf1, o2, tf2, collision_result, request, result)` on
/// geometries.
#[pyfunction]
#[pyo3(name = "computeContactPatch", signature = (*args))]
fn compute_contact_patch(args: &Bound<'_, PyTuple>) -> PyResult<()> {
    let item = |i: usize| args.get_item(i);
    let tf = |obj: Bound<'_, PyAny>| -> PyResult<Transform3s> {
        Ok(obj.cast::<PyTransform3s>()?.borrow().0)
    };
    let (g1, tf1, g2, tf2) = match args.len() {
        5 => {
            let (o1, o2) = (item(0)?, item(1)?);
            (
                o1.call_method0("collisionGeometry")?,
                tf(o1.call_method0("getTransform")?)?,
                o2.call_method0("collisionGeometry")?,
                tf(o2.call_method0("getTransform")?)?,
            )
        }
        7 => (item(0)?, tf(item(1)?)?, item(2)?, tf(item(3)?)?),
        n => {
            return Err(PyTypeError::new_err(format!(
                "no computeContactPatch overload takes {n} arguments"
            )));
        }
    };
    let n = args.len();
    let collision_result = item(n - 3)?.cast_into::<PyCollisionResult>()?;
    let request = item(n - 2)?.cast_into::<PyContactPatchRequest>()?;
    let result = item(n - 1)?.cast_into::<PyContactPatchResult>()?;
    check_request_alloc(&request.borrow().0)?;
    let (g1, g2) = (Geometry::new(&g1)?, Geometry::new(&g2)?);
    rucoal::collision::compute_contact_patch(
        CollisionGeometryRef::from(g1.geometry_ref()),
        &tf1,
        CollisionGeometryRef::from(g2.geometry_ref()),
        &tf2,
        &collision_result.borrow().0,
        &request.borrow().0,
        &mut result.borrow_mut().0,
    )
    .map_err(py_error)
}

/// Python `ComputeContactPatch`.
#[pyclass(name = "ComputeContactPatch", module = "rucoal")]
pub(crate) struct PyComputeContactPatch {
    o1: Py<PyCollisionGeometry>,
    o2: Py<PyCollisionGeometry>,
    csolver: ContactPatchSolver,
}

impl PyComputeContactPatch {
    /// Runs `f` on the query over the stored geometries, with the persistent solver.
    fn with_query<T>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut ComputeContactPatch<'_>) -> T,
    ) -> PyResult<T> {
        let g1 = Geometry::new(self.o1.bind(py).as_any())?;
        let g2 = Geometry::new(self.o2.bind(py).as_any())?;
        let mut query = ComputeContactPatch::new(
            CollisionGeometryRef::from(g1.geometry_ref()),
            CollisionGeometryRef::from(g2.geometry_ref()),
        )
        .map_err(py_error)?;
        query.csolver = std::mem::take(&mut self.csolver);
        let ret = f(&mut query);
        self.csolver = query.csolver;
        Ok(ret)
    }
}

#[pymethods]
impl PyComputeContactPatch {
    #[new]
    fn new(
        py: Python<'_>,
        o1: &Bound<'_, PyCollisionGeometry>,
        o2: &Bound<'_, PyCollisionGeometry>,
    ) -> PyResult<Self> {
        let mut query = Self {
            o1: o1.clone().unbind(),
            o2: o2.clone().unbind(),
            csolver: ContactPatchSolver::default(),
        };
        query.with_query(py, |_| ())?;
        Ok(query)
    }

    fn __call__(
        &mut self,
        py: Python<'_>,
        tf1: &Bound<'_, PyTransform3s>,
        tf2: &Bound<'_, PyTransform3s>,
        collision_result: &Bound<'_, PyCollisionResult>,
        request: &Bound<'_, PyContactPatchRequest>,
        result: &Bound<'_, PyContactPatchResult>,
    ) -> PyResult<()> {
        check_request_alloc(&request.borrow().0)?;
        self.with_query(py, |query| {
            query.try_call(
                &tf1.borrow().0,
                &tf2.borrow().0,
                &collision_result.borrow().0,
                &request.borrow().0,
                &mut result.borrow_mut().0,
            )
        })?
        .map_err(py_error)
    }
}

/// Adds the contact patch classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyContactPatchDirection>()?;
    // The enum values are also module attributes, kept for API compatibility.
    let direction = m.getattr("ContactPatchDirection")?;
    for name in ["DEFAULT", "INVERTED"] {
        m.add(name, direction.getattr(name)?)?;
    }
    m.add_class::<PyContactPatch>()?;
    m.add_class::<PyContactPatchRequest>()?;
    m.add_class::<PyContactPatchResult>()?;
    m.add_class::<PyComputeContactPatch>()?;
    m.add_function(wrap_pyfunction!(compute_contact_patch, m)?)?;
    Ok(())
}
