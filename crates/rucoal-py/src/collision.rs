//! Bindings of `rucoal::collision`: requests, results, contacts, objects and the queries.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::PyClass;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};
use rucoal::bv::aabb::Aabb;
use rucoal::collision::{
    AnyGeometryRef, CollisionGeometryRef, CollisionRequest, CollisionRequestFlag, CollisionResult,
    ComputeCollision, ComputeDistance, Contact, CpuTimes, DistanceRequest, DistanceResult,
    GeometryId, compute_world_aabb,
};
use rucoal::math::{
    DUMMY_PRECISION, GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkInitialGuess,
    GjkVariant, Transform3s,
};
use rucoal::narrowphase::gjk_solver::GjkSolver;
use rucoal::traversal::AnyShapeRef;

use crate::bv::PyAabb;
use crate::bvh::PyBvhModelBase;
use crate::hfield::{PyHeightFieldAabb, PyHeightFieldObbrss};
use crate::math::{PyTransform3s, list3, mat3, rows3, vec3};
use crate::octree::PyOcTree;
use crate::shape::{
    PyBox, PyCapsule, PyCollisionGeometry, PyCone, PyConvexBase, PyCylinder, PyEllipsoid,
    PyHalfspace, PyNodeType, PyObjectType, PyPlane, PySphere, PyTriangleP,
};
use crate::{IntBool, deprecated, no_overload, not_instantiable, py_error};

py_enum!(PyGjkInitialGuess = GjkInitialGuess, "GJKInitialGuess" {
    DefaultGuess = "DefaultGuess",
    CachedGuess = "CachedGuess",
    BoundingVolumeGuess = "BoundingVolumeGuess",
});

py_enum!(PyGjkVariant = GjkVariant, "GJKVariant" {
    DefaultGJK = "DefaultGJK",
    PolyakAcceleration = "PolyakAcceleration",
    NesterovAcceleration = "NesterovAcceleration",
});

py_enum!(PyGjkConvergenceCriterion = GjkConvergenceCriterion, "GJKConvergenceCriterion" {
    Default = "Default",
    DualityGap = "DualityGap",
    Hybrid = "Hybrid",
});

py_enum!(PyGjkConvergenceCriterionType = GjkConvergenceCriterionType, "GJKConvergenceCriterionType" {
    Relative = "Relative",
    Absolute = "Absolute",
});

/// Python `CollisionRequestFlag`: a bit set, so it holds any integer, named or not.
#[pyclass(
    name = "CollisionRequestFlag",
    module = "rucoal",
    frozen,
    from_py_object
)]
#[derive(Clone, Copy)]
pub(crate) struct PyCollisionRequestFlag(i32);

/// Names and values of the named `CollisionRequestFlag`s.
const REQUEST_FLAGS: [(&str, i32); 3] = [
    ("CONTACT", CollisionRequestFlag::CONTACT.0),
    (
        "DISTANCE_LOWER_BOUND",
        CollisionRequestFlag::DISTANCE_LOWER_BOUND.0,
    ),
    ("NO_REQUEST", CollisionRequestFlag::NO_REQUEST.0),
];

impl PyCollisionRequestFlag {
    const fn value(self) -> i32 {
        self.0
    }

    fn name_of(self) -> Option<&'static str> {
        REQUEST_FLAGS.iter().find(|f| f.1 == self.0).map(|f| f.0)
    }
}

int_enum_methods!(PyCollisionRequestFlag, "CollisionRequestFlag" {
    #[new]
    #[pyo3(signature = (value = 0))]
    const fn new(value: i32) -> Self {
        Self(value)
    }

    #[classattr]
    #[pyo3(name = "CONTACT")]
    const fn contact() -> Self {
        Self(REQUEST_FLAGS[0].1)
    }

    #[classattr]
    #[pyo3(name = "DISTANCE_LOWER_BOUND")]
    const fn distance_lower_bound() -> Self {
        Self(REQUEST_FLAGS[1].1)
    }

    #[classattr]
    #[pyo3(name = "NO_REQUEST")]
    const fn no_request() -> Self {
        Self(REQUEST_FLAGS[2].1)
    }
});

/// Python `CPUTimes`; read-only except for `clear`.
#[pyclass(name = "CPUTimes", module = "rucoal")]
pub(crate) struct PyCpuTimes(CpuTimes);

#[pymethods]
impl PyCpuTimes {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        not_instantiable(py)
    }

    #[getter]
    const fn wall(&self) -> f64 {
        self.0.wall
    }

    #[getter]
    const fn user(&self) -> f64 {
        self.0.user
    }

    #[getter]
    const fn system(&self) -> f64 {
        self.0.system
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

/// Python `Contact`, with the Python geometries of `o1` and `o2`.
#[pyclass(name = "Contact", module = "rucoal", eq)]
pub(crate) struct PyContact(Contact, [Option<Py<PyAny>>; 2]);

impl PartialEq for PyContact {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

#[pymethods]
impl PyContact {
    /// `Contact()`, `Contact(o1, o2, b1, b2)` or `Contact(o1, o2, b1, b2, pos, normal, depth)`;
    /// `o1` and `o2` are geometries or `None`.
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let item = |i: usize| args.get_item(i);
        let mut contact = match args.len() {
            0 => return Ok(Self(Contact::default(), [None, None])),
            4 => Contact::with_indices(item(2)?.extract()?, item(3)?.extract()?),
            7 => Contact::new(
                item(2)?.extract()?,
                item(3)?.extract()?,
                vec3(item(4)?.extract()?),
                vec3(item(5)?.extract()?),
                item(6)?.extract()?,
            ),
            _ => return Err(no_overload("Contact", args)),
        };
        let mut objects = [None, None];
        for (i, (id, obj)) in [&mut contact.o1, &mut contact.o2]
            .into_iter()
            .zip(&mut objects)
            .enumerate()
        {
            let geometry = item(i)?;
            if !geometry.is_none() {
                *id = Some(Geometry::new(&geometry)?.geometry_ref().id());
                *obj = Some(geometry.unbind());
            }
        }
        Ok(Self(contact, objects))
    }

    #[getter]
    fn o1(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.1[0].as_ref().map(|o| o.clone_ref(py))
    }

    #[getter]
    fn o2(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.1[1].as_ref().map(|o| o.clone_ref(py))
    }

    #[getter]
    const fn b1(&self) -> i32 {
        self.0.b1
    }

    #[setter]
    const fn set_b1(&mut self, v: i32) {
        self.0.b1 = v;
    }

    #[getter]
    const fn b2(&self) -> i32 {
        self.0.b2
    }

    #[setter]
    const fn set_b2(&mut self, v: i32) {
        self.0.b2 = v;
    }

    #[getter]
    fn normal(&self) -> [f64; 3] {
        list3(&self.0.normal)
    }

    #[setter]
    fn set_normal(&mut self, v: [f64; 3]) {
        self.0.normal = vec3(v);
    }

    #[getter]
    fn nearest_points(&self) -> [[f64; 3]; 2] {
        self.0.nearest_points.each_ref().map(list3)
    }

    #[setter]
    fn set_nearest_points(&mut self, v: [[f64; 3]; 2]) {
        self.0.nearest_points = v.map(vec3);
    }

    #[getter]
    fn pos(&self) -> [f64; 3] {
        list3(&self.0.pos)
    }

    #[setter]
    fn set_pos(&mut self, v: [f64; 3]) {
        self.0.pos = vec3(v);
    }

    #[getter]
    const fn penetration_depth(&self) -> f64 {
        self.0.penetration_depth
    }

    #[setter]
    const fn set_penetration_depth(&mut self, v: f64) {
        self.0.penetration_depth = v;
    }

    #[pyo3(name = "getNearestPoint1")]
    fn get_nearest_point1(&self) -> [f64; 3] {
        list3(&self.0.nearest_points[0])
    }

    #[pyo3(name = "getNearestPoint2")]
    fn get_nearest_point2(&self) -> [f64; 3] {
        list3(&self.0.nearest_points[1])
    }
}

/// Defines a request class with the `QueryRequest` attributes plus `methods`.
macro_rules! query_request_class {
    ($py:ident = $rust:ident, $name:literal, { $($methods:tt)* }) => {
        #[pyclass(name = $name, module = "rucoal")]
        pub(crate) struct $py(pub(crate) $rust);

        #[pymethods]
        impl $py {
            #[getter]
            const fn gjk_tolerance(&self) -> f64 {
                self.0.query.gjk_tolerance
            }

            #[setter]
            const fn set_gjk_tolerance(&mut self, v: f64) {
                self.0.query.gjk_tolerance = v;
            }

            #[getter]
            const fn gjk_max_iterations(&self) -> usize {
                self.0.query.gjk_max_iterations
            }

            #[setter]
            const fn set_gjk_max_iterations(&mut self, v: usize) {
                self.0.query.gjk_max_iterations = v;
            }

            #[getter]
            fn gjk_variant(&self) -> PyGjkVariant {
                self.0.query.gjk_variant.into()
            }

            #[setter]
            fn set_gjk_variant(&mut self, v: PyGjkVariant) {
                self.0.query.gjk_variant = v.into();
            }

            #[getter]
            fn gjk_convergence_criterion(&self) -> PyGjkConvergenceCriterion {
                self.0.query.gjk_convergence_criterion.into()
            }

            #[setter]
            fn set_gjk_convergence_criterion(&mut self, v: PyGjkConvergenceCriterion) {
                self.0.query.gjk_convergence_criterion = v.into();
            }

            #[getter]
            fn gjk_convergence_criterion_type(&self) -> PyGjkConvergenceCriterionType {
                self.0.query.gjk_convergence_criterion_type.into()
            }

            #[setter]
            fn set_gjk_convergence_criterion_type(&mut self, v: PyGjkConvergenceCriterionType) {
                self.0.query.gjk_convergence_criterion_type = v.into();
            }

            #[getter]
            fn gjk_initial_guess(&self) -> PyGjkInitialGuess {
                self.0.query.gjk_initial_guess.into()
            }

            #[setter]
            fn set_gjk_initial_guess(&mut self, v: PyGjkInitialGuess) {
                self.0.query.gjk_initial_guess = v.into();
            }

            #[getter]
            fn enable_cached_gjk_guess(&self, py: Python<'_>) -> PyResult<bool> {
                deprecated(py, ENABLE_CACHED_GJK_GUESS_DEPRECATED)?;
                Ok(self.0.query.enable_cached_gjk_guess)
            }

            #[setter]
            fn set_enable_cached_gjk_guess(&mut self, py: Python<'_>, v: IntBool) -> PyResult<()> {
                deprecated(py, ENABLE_CACHED_GJK_GUESS_DEPRECATED)?;
                self.0.query.enable_cached_gjk_guess = v.0;
                Ok(())
            }

            #[getter]
            fn cached_gjk_guess(&self) -> [f64; 3] {
                list3(&self.0.query.cached_gjk_guess)
            }

            #[setter]
            fn set_cached_gjk_guess(&mut self, v: [f64; 3]) {
                self.0.query.cached_gjk_guess = vec3(v);
            }

            #[getter]
            fn cached_support_func_guess(&self) -> [i32; 2] {
                self.0.query.cached_support_func_guess.into()
            }

            #[setter]
            fn set_cached_support_func_guess(&mut self, v: [i32; 2]) {
                self.0.query.cached_support_func_guess = v.into();
            }

            #[getter]
            const fn epa_max_iterations(&self) -> usize {
                self.0.query.epa_max_iterations
            }

            #[setter]
            const fn set_epa_max_iterations(&mut self, v: usize) {
                self.0.query.epa_max_iterations = v;
            }

            #[getter]
            const fn epa_tolerance(&self) -> f64 {
                self.0.query.epa_tolerance
            }

            #[setter]
            const fn set_epa_tolerance(&mut self, v: f64) {
                self.0.query.epa_tolerance = v;
            }

            #[getter]
            const fn enable_timings(&self) -> bool {
                self.0.query.enable_timings
            }

            #[setter]
            const fn set_enable_timings(&mut self, v: IntBool) {
                self.0.query.enable_timings = v.0;
            }

            /// Takes the cached guesses of a `CollisionResult` or `DistanceResult`.
            #[pyo3(name = "updateGuess")]
            fn update_guess(&mut self, result: &Bound<'_, PyAny>) -> PyResult<()> {
                let query = match result.cast::<PyCollisionResult>() {
                    Ok(r) => r.borrow().0.query,
                    Err(_) => result.cast::<PyDistanceResult>()?.borrow().0.query,
                };
                self.0.query.update_guess(&query);
                Ok(())
            }

            $($methods)*
        }
    };
}

const ENABLE_CACHED_GJK_GUESS_DEPRECATED: &std::ffi::CStr = c"enable_cached_gjk_guess has been marked as deprecated and will be removed in a future release.\nPlease use gjk_initial_guess instead.";
const ENABLE_DISTANCE_LOWER_BOUND_DEPRECATED: &std::ffi::CStr = c"enable_distance_lower_bound has been marked as deprecated. A lower bound on distance is always computed.\n";
const ENABLE_NEAREST_POINTS_DEPRECATED: &std::ffi::CStr = c"enable_nearest_points has been marked as deprecated. Nearest points are always computed when computing distance. They are the points of the shapes that achieve a distance of DistanceResult::min_distance.\nUse `enable_signed_distance` if you want to compute a signed minimum distance (and thus its corresponding nearest points).";

/// Defines a result class with the `QueryResult` attributes plus `methods`.
macro_rules! query_result_class {
    ($py:ident = $rust:ident $(+ $extra:ty)?, $name:literal, { $($methods:tt)* }) => {
        #[pyclass(name = $name, module = "rucoal")]
        #[derive(Default)]
        pub(crate) struct $py(pub(crate) $rust $(, $extra)?);

        #[pymethods]
        impl $py {
            #[new]
            fn new() -> Self {
                Self::default()
            }

            #[getter]
            fn cached_gjk_guess(&self) -> [f64; 3] {
                list3(&self.0.query.cached_gjk_guess)
            }

            #[setter]
            fn set_cached_gjk_guess(&mut self, v: [f64; 3]) {
                self.0.query.cached_gjk_guess = vec3(v);
            }

            #[getter]
            fn cached_support_func_guess(&self) -> [i32; 2] {
                self.0.query.cached_support_func_guess.into()
            }

            #[setter]
            fn set_cached_support_func_guess(&mut self, v: [i32; 2]) {
                self.0.query.cached_support_func_guess = v.into();
            }

            #[getter]
            const fn timings(&self) -> PyCpuTimes {
                PyCpuTimes(self.0.query.timings)
            }

            $($methods)*
        }
    };
}

query_request_class!(PyCollisionRequest = CollisionRequest, "CollisionRequest", {
    /// `()` or `(flag, num_max_contacts)`.
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(Self(match args.len() {
            0 => CollisionRequest::default(),
            2 => {
                let flag: PyCollisionRequestFlag = args.get_item(0)?.extract()?;
                CollisionRequest::with_flag(
                    CollisionRequestFlag(flag.0),
                    args.get_item(1)?.extract()?,
                )
            }
            _ => return Err(no_overload("CollisionRequest", args)),
        }))
    }

    #[getter]
    const fn num_max_contacts(&self) -> usize {
        self.0.num_max_contacts
    }

    #[setter]
    const fn set_num_max_contacts(&mut self, v: usize) {
        self.0.num_max_contacts = v;
    }

    #[getter]
    const fn enable_contact(&self) -> bool {
        self.0.enable_contact
    }

    #[setter]
    const fn set_enable_contact(&mut self, v: IntBool) {
        self.0.enable_contact = v.0;
    }

    #[getter]
    fn enable_distance_lower_bound(&self, py: Python<'_>) -> PyResult<bool> {
        deprecated(py, ENABLE_DISTANCE_LOWER_BOUND_DEPRECATED)?;
        Ok(self.0.enable_distance_lower_bound)
    }

    #[setter]
    fn set_enable_distance_lower_bound(&mut self, py: Python<'_>, v: IntBool) -> PyResult<()> {
        deprecated(py, ENABLE_DISTANCE_LOWER_BOUND_DEPRECATED)?;
        self.0.enable_distance_lower_bound = v.0;
        Ok(())
    }

    #[getter]
    const fn security_margin(&self) -> f64 {
        self.0.security_margin
    }

    #[setter]
    const fn set_security_margin(&mut self, v: f64) {
        self.0.security_margin = v;
    }

    #[getter]
    const fn break_distance(&self) -> f64 {
        self.0.break_distance
    }

    #[setter]
    const fn set_break_distance(&mut self, v: f64) {
        self.0.break_distance = v;
    }

    #[getter]
    const fn distance_upper_bound(&self) -> f64 {
        self.0.distance_upper_bound
    }

    #[setter]
    const fn set_distance_upper_bound(&mut self, v: f64) {
        self.0.distance_upper_bound = v;
    }
});

query_request_class!(PyDistanceRequest = DistanceRequest, "DistanceRequest", {
    /// `(enable_nearest_points, rel_err, abs_err)` fill the fields
    /// `(enable_nearest_points, enable_signed_distance, rel_err)`,
    /// so `rel_err` sets `enable_signed_distance` and `abs_err` sets `rel_err`.
    /// Kept for API compatibility.
    #[new]
    #[pyo3(signature = (enable_nearest_points = IntBool(true), rel_err = None, abs_err = None))]
    fn new(enable_nearest_points: IntBool, rel_err: Option<f64>, abs_err: Option<f64>) -> Self {
        Self(DistanceRequest::new(
            enable_nearest_points.0,
            rel_err.is_none_or(|x| x != 0.0),
            abs_err.unwrap_or(0.0),
            0.0,
        ))
    }

    #[getter]
    fn enable_nearest_points(&self, py: Python<'_>) -> PyResult<bool> {
        deprecated(py, ENABLE_NEAREST_POINTS_DEPRECATED)?;
        Ok(self.0.enable_nearest_points)
    }

    #[setter]
    fn set_enable_nearest_points(&mut self, py: Python<'_>, v: IntBool) -> PyResult<()> {
        deprecated(py, ENABLE_NEAREST_POINTS_DEPRECATED)?;
        self.0.enable_nearest_points = v.0;
        Ok(())
    }

    #[getter]
    const fn enable_signed_distance(&self) -> bool {
        self.0.enable_signed_distance
    }

    #[setter]
    const fn set_enable_signed_distance(&mut self, v: IntBool) {
        self.0.enable_signed_distance = v.0;
    }

    #[getter]
    const fn rel_err(&self) -> f64 {
        self.0.rel_err
    }

    #[setter]
    const fn set_rel_err(&mut self, v: f64) {
        self.0.rel_err = v;
    }

    #[getter]
    const fn abs_err(&self) -> f64 {
        self.0.abs_err
    }

    #[setter]
    const fn set_abs_err(&mut self, v: f64) {
        self.0.abs_err = v;
    }
});

/// The Python geometries the contacts of a result refer to; holding them keeps the ids
/// from being reused by other geometries.
///
/// Most results refer to the two geometries of one query, so the first two are held
/// inline: a heap vector would cost an allocation for every result of a query.
#[derive(Default)]
pub(crate) struct ContactObjects {
    inline: [Option<(GeometryId, Py<PyAny>)>; 2],
    /// The others, sorted by id.
    more: Vec<(GeometryId, Py<PyAny>)>,
}

impl ContactObjects {
    fn get(&self, id: GeometryId) -> Option<&Py<PyAny>> {
        if let Some((_, obj)) = self.inline.iter().flatten().find(|(i, _)| *i == id) {
            return Some(obj);
        }
        let i = self.more.binary_search_by_key(&id, |(i, _)| *i).ok()?;
        Some(&self.more[i].1)
    }

    /// Adds `obj()` under `id` unless it holds `id` already.
    fn keep(&mut self, id: GeometryId, obj: impl FnOnce() -> Py<PyAny>) {
        if self.get(id).is_some() {
            return;
        }
        if let Some(slot) = self.inline.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((id, obj()));
        } else if let Err(i) = self.more.binary_search_by_key(&id, |(i, _)| *i) {
            self.more.insert(i, (id, obj()));
        }
    }

    fn retain(&mut self, f: impl Fn(GeometryId) -> bool) {
        for slot in &mut self.inline {
            if slot.as_ref().is_some_and(|(id, _)| !f(*id)) {
                *slot = None;
            }
        }
        self.more.retain(|(id, _)| f(*id));
    }

    fn clear(&mut self) {
        self.inline = [None, None];
        self.more.clear();
    }

    fn clone_ref(&self, py: Python<'_>) -> Self {
        let entry = |(id, obj): &(GeometryId, Py<PyAny>)| (*id, obj.clone_ref(py));
        Self {
            inline: [0, 1].map(|i| self.inline[i].as_ref().map(entry)),
            more: self.more.iter().map(entry).collect(),
        }
    }
}

/// Whether a contact of `contacts` refers to geometry `id`.
fn refers(contacts: &[Contact], id: GeometryId) -> bool {
    contacts
        .iter()
        .any(|c| c.o1 == Some(id) || c.o2 == Some(id))
}

/// Results whose contacts give back the Python geometries of the query.
pub(crate) trait KeepObjects {
    /// The number of contacts, to pass to [`KeepObjects::keep_objects`] after a query.
    fn num_contacts_before(&self) -> usize {
        0
    }

    /// Keeps `objects`, the geometries of a query just run, by id, if the contacts added
    /// after the first `before` refer to them; drops those no contact refers to if the
    /// query cleared the result.
    fn keep_objects(&mut self, _before: usize, _objects: [(GeometryId, &Bound<'_, PyAny>); 2]) {}

    fn copy_objects(&mut self, _py: Python<'_>, _other: &Self) {}

    fn clear_objects(&mut self) {}
}

impl KeepObjects for PyDistanceResult {}

impl KeepObjects for PyCollisionResult {
    fn num_contacts_before(&self) -> usize {
        self.0.num_contacts()
    }

    fn keep_objects(&mut self, before: usize, objects: [(GeometryId, &Bound<'_, PyAny>); 2]) {
        let contacts = self.0.contacts();
        let added = contacts.get(before..).unwrap_or_else(|| {
            self.1.retain(|id| refers(contacts, id));
            contacts
        });
        for (id, obj) in objects {
            if refers(added, id) {
                self.1.keep(id, || obj.clone().unbind());
            }
        }
    }

    fn copy_objects(&mut self, py: Python<'_>, other: &Self) {
        self.1 = other.1.clone_ref(py);
    }

    fn clear_objects(&mut self) {
        self.1.clear();
    }
}

impl PyCollisionResult {
    fn object(&self, py: Python<'_>, id: Option<GeometryId>) -> Option<Py<PyAny>> {
        self.1.get(id?).map(|o| o.clone_ref(py))
    }

    fn contact(&self, py: Python<'_>, c: &Contact) -> PyContact {
        PyContact(*c, [self.object(py, c.o1), self.object(py, c.o2)])
    }
}

query_result_class!(
    PyCollisionResult = CollisionResult + ContactObjects,
    "CollisionResult",
    {
        #[pyo3(name = "isCollision")]
        const fn is_collision(&self) -> bool {
            self.0.is_collision()
        }

        #[pyo3(name = "numContacts")]
        const fn num_contacts(&self) -> usize {
            self.0.num_contacts()
        }

        #[pyo3(name = "addContact")]
        fn add_contact(&mut self, py: Python<'_>, c: &PyContact) {
            self.0.add_contact(c.0);
            for (id, obj) in [c.0.o1, c.0.o2].into_iter().zip(&c.1) {
                if let (Some(id), Some(obj)) = (id, obj) {
                    self.1.keep(id, || obj.clone_ref(py));
                }
            }
        }

        #[pyo3(name = "getContact")]
        fn get_contact(&self, py: Python<'_>, i: usize) -> PyResult<PyContact> {
            let c = self.0.contact(i).map_err(py_error)?;
            Ok(self.contact(py, c))
        }

        #[pyo3(name = "getContacts")]
        fn get_contacts(&self, py: Python<'_>) -> Vec<PyContact> {
            self.0
                .contacts()
                .iter()
                .map(|c| self.contact(py, c))
                .collect()
        }

        fn clear(&mut self) {
            self.0.clear();
            self.1.clear();
        }

        #[getter]
        const fn distance_lower_bound(&self) -> f64 {
            self.0.distance_lower_bound
        }

        #[setter]
        const fn set_distance_lower_bound(&mut self, v: f64) {
            self.0.distance_lower_bound = v;
        }
    }
);

query_result_class!(PyDistanceResult = DistanceResult, "DistanceResult", {
    #[getter]
    const fn min_distance(&self) -> f64 {
        self.0.min_distance
    }

    #[setter]
    const fn set_min_distance(&mut self, v: f64) {
        self.0.min_distance = v;
    }

    #[getter]
    fn normal(&self) -> [f64; 3] {
        list3(&self.0.normal)
    }

    #[setter]
    fn set_normal(&mut self, v: [f64; 3]) {
        self.0.normal = vec3(v);
    }

    #[getter]
    fn nearest_points(&self) -> [[f64; 3]; 2] {
        self.0.nearest_points.each_ref().map(list3)
    }

    #[pyo3(name = "getNearestPoint1")]
    fn get_nearest_point1(&self) -> [f64; 3] {
        list3(&self.0.nearest_points[0])
    }

    #[pyo3(name = "getNearestPoint2")]
    fn get_nearest_point2(&self) -> [f64; 3] {
        list3(&self.0.nearest_points[1])
    }

    #[getter]
    const fn b1(&self) -> i32 {
        self.0.b1
    }

    #[setter]
    const fn set_b1(&mut self, v: i32) {
        self.0.b1 = v;
    }

    #[getter]
    const fn b2(&self) -> i32 {
        self.0.b2
    }

    #[setter]
    const fn set_b2(&mut self, v: i32) {
        self.0.b2 = v;
    }

    fn clear(&mut self) {
        self.0.clear();
    }
});

/// A Python geometry borrowed for a query.
pub(crate) enum Geometry<'py> {
    Triangle(PyRef<'py, PyTriangleP>),
    Box(PyRef<'py, PyBox>),
    Sphere(PyRef<'py, PySphere>),
    Ellipsoid(PyRef<'py, PyEllipsoid>),
    Capsule(PyRef<'py, PyCapsule>),
    Cone(PyRef<'py, PyCone>),
    Cylinder(PyRef<'py, PyCylinder>),
    Halfspace(PyRef<'py, PyHalfspace>),
    Plane(PyRef<'py, PyPlane>),
    Convex(PyRef<'py, PyConvexBase>),
    Bvh(PyRef<'py, PyBvhModelBase>),
    HfAabb(PyRef<'py, PyHeightFieldAabb>),
    HfObbrss(PyRef<'py, PyHeightFieldObbrss>),
    Octree(PyRef<'py, PyOcTree>),
}

impl<'py> Geometry<'py> {
    /// Borrows a shape, mesh or height field; other objects raise `TypeError`.
    pub(crate) fn new(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        macro_rules! try_cast {
            ($($py:ident => $variant:ident),*) => {$(
                if let Ok(g) = obj.cast::<$py>() {
                    return Ok(Self::$variant(g.borrow()));
                }
            )*};
        }
        try_cast!(
            PyTriangleP => Triangle,
            PyBox => Box,
            PySphere => Sphere,
            PyEllipsoid => Ellipsoid,
            PyCapsule => Capsule,
            PyCone => Cone,
            PyCylinder => Cylinder,
            PyHalfspace => Halfspace,
            PyPlane => Plane,
            PyConvexBase => Convex,
            PyBvhModelBase => Bvh,
            PyHeightFieldAabb => HfAabb,
            PyHeightFieldObbrss => HfObbrss,
            PyOcTree => Octree
        );
        Err(PyTypeError::new_err(format!(
            "unsupported geometry {}",
            obj.get_type().name()?
        )))
    }

    /// The shape or mesh.
    pub(crate) fn geometry_ref(&self) -> AnyGeometryRef<'_> {
        match self {
            Self::Triangle(g) => (&g.0).into(),
            Self::Box(g) => (&g.0).into(),
            Self::Sphere(g) => (&g.0).into(),
            Self::Ellipsoid(g) => (&g.0).into(),
            Self::Capsule(g) => (&g.0).into(),
            Self::Cone(g) => (&g.0).into(),
            Self::Cylinder(g) => (&g.0).into(),
            Self::Halfspace(g) => (&g.0).into(),
            Self::Plane(g) => (&g.0).into(),
            Self::Convex(g) => (&g.0.base).into(),
            Self::Bvh(g) => (&g.0).into(),
            Self::HfAabb(g) => (&g.0).into(),
            Self::HfObbrss(g) => (&g.0).into(),
            Self::Octree(g) => (&g.0).into(),
        }
    }

    /// The shape, or `None` for a mesh.
    pub(crate) fn shape_ref(&self) -> Option<AnyShapeRef<'_>> {
        match self.geometry_ref() {
            AnyGeometryRef::Shape(s) => Some(s),
            _ => None,
        }
    }
}

/// A borrowed geometry with its local box and occupancy.
pub(crate) struct Borrowed<'py> {
    geometry: Geometry<'py>,
    aabb_local: Aabb,
    uncertain: bool,
}

impl<'py> Borrowed<'py> {
    pub(crate) fn new(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let geometry = Geometry::new(obj)?;
        let base = obj.cast::<PyCollisionGeometry>().map(Bound::borrow);
        let (aabb_local, uncertain) = if let Geometry::Bvh(m) = &geometry {
            (
                m.0.base().aabb_local,
                base.is_ok_and(|g| g.0.is_uncertain()),
            )
        } else {
            let g = base?;
            (g.0.aabb_local, g.0.is_uncertain())
        };
        Ok(Self {
            geometry,
            aabb_local,
            uncertain,
        })
    }

    pub(crate) fn as_ref(&self) -> CollisionGeometryRef<'_> {
        CollisionGeometryRef {
            geometry: self.geometry.geometry_ref(),
            aabb_local: self.aabb_local,
            uncertain: self.uncertain,
        }
    }
}

/// Arguments of a query: `(o1, o2, request, result)` with two `CollisionObject`s or
/// `(o1, tf1, o2, tf2, request, result)` with two geometries.
type QueryArgs<'py, Req, Res> = (
    Bound<'py, PyAny>,
    Transform3s,
    Bound<'py, PyAny>,
    Transform3s,
    Bound<'py, Req>,
    Bound<'py, Res>,
);

fn query_args<'py, Req: PyClass, Res: PyClass>(
    name: &str,
    args: &Bound<'py, PyTuple>,
) -> PyResult<QueryArgs<'py, Req, Res>> {
    let py = args.py();
    let item = |i: usize| args.get_item(i);
    let (g1, tf1, g2, tf2) = match args.len() {
        4 => {
            let o1 = item(0)?.cast_into::<PyCollisionObject>()?;
            let o2 = item(1)?.cast_into::<PyCollisionObject>()?;
            let (o1, o2) = (o1.borrow(), o2.borrow());
            (
                o1.geometry.bind(py).clone().into_any(),
                o1.tf,
                o2.geometry.bind(py).clone().into_any(),
                o2.tf,
            )
        }
        6 => (
            item(0)?,
            item(1)?.cast::<PyTransform3s>()?.get().get(),
            item(2)?,
            item(3)?.cast::<PyTransform3s>()?.get().get(),
        ),
        n => {
            return Err(PyTypeError::new_err(format!(
                "no {name} overload takes {n} arguments"
            )));
        }
    };
    let n = args.len();
    Ok((
        g1,
        tf1,
        g2,
        tf2,
        item(n - 2)?.cast_into::<Req>()?,
        item(n - 1)?.cast_into::<Res>()?,
    ))
}

/// `collide(o1, o2, request, result)` on objects or
/// `collide(o1, tf1, o2, tf2, request, result)` on geometries.
#[pyfunction]
#[pyo3(signature = (*args))]
fn collide(args: &Bound<'_, PyTuple>) -> PyResult<usize> {
    let (g1, tf1, g2, tf2, request, result) =
        query_args::<PyCollisionRequest, PyCollisionResult>("collide", args)?;
    let (b1, b2) = (Borrowed::new(&g1)?, Borrowed::new(&g2)?);
    let ids = (b1.as_ref().geometry.id(), b2.as_ref().geometry.id());
    let mut result = result.borrow_mut();
    let before = result.num_contacts_before();
    let ret = rucoal::collision::collide(
        b1.as_ref(),
        &tf1,
        b2.as_ref(),
        &tf2,
        &mut request.borrow_mut().0,
        &mut result.0,
    );
    result.keep_objects(before, [(ids.0, &g1), (ids.1, &g2)]);
    ret.map_err(py_error)
}

/// `distance(o1, o2, request, result)` on objects or
/// `distance(o1, tf1, o2, tf2, request, result)` on geometries.
#[pyfunction]
#[pyo3(signature = (*args))]
fn distance(args: &Bound<'_, PyTuple>) -> PyResult<f64> {
    let (g1, tf1, g2, tf2, request, result) =
        query_args::<PyDistanceRequest, PyDistanceResult>("distance", args)?;
    let (b1, b2) = (Borrowed::new(&g1)?, Borrowed::new(&g2)?);
    rucoal::collision::distance(
        b1.as_ref(),
        &tf1,
        b2.as_ref(),
        &tf2,
        &mut request.borrow_mut().0,
        &mut result.borrow_mut().0,
    )
    .map_err(py_error)
}

/// Defines a Python query class over two fixed geometries with a persistent solver.
macro_rules! compute_class {
    ($py:ident = $rust:ident, $name:literal, $req:ident, $res:ident -> $ret:ty) => {
        #[doc = concat!("Python `", $name, "`.")]
        #[pyclass(name = $name, module = "rucoal")]
        pub(crate) struct $py {
            o1: Py<PyCollisionGeometry>,
            o2: Py<PyCollisionGeometry>,
            solver: GjkSolver,
        }

        #[pymethods]
        impl $py {
            #[new]
            fn new(
                o1: &Bound<'_, PyCollisionGeometry>,
                o2: &Bound<'_, PyCollisionGeometry>,
            ) -> PyResult<Self> {
                let (b1, b2) = (Borrowed::new(o1.as_any())?, Borrowed::new(o2.as_any())?);
                $rust::new(b1.as_ref(), b2.as_ref()).map_err(py_error)?;
                Ok(Self {
                    o1: o1.clone().unbind(),
                    o2: o2.clone().unbind(),
                    solver: GjkSolver::default(),
                })
            }

            fn __call__(
                &mut self,
                py: Python<'_>,
                tf1: &PyTransform3s,
                tf2: &PyTransform3s,
                request: &Bound<'_, $req>,
                result: &Bound<'_, $res>,
            ) -> PyResult<$ret> {
                let (b1, b2) = (
                    Borrowed::new(self.o1.bind(py).as_any())?,
                    Borrowed::new(self.o2.bind(py).as_any())?,
                );
                let mut query = $rust::new(b1.as_ref(), b2.as_ref()).map_err(py_error)?;
                query.solver = std::mem::take(&mut self.solver);
                let ids = (b1.as_ref().geometry.id(), b2.as_ref().geometry.id());
                let mut result = result.borrow_mut();
                let before = result.num_contacts_before();
                let ret = query.call(
                    &tf1.get(),
                    &tf2.get(),
                    &mut request.borrow_mut().0,
                    &mut result.0,
                );
                self.solver = query.solver;
                result.keep_objects(
                    before,
                    [
                        (ids.0, self.o1.bind(py).as_any()),
                        (ids.1, self.o2.bind(py).as_any()),
                    ],
                );
                ret.map_err(py_error)
            }
        }
    };
}

compute_class!(PyComputeCollision = ComputeCollision, "ComputeCollision", PyCollisionRequest, PyCollisionResult -> usize);
compute_class!(PyComputeDistance = ComputeDistance, "ComputeDistance", PyDistanceRequest, PyDistanceResult -> f64);

/// `value` as a numpy array.
fn numpy_array<'py>(py: Python<'py>, value: impl IntoPyObject<'py>) -> PyResult<Bound<'py, PyAny>> {
    py.import("numpy")?.call_method1("array", (value,))
}

/// Python `CollisionObject`: a geometry at a pose, with its world bounding box.
///
/// The box is shared with the objects `getAABB` returns, so they follow `computeAABB`.
#[pyclass(name = "CollisionObject", module = "rucoal")]
pub(crate) struct PyCollisionObject {
    pub(crate) geometry: Py<PyCollisionGeometry>,
    pub(crate) tf: Transform3s,
    pub(crate) aabb: Py<PyAabb>,
    /// Whether the geometry is a half-space or a plane; shared with broad phase managers,
    /// which read it without the interpreter.
    pub(crate) unbounded: Arc<AtomicBool>,
}

/// Whether `geometry` is a half-space or a plane, whose boxes are infinite.
fn is_unbounded(geometry: &Bound<'_, PyCollisionGeometry>) -> bool {
    geometry.is_instance_of::<PyHalfspace>() || geometry.is_instance_of::<PyPlane>()
}

impl PyCollisionObject {
    /// Computes the geometry's local box if asked, then the world box.
    fn init(&self, py: Python<'_>, compute_local_aabb: bool) -> PyResult<()> {
        if compute_local_aabb {
            self.geometry.bind(py).call_method0("computeLocalAABB")?;
        }
        self.compute_aabb(py)
    }
}

#[pymethods]
impl PyCollisionObject {
    /// `(geometry[, compute_local_aabb])`, `(geometry, tf[, compute_local_aabb])` or
    /// `(geometry, R, T[, compute_local_aabb])`.
    #[new]
    #[pyo3(signature = (geometry, *args))]
    fn new(
        py: Python<'_>,
        geometry: &Bound<'_, PyCollisionGeometry>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let mut args: Vec<Bound<'_, PyAny>> = args.iter().collect();
        let compute_local_aabb = match args.last().map(|a| a.cast::<PyBool>()) {
            Some(Ok(flag)) => {
                let flag = flag.is_true();
                args.pop();
                flag
            }
            _ => true,
        };
        let tf = match args.as_slice() {
            [] => Transform3s::identity(),
            [tf] => tf.cast::<PyTransform3s>()?.get().get(),
            [r, t] => Transform3s::new(mat3(r.extract()?), vec3(t.extract()?)),
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "no CollisionObject constructor takes these {} arguments",
                    args.len() + 1
                )));
            }
        };
        let obj = Self {
            geometry: geometry.clone().unbind(),
            tf,
            aabb: Py::new(py, PyAabb::from(Aabb::default()))?,
            unbounded: Arc::new(AtomicBool::new(is_unbounded(geometry))),
        };
        obj.init(py, compute_local_aabb)?;
        Ok(obj)
    }

    #[pyo3(name = "getObjectType")]
    fn get_object_type(&self, py: Python<'_>) -> PyResult<PyObjectType> {
        let b = Borrowed::new(self.geometry.bind(py).as_any())?;
        Ok(b.as_ref().geometry.object_type().into())
    }

    #[pyo3(name = "getNodeType")]
    fn get_node_type(&self, py: Python<'_>) -> PyResult<PyNodeType> {
        let b = Borrowed::new(self.geometry.bind(py).as_any())?;
        Ok(b.as_ref().geometry.node_type().into())
    }

    #[pyo3(name = "computeAABB")]
    fn compute_aabb(&self, py: Python<'_>) -> PyResult<()> {
        let aabb_local = Borrowed::new(self.geometry.bind(py).as_any())?.aabb_local;
        self.aabb
            .get()
            .set(compute_world_aabb(&aabb_local, &self.tf));
        Ok(())
    }

    #[pyo3(name = "getAABB")]
    fn get_aabb(&self, py: Python<'_>) -> Py<PyAabb> {
        self.aabb.clone_ref(py)
    }

    // Returns numpy arrays, unlike the other bindings: callers do arithmetic on them.
    #[pyo3(name = "getTranslation")]
    fn get_translation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_array(py, list3(self.tf.translation()))
    }

    #[pyo3(name = "setTranslation")]
    fn set_translation(&mut self, t: [f64; 3]) {
        self.tf.set_translation(vec3(t));
    }

    #[pyo3(name = "getRotation")]
    fn get_rotation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_array(py, rows3(self.tf.rotation()))
    }

    #[pyo3(name = "setRotation")]
    fn set_rotation(&mut self, r: [[f64; 3]; 3]) {
        self.tf.set_rotation(mat3(r));
    }

    #[pyo3(name = "getTransform")]
    fn get_transform(&self) -> PyTransform3s {
        self.tf.into()
    }

    #[pyo3(name = "setTransform")]
    fn set_transform(&mut self, tf: &PyTransform3s) {
        self.tf = tf.get();
    }

    #[pyo3(name = "isIdentityTransform")]
    fn is_identity_transform(&self) -> bool {
        self.tf.is_identity(DUMMY_PRECISION)
    }

    #[pyo3(name = "setIdentityTransform")]
    fn set_identity_transform(&mut self) {
        self.tf.set_identity();
    }

    #[pyo3(name = "setCollisionGeometry", signature = (geometry, compute_local_aabb = true))]
    fn set_collision_geometry(
        &mut self,
        py: Python<'_>,
        geometry: &Bound<'_, PyCollisionGeometry>,
        compute_local_aabb: bool,
    ) -> PyResult<()> {
        if !geometry.is(&self.geometry) {
            self.geometry = geometry.clone().unbind();
            self.unbounded
                .store(is_unbounded(geometry), Ordering::Relaxed);
            self.init(py, compute_local_aabb)?;
        }
        Ok(())
    }

    #[pyo3(name = "collisionGeometry")]
    fn collision_geometry(&self, py: Python<'_>) -> Py<PyCollisionGeometry> {
        self.geometry.clone_ref(py)
    }
}

/// Adds the collision classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGjkInitialGuess>()?;
    m.add_class::<PyGjkVariant>()?;
    m.add_class::<PyGjkConvergenceCriterion>()?;
    m.add_class::<PyGjkConvergenceCriterionType>()?;
    m.add_class::<PyCollisionRequestFlag>()?;
    // The enum values are also module attributes, kept for API compatibility.
    let flags = m.getattr("CollisionRequestFlag")?;
    for (name, _) in REQUEST_FLAGS {
        m.add(name, flags.getattr(name)?)?;
    }
    m.add_class::<PyCpuTimes>()?;
    m.add_class::<PyContact>()?;
    m.add_class::<PyCollisionRequest>()?;
    m.add_class::<PyCollisionResult>()?;
    m.add_class::<PyDistanceRequest>()?;
    m.add_class::<PyDistanceResult>()?;
    m.add_class::<PyCollisionObject>()?;
    m.add_class::<PyComputeCollision>()?;
    m.add_class::<PyComputeDistance>()?;
    m.add_function(wrap_pyfunction!(collide, m)?)?;
    m.add_function(wrap_pyfunction!(distance, m)?)?;
    Ok(())
}
