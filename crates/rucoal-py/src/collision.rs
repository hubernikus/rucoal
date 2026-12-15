//! Bindings of `rucoal::collision`: requests, results and contacts.

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::collision::{
    CollisionRequest, CollisionRequestFlag, CollisionResult, Contact, CpuTimes, DistanceRequest,
    DistanceResult,
};
use rucoal::math::{
    GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkInitialGuess, GjkVariant,
};

use crate::math::{list3, vec3};
use crate::{deprecated, no_overload, value_error};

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

/// Python `CollisionRequestFlag`.
#[pyclass(
    name = "CollisionRequestFlag",
    module = "rucoal",
    eq,
    eq_int,
    frozen,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyCollisionRequestFlag {
    #[pyo3(name = "CONTACT")]
    Contact = 0x00001,
    #[pyo3(name = "DISTANCE_LOWER_BOUND")]
    DistanceLowerBound = 0x00002,
    #[pyo3(name = "NO_REQUEST")]
    NoRequest = 0x01000,
}

/// Python `CPUTimes`; read-only like coal's except for `clear`.
#[pyclass(name = "CPUTimes", module = "rucoal")]
pub(crate) struct PyCpuTimes(CpuTimes);

#[pymethods]
impl PyCpuTimes {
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

/// Python `Contact`.
#[pyclass(name = "Contact", module = "rucoal", eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyContact(Contact);

#[pymethods]
impl PyContact {
    #[new]
    fn new() -> Self {
        Self(Contact::default())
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

/// Defines a request class with coal's `QueryRequest` attributes plus `methods`.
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
            fn set_enable_cached_gjk_guess(&mut self, py: Python<'_>, v: bool) -> PyResult<()> {
                deprecated(py, ENABLE_CACHED_GJK_GUESS_DEPRECATED)?;
                self.0.query.enable_cached_gjk_guess = v;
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
            const fn set_enable_timings(&mut self, v: bool) {
                self.0.query.enable_timings = v;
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

/// Defines a result class with coal's `QueryResult` attributes plus `methods`.
macro_rules! query_result_class {
    ($py:ident = $rust:ident, $name:literal, { $($methods:tt)* }) => {
        #[pyclass(name = $name, module = "rucoal")]
        pub(crate) struct $py(pub(crate) $rust);

        #[pymethods]
        impl $py {
            #[new]
            fn new() -> Self {
                Self($rust::default())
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
                    CollisionRequestFlag(flag as i32),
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
    const fn set_enable_contact(&mut self, v: bool) {
        self.0.enable_contact = v;
    }

    #[getter]
    fn enable_distance_lower_bound(&self, py: Python<'_>) -> PyResult<bool> {
        deprecated(py, ENABLE_DISTANCE_LOWER_BOUND_DEPRECATED)?;
        Ok(self.0.enable_distance_lower_bound)
    }

    #[setter]
    fn set_enable_distance_lower_bound(&mut self, py: Python<'_>, v: bool) -> PyResult<()> {
        deprecated(py, ENABLE_DISTANCE_LOWER_BOUND_DEPRECATED)?;
        self.0.enable_distance_lower_bound = v;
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
    /// coal's binding forwards `(enable_nearest_points, rel_err, abs_err)` to the C++
    /// `(enable_nearest_points, enable_signed_distance, rel_err, abs_err)` constructor,
    /// so `rel_err` sets `enable_signed_distance` and `abs_err` sets `rel_err`.
    /// Mirrored so the same Python code gives the same request.
    #[new]
    #[pyo3(signature = (enable_nearest_points = true, rel_err = None, abs_err = None))]
    fn new(enable_nearest_points: bool, rel_err: Option<f64>, abs_err: Option<f64>) -> Self {
        Self(DistanceRequest::new(
            enable_nearest_points,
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
    fn set_enable_nearest_points(&mut self, py: Python<'_>, v: bool) -> PyResult<()> {
        deprecated(py, ENABLE_NEAREST_POINTS_DEPRECATED)?;
        self.0.enable_nearest_points = v;
        Ok(())
    }

    #[getter]
    const fn enable_signed_distance(&self) -> bool {
        self.0.enable_signed_distance
    }

    #[setter]
    const fn set_enable_signed_distance(&mut self, v: bool) {
        self.0.enable_signed_distance = v;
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

query_result_class!(PyCollisionResult = CollisionResult, "CollisionResult", {
    #[pyo3(name = "isCollision")]
    const fn is_collision(&self) -> bool {
        self.0.is_collision()
    }

    #[pyo3(name = "numContacts")]
    const fn num_contacts(&self) -> usize {
        self.0.num_contacts()
    }

    #[pyo3(name = "addContact")]
    fn add_contact(&mut self, c: &PyContact) {
        self.0.add_contact(c.0);
    }

    #[pyo3(name = "getContact")]
    fn get_contact(&self, i: usize) -> PyResult<PyContact> {
        self.0
            .contact(i)
            .map(|c| PyContact(*c))
            .map_err(value_error)
    }

    #[pyo3(name = "getContacts")]
    fn get_contacts(&self) -> Vec<PyContact> {
        self.0.contacts().iter().map(|c| PyContact(*c)).collect()
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    #[getter]
    const fn distance_lower_bound(&self) -> f64 {
        self.0.distance_lower_bound
    }

    #[setter]
    const fn set_distance_lower_bound(&mut self, v: f64) {
        self.0.distance_lower_bound = v;
    }
});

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

/// Adds the collision classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGjkInitialGuess>()?;
    m.add_class::<PyGjkVariant>()?;
    m.add_class::<PyGjkConvergenceCriterion>()?;
    m.add_class::<PyGjkConvergenceCriterionType>()?;
    m.add_class::<PyCollisionRequestFlag>()?;
    // coal's enum exports its values to the module.
    m.add("CONTACT", PyCollisionRequestFlag::Contact)?;
    m.add(
        "DISTANCE_LOWER_BOUND",
        PyCollisionRequestFlag::DistanceLowerBound,
    )?;
    m.add("NO_REQUEST", PyCollisionRequestFlag::NoRequest)?;
    m.add_class::<PyCpuTimes>()?;
    m.add_class::<PyContact>()?;
    m.add_class::<PyCollisionRequest>()?;
    m.add_class::<PyCollisionResult>()?;
    m.add_class::<PyDistanceRequest>()?;
    m.add_class::<PyDistanceResult>()?;
    Ok(())
}
