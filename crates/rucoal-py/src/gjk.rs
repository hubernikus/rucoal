//! Bindings of rucoal's GJK and Minkowski difference.

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::collision::AnyGeometryRef;
use rucoal::math::{SupportFuncGuess, Transform3s};
use rucoal::narrowphase::gjk::{Gjk, GjkStatus};
use rucoal::narrowphase::minkowski_difference::MinkowskiDiff;
use rucoal::narrowphase::support_functions::{ShapeRef, SupportOptions};

use crate::collision::{PyGjkConvergenceCriterion, PyGjkConvergenceCriterionType, PyGjkVariant};
use crate::math::{PyTransform3s, list3, vec3};
use crate::shape::{
    PyBox, PyCapsule, PyCone, PyConvexBase, PyCylinder, PyEllipsoid, PySphere, PyTriangleP,
};

py_enum!(PyGjkStatus = GjkStatus, "GJKStatus" {
    DidNotRun = "DidNotRun",
    Failed = "Failed",
    NoCollisionEarlyStopped = "NoCollisionEarlyStopped",
    NoCollision = "NoCollision",
    CollisionWithPenetrationInformation = "CollisionWithPenetrationInformation",
    Collision = "Collision",
});

/// A Python shape borrowed for one support computation.
enum Borrowed<'py> {
    Triangle(PyRef<'py, PyTriangleP>),
    Box(PyRef<'py, PyBox>),
    Sphere(PyRef<'py, PySphere>),
    Ellipsoid(PyRef<'py, PyEllipsoid>),
    Capsule(PyRef<'py, PyCapsule>),
    Cone(PyRef<'py, PyCone>),
    Cylinder(PyRef<'py, PyCylinder>),
    Convex(PyRef<'py, PyConvexBase>),
}

impl<'py> Borrowed<'py> {
    /// Borrows a shape GJK supports; other geometries raise `RuntimeError`, a convex
    /// polytope without points `ValueError`.
    fn new(shape: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(s) = shape.cast::<PyConvexBase>() {
            let s = s.borrow();
            if let Some(msg) = AnyGeometryRef::from(&s.0.base).missing_data() {
                return Err(PyValueError::new_err(msg));
            }
            return Ok(Self::Convex(s));
        }
        macro_rules! try_cast {
            ($($py:ident => $variant:ident),*) => {$(
                if let Ok(s) = shape.cast::<$py>() {
                    return Ok(Self::$variant(s.borrow()));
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
            PyCylinder => Cylinder
        );
        Err(PyRuntimeError::new_err("Unsupported geometric shape"))
    }

    fn shape_ref(&self) -> ShapeRef<'_> {
        match self {
            Self::Triangle(s) => (&s.0).into(),
            Self::Box(s) => (&s.0).into(),
            Self::Sphere(s) => (&s.0).into(),
            Self::Ellipsoid(s) => (&s.0).into(),
            Self::Capsule(s) => (&s.0).into(),
            Self::Cone(s) => (&s.0).into(),
            Self::Cylinder(s) => (&s.0).into(),
            Self::Convex(s) => (&s.0.base).into(),
        }
    }
}

const fn options(compute_swept_sphere_support: bool) -> SupportOptions {
    if compute_swept_sphere_support {
        SupportOptions::WithSweptSphere
    } else {
        SupportOptions::NoSweptSphere
    }
}

/// Python `MinkowskiDiff`. It keeps the Python shapes and rebuilds the Rust Minkowski
/// difference, with fresh support data, for each call.
#[pyclass(name = "MinkowskiDiff", module = "rucoal")]
#[derive(Default)]
pub(crate) struct PyMinkowskiDiff {
    shapes: Option<[Py<PyAny>; 2]>,
    tfs: Option<[Transform3s; 2]>,
    options: SupportOptions,
    swept_sphere_radius: [f64; 2],
    normalize_support_direction: bool,
}

impl PyMinkowskiDiff {
    /// Runs `f` on the Rust Minkowski difference of the stored shapes.
    fn with<R>(&self, py: Python<'_>, f: impl FnOnce(&mut MinkowskiDiff<'_>) -> R) -> PyResult<R> {
        let Some([s0, s1]) = &self.shapes else {
            // Unset, the native object would dereference null shapes.
            return Err(PyRuntimeError::new_err("MinkowskiDiff.set was not called"));
        };
        let (b0, b1) = (Borrowed::new(s0.bind(py))?, Borrowed::new(s1.bind(py))?);
        let mut md = build(&b0, &b1, self.tfs.as_ref(), self.options);
        md.swept_sphere_radius = self.swept_sphere_radius;
        md.normalize_support_direction = self.normalize_support_direction;
        Ok(f(&mut md))
    }
}

fn build<'a>(
    b0: &'a Borrowed<'_>,
    b1: &'a Borrowed<'_>,
    tfs: Option<&[Transform3s; 2]>,
    options: SupportOptions,
) -> MinkowskiDiff<'a> {
    let (r0, r1) = (b0.shape_ref(), b1.shape_ref());
    match tfs {
        Some([tf0, tf1]) => MinkowskiDiff::new(r0, r1, tf0, tf1, options),
        None => MinkowskiDiff::new_identity(r0, r1, options),
    }
}

#[pymethods]
impl PyMinkowskiDiff {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// `set(shape0, shape1[, tf0, tf1][, compute_swept_sphere_support])`.
    #[pyo3(signature = (shape0, shape1, *args))]
    fn set(
        &mut self,
        shape0: &Bound<'_, PyAny>,
        shape1: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<()> {
        let flag = |i: usize| -> PyResult<bool> {
            if args.len() > i {
                args.get_item(i)?.extract()
            } else {
                Ok(false)
            }
        };
        let tf = |i: usize| -> PyResult<Transform3s> {
            Ok(args.get_item(i)?.cast::<PyTransform3s>()?.get().get())
        };
        let (tfs, swept) = match args.len() {
            0 | 1 => (None, flag(0)?),
            2 | 3 => (Some([tf(0)?, tf(1)?]), flag(2)?),
            _ => {
                return Err(PyTypeError::new_err(
                    "MinkowskiDiff.set takes two shapes, optional transforms and a flag",
                ));
            }
        };
        let (b0, b1) = (Borrowed::new(shape0)?, Borrowed::new(shape1)?);
        let opts = options(swept);
        let md = build(&b0, &b1, tfs.as_ref(), opts);
        self.swept_sphere_radius = md.swept_sphere_radius;
        self.normalize_support_direction = md.normalize_support_direction;
        self.options = opts;
        self.tfs = tfs;
        self.shapes = Some([shape0.clone().unbind(), shape1.clone().unbind()]);
        Ok(())
    }

    /// Support of shape0 along `direction`, in the frame of shape0.
    #[pyo3(signature = (direction, hint = 0, compute_swept_sphere_support = false))]
    fn support0(
        &self,
        py: Python<'_>,
        direction: [f64; 3],
        hint: i32,
        compute_swept_sphere_support: bool,
    ) -> PyResult<[f64; 3]> {
        let mut h = hint;
        let opts = options(compute_swept_sphere_support);
        self.with(py, |md| list3(&md.support0(&vec3(direction), &mut h, opts)))
    }

    /// Support of shape1 along `direction`, in the frame of shape0.
    #[pyo3(signature = (direction, hint = 0, compute_swept_sphere_support = false))]
    fn support1(
        &self,
        py: Python<'_>,
        direction: [f64; 3],
        hint: i32,
        compute_swept_sphere_support: bool,
    ) -> PyResult<[f64; 3]> {
        let mut h = hint;
        let opts = options(compute_swept_sphere_support);
        self.with(py, |md| list3(&md.support1(&vec3(direction), &mut h, opts)))
    }

    /// Supports of shape0 along `direction` and of shape1 along `-direction`, and the updated hints.
    #[pyo3(signature = (direction, hint = [0, 0]))]
    fn support(
        &self,
        py: Python<'_>,
        direction: [f64; 3],
        hint: [i32; 2],
    ) -> PyResult<([f64; 3], [f64; 3], [i32; 2])> {
        let mut h = SupportFuncGuess::from(hint);
        let (s0, s1) = self.with(py, |md| md.support(&vec3(direction), &mut h))?;
        Ok((list3(&s0), list3(&s1), [h[0], h[1]]))
    }

    #[getter]
    const fn swept_sphere_radius(&self) -> [f64; 2] {
        self.swept_sphere_radius
    }

    #[setter]
    const fn set_swept_sphere_radius(&mut self, v: [f64; 2]) {
        self.swept_sphere_radius = v;
    }

    #[getter]
    const fn normalize_support_direction(&self) -> bool {
        self.normalize_support_direction
    }

    #[setter]
    const fn set_normalize_support_direction(&mut self, v: bool) {
        self.normalize_support_direction = v;
    }
}

/// Python `GJK`.
#[pyclass(name = "GJK", module = "rucoal")]
pub(crate) struct PyGjk(Gjk);

#[pymethods]
impl PyGjk {
    #[new]
    fn new(max_iterations: usize, tolerance: f64) -> PyResult<Self> {
        if tolerance <= 0.0 {
            return Err(PyRuntimeError::new_err("tolerance must be positive"));
        }
        Ok(Self(Gjk::new(max_iterations, tolerance)))
    }

    #[getter]
    const fn distance(&self) -> f64 {
        self.0.distance
    }

    #[setter]
    const fn set_distance(&mut self, v: f64) {
        self.0.distance = v;
    }

    #[getter]
    fn ray(&self) -> [f64; 3] {
        list3(&self.0.ray)
    }

    #[setter]
    fn set_ray(&mut self, v: [f64; 3]) {
        self.0.ray = vec3(v);
    }

    #[getter]
    fn support_hint(&self) -> [i32; 2] {
        [self.0.support_hint[0], self.0.support_hint[1]]
    }

    #[setter]
    fn set_support_hint(&mut self, v: [i32; 2]) {
        self.0.support_hint = SupportFuncGuess::from(v);
    }

    #[getter]
    fn gjk_variant(&self) -> PyGjkVariant {
        self.0.gjk_variant.into()
    }

    #[setter]
    fn set_gjk_variant(&mut self, v: PyGjkVariant) {
        self.0.gjk_variant = v.into();
    }

    #[getter]
    fn convergence_criterion(&self) -> PyGjkConvergenceCriterion {
        self.0.convergence_criterion.into()
    }

    #[setter]
    fn set_convergence_criterion(&mut self, v: PyGjkConvergenceCriterion) {
        self.0.convergence_criterion = v.into();
    }

    #[getter]
    fn convergence_criterion_type(&self) -> PyGjkConvergenceCriterionType {
        self.0.convergence_criterion_type.into()
    }

    #[setter]
    fn set_convergence_criterion_type(&mut self, v: PyGjkConvergenceCriterionType) {
        self.0.convergence_criterion_type = v.into();
    }

    fn reset(&mut self, max_iterations: usize, tolerance: f64) -> PyResult<()> {
        if tolerance <= 0.0 {
            return Err(PyRuntimeError::new_err("tolerance must be positive"));
        }
        self.0.reset(max_iterations, tolerance);
        Ok(())
    }

    #[pyo3(signature = (shape, guess, supportHint = [0, 0]))]
    #[expect(non_snake_case, reason = "keyword name of the mirrored Python API")]
    fn evaluate(
        &mut self,
        py: Python<'_>,
        shape: &Bound<'_, PyMinkowskiDiff>,
        guess: [f64; 3],
        supportHint: [i32; 2],
    ) -> PyResult<PyGjkStatus> {
        let hint = SupportFuncGuess::from(supportHint);
        let status = shape
            .borrow()
            .with(py, |md| self.0.evaluate(md, &vec3(guess), &hint))?;
        Ok(status.into())
    }

    #[pyo3(name = "getTolerance")]
    const fn get_tolerance(&self) -> f64 {
        self.0.get_tolerance()
    }

    #[pyo3(name = "getNumMaxIterations")]
    const fn get_num_max_iterations(&self) -> usize {
        self.0.get_num_max_iterations()
    }

    #[pyo3(name = "getNumIterations")]
    const fn get_num_iterations(&self) -> usize {
        self.0.get_num_iterations()
    }

    #[pyo3(name = "getNumIterationsMomentumStopped")]
    const fn get_num_iterations_momentum_stopped(&self) -> usize {
        self.0.get_num_iterations_momentum_stopped()
    }

    #[pyo3(name = "hasClosestPoints")]
    fn has_closest_points(&self) -> bool {
        self.0.has_closest_points()
    }

    /// Witness points on both shapes and the normal from shape0 to shape1, returned
    /// as a tuple instead of filled into output arguments.
    #[pyo3(name = "getWitnessPointsAndNormal")]
    fn get_witness_points_and_normal(
        &self,
        py: Python<'_>,
        shape: &Bound<'_, PyMinkowskiDiff>,
    ) -> PyResult<([f64; 3], [f64; 3], [f64; 3])> {
        let (w0, w1, n) = shape
            .borrow()
            .with(py, |md| self.0.get_witness_points_and_normal(md))?;
        Ok((list3(&w0), list3(&w1), list3(&n)))
    }

    #[pyo3(name = "setDistanceEarlyBreak")]
    const fn set_distance_early_break(&mut self, dup: f64) {
        self.0.set_distance_early_break(dup);
    }

    #[pyo3(name = "getGuessFromSimplex")]
    fn get_guess_from_simplex(&self) -> [f64; 3] {
        list3(&self.0.get_guess_from_simplex())
    }
}

/// Adds the GJK and Minkowski difference classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::add_enum::<PyGjkStatus>(m)?;
    m.add_class::<PyMinkowskiDiff>()?;
    m.add_class::<PyGjk>()?;
    Ok(())
}
