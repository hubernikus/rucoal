//! Bindings of `rucoal::math`: `Transform3s` and vector conversions.

use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::math::{DUMMY_PRECISION, Matrix3s, Transform3s, Triangle, Vec3s};

use crate::{Reduced, copy_arg, from_state, no_overload, reduce};

/// 3-vector from a Python sequence.
pub(crate) fn vec3(v: [f64; 3]) -> Vec3s {
    Vec3s::from(v)
}

/// 3-vector as a Python list.
pub(crate) fn list3(v: &Vec3s) -> [f64; 3] {
    (*v).into()
}

/// 3x3 matrix from nested rows.
pub(crate) fn mat3(rows: [[f64; 3]; 3]) -> Matrix3s {
    Matrix3s::from_fn(|i, j| rows[i][j])
}

/// 3x3 matrix as nested rows.
pub(crate) fn rows3(m: &Matrix3s) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)]))
}

/// Python `Transform3s`.
///
/// The rotation (column-major) and translation are stored as atomics rather than
/// behind the class's borrow flag, so queries read the transforms they get without an
/// atomic read-modify-write per transform. The interpreter lock orders every access,
/// so relaxed loads and stores suffice. The twelve values are not one atomic unit:
/// reading a transform outside the lock could see a half-written one.
#[pyclass(name = "Transform3s", module = "rucoal", eq, frozen)]
pub(crate) struct PyTransform3s([AtomicU64; 12]);

impl PyTransform3s {
    fn load<const N: usize>(&self, start: usize) -> [f64; N] {
        std::array::from_fn(|i| f64::from_bits(self.0[start + i].load(Ordering::Relaxed)))
    }

    fn store(&self, start: usize, values: &[f64]) {
        for (a, v) in self.0[start..].iter().zip(values) {
            a.store(v.to_bits(), Ordering::Relaxed);
        }
    }

    fn rotation(&self) -> Matrix3s {
        Matrix3s::from_column_slice(&self.load::<9>(0))
    }

    fn translation(&self) -> Vec3s {
        Vec3s::from(self.load::<3>(9))
    }

    pub(crate) fn get(&self) -> Transform3s {
        Transform3s::new(self.rotation(), self.translation())
    }

    pub(crate) fn set(&self, tf: Transform3s) {
        self.store(0, tf.rotation().as_slice());
        self.store(9, tf.translation().as_slice());
    }

    fn update(&self, f: impl FnOnce(&mut Transform3s)) {
        let mut tf = self.get();
        f(&mut tf);
        self.set(tf);
    }
}

impl From<Transform3s> for PyTransform3s {
    fn from(tf: Transform3s) -> Self {
        let p = Self(Default::default());
        p.set(tf);
        p
    }
}

impl Clone for PyTransform3s {
    fn clone(&self) -> Self {
        self.get().into()
    }
}

impl PartialEq for PyTransform3s {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

#[pymethods]
impl PyTransform3s {
    /// `()`, `(R, T)`, `(R)`, `(T)` or `(other)`, the non-quaternion constructor overloads.
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if let Some(copy) = copy_arg::<Self>(args)? {
            return Ok(copy);
        }
        let tf = match args.len() {
            0 => Transform3s::identity(),
            1 => {
                let arg = args.get_item(0)?;
                if let Ok(r) = arg.extract::<[[f64; 3]; 3]>() {
                    Transform3s::from_rotation(mat3(r))
                } else {
                    Transform3s::from_translation(vec3(arg.extract()?))
                }
            }
            2 => Transform3s::new(
                mat3(args.get_item(0)?.extract()?),
                vec3(args.get_item(1)?.extract()?),
            ),
            _ => return Err(no_overload("Transform3s", args)),
        };
        Ok(tf.into())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        reduce(slf.as_any(), &slf.get().get())
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
        slf.get().set(from_state(slf.as_any(), state)?);
        Ok(())
    }

    #[staticmethod]
    #[pyo3(name = "Identity")]
    fn identity() -> Self {
        Transform3s::identity().into()
    }

    #[pyo3(name = "getTranslation")]
    fn get_translation(&self) -> [f64; 3] {
        list3(&self.translation())
    }

    #[pyo3(name = "getRotation")]
    fn get_rotation(&self) -> [[f64; 3]; 3] {
        rows3(&self.rotation())
    }

    #[pyo3(name = "setTranslation")]
    fn set_translation(&self, t: [f64; 3]) {
        self.store(9, &t);
    }

    #[pyo3(name = "setRotation")]
    fn set_rotation(&self, r: [[f64; 3]; 3]) {
        self.store(0, mat3(r).as_slice());
    }

    #[pyo3(name = "setTransform")]
    fn set_transform(&self, r: [[f64; 3]; 3], t: [f64; 3]) {
        self.set(Transform3s::new(mat3(r), vec3(t)));
    }

    #[pyo3(name = "setIdentity")]
    fn set_identity(&self) {
        self.set(Transform3s::identity());
    }

    #[pyo3(name = "isIdentity", signature = (prec = DUMMY_PRECISION))]
    fn is_identity(&self, prec: f64) -> bool {
        self.get().is_identity(prec)
    }

    fn transform(&self, v: [f64; 3]) -> [f64; 3] {
        list3(&self.get().transform(&vec3(v)))
    }

    #[pyo3(name = "inverseInPlace")]
    fn inverse_in_place<'py>(slf: &Bound<'py, Self>) -> Bound<'py, Self> {
        slf.get().update(|tf| {
            tf.inverse_in_place();
        });
        slf.clone()
    }

    fn inverse(&self) -> Self {
        self.get().inverse().into()
    }

    #[pyo3(name = "inverseTimes")]
    fn inverse_times(&self, other: &Self) -> Self {
        self.get().inverse_times(&other.get()).into()
    }

    fn __mul__(&self, other: &Self) -> Self {
        (self.get() * other.get()).into()
    }

    fn __imul__(&self, other: &Self) {
        let other = other.get();
        self.update(|tf| *tf *= other);
    }

    fn __repr__(&self) -> String {
        format!(
            "Transform3s(R={:?}, T={:?})",
            self.get_rotation(),
            self.get_translation()
        )
    }
}

/// Python `Triangle`: vertex indices of a mesh triangle.
#[pyclass(name = "Triangle", module = "rucoal", eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyTriangle(pub(crate) Triangle);

/// Index into a triangle, as an error instead of a panic when out of range.
fn vertex(i: usize) -> PyResult<usize> {
    if i < Triangle::size() {
        Ok(i)
    } else {
        Err(PyIndexError::new_err("triangle index out of range"))
    }
}

#[pymethods]
impl PyTriangle {
    /// `()` (all indices invalid), `(p1, p2, p3)` or `(other)`.
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if let Some(copy) = copy_arg::<Self>(args)? {
            return Ok(copy);
        }
        Ok(Self(match args.len() {
            0 => Triangle::default(),
            3 => Triangle::new(
                args.get_item(0)?.extract()?,
                args.get_item(1)?.extract()?,
                args.get_item(2)?.extract()?,
            ),
            _ => return Err(no_overload("Triangle", args)),
        }))
    }

    fn __getitem__(&self, i: usize) -> PyResult<usize> {
        Ok(self.0[vertex(i)?])
    }

    fn __setitem__(&mut self, i: usize, v: usize) -> PyResult<()> {
        self.0[vertex(i)?] = v;
        Ok(())
    }

    fn set(&mut self, p1: usize, p2: usize, p3: usize) {
        self.0.set(p1, p2, p3);
    }

    #[staticmethod]
    fn size() -> usize {
        Triangle::size()
    }

    fn __repr__(&self) -> String {
        format!("Triangle({}, {}, {})", self.0[0], self.0[1], self.0[2])
    }
}

/// Adds the math classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTransform3s>()?;
    m.add_class::<PyTriangle>()?;
    Ok(())
}
