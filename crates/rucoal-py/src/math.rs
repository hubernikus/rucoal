//! Bindings of `rucoal::math`: `Transform3s` and vector conversions.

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
#[pyclass(name = "Transform3s", module = "rucoal", eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyTransform3s(pub(crate) Transform3s);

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
        Ok(Self(tf))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        reduce(slf.as_any(), &slf.borrow().0)
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
        slf.borrow_mut().0 = from_state(slf.as_any(), state)?;
        Ok(())
    }

    #[staticmethod]
    #[pyo3(name = "Identity")]
    fn identity() -> Self {
        Self(Transform3s::identity())
    }

    #[pyo3(name = "getTranslation")]
    fn get_translation(&self) -> [f64; 3] {
        list3(self.0.translation())
    }

    #[pyo3(name = "getRotation")]
    fn get_rotation(&self) -> [[f64; 3]; 3] {
        rows3(self.0.rotation())
    }

    #[pyo3(name = "setTranslation")]
    fn set_translation(&mut self, t: [f64; 3]) {
        self.0.set_translation(vec3(t));
    }

    #[pyo3(name = "setRotation")]
    fn set_rotation(&mut self, r: [[f64; 3]; 3]) {
        self.0.set_rotation(mat3(r));
    }

    #[pyo3(name = "setTransform")]
    fn set_transform(&mut self, r: [[f64; 3]; 3], t: [f64; 3]) {
        self.0.set_transform(mat3(r), vec3(t));
    }

    #[pyo3(name = "setIdentity")]
    fn set_identity(&mut self) {
        self.0.set_identity();
    }

    #[pyo3(name = "isIdentity", signature = (prec = DUMMY_PRECISION))]
    fn is_identity(&self, prec: f64) -> bool {
        self.0.is_identity(prec)
    }

    fn transform(&self, v: [f64; 3]) -> [f64; 3] {
        list3(&self.0.transform(&vec3(v)))
    }

    #[pyo3(name = "inverseInPlace")]
    fn inverse_in_place(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.0.inverse_in_place();
        slf
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    #[pyo3(name = "inverseTimes")]
    fn inverse_times(&self, other: &Self) -> Self {
        Self(self.0.inverse_times(&other.0))
    }

    fn __mul__(&self, other: &Self) -> Self {
        Self(self.0 * other.0)
    }

    // Takes both as Bound so `tf *= tf` does not hit a borrow conflict.
    fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, Self>) {
        let other = other.borrow().0;
        slf.borrow_mut().0 *= other;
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
