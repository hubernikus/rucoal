//! Bindings of rucoal's bounding volumes: `AABB` with `translate` and `rotate`,
//! the only bounding volume the Python API exposes.

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::bv::aabb::{self, Aabb};
use rucoal::math::Matrix3s;

use crate::math::{list3, vec3};
use crate::{Reduced, copy_arg, from_state, no_overload, reduce};

/// Python `AABB`.
#[pyclass(name = "AABB", module = "rucoal", eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyAabb(pub(crate) Aabb);

#[pymethods]
impl PyAabb {
    /// `()`, `(other)`, `(v)`, `(a, b)`, `(core, delta)` or `(a, b, c)`.
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if let Some(copy) = copy_arg::<Self>(args)? {
            return Ok(copy);
        }
        let v = |i: usize| -> PyResult<_> { Ok(vec3(args.get_item(i)?.extract()?)) };
        Ok(Self(match args.len() {
            0 => Aabb::default(),
            1 => Aabb::from_point(v(0)?),
            2 => {
                if let Ok(core) = args.get_item(0)?.cast::<Self>() {
                    Aabb::from_core(&core.borrow().0, &v(1)?)
                } else {
                    Aabb::from_points(&v(0)?, &v(1)?)
                }
            }
            3 => Aabb::from_three_points(&v(0)?, &v(1)?, &v(2)?),
            _ => return Err(no_overload("AABB", args)),
        }))
    }

    #[getter]
    fn min_(&self) -> [f64; 3] {
        list3(&self.0.min)
    }

    #[setter]
    fn set_min_(&mut self, v: [f64; 3]) {
        self.0.min = vec3(v);
    }

    #[getter]
    fn max_(&self) -> [f64; 3] {
        list3(&self.0.max)
    }

    #[setter]
    fn set_max_(&mut self, v: [f64; 3]) {
        self.0.max = vec3(v);
    }

    /// Whether the box contains a point or another `AABB`.
    fn contain(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(b) = other.cast::<Self>() {
            return Ok(self.0.contain_aabb(&b.borrow().0));
        }
        Ok(self.0.contain(&vec3(other.extract()?)))
    }

    /// Whether the boxes overlap; with `overlapping_part`, also writes the intersection there.
    #[pyo3(signature = (other, overlapping_part = None))]
    fn overlap(&self, other: &Self, overlapping_part: Option<&Bound<'_, Self>>) -> bool {
        match overlapping_part {
            Some(part) => {
                let mut out = part.borrow().0;
                let hit = self.0.overlap_with_part(&other.0, &mut out);
                part.borrow_mut().0 = out;
                hit
            }
            None => self.0.overlap(&other.0),
        }
    }

    fn distance(&self, other: &Self) -> f64 {
        self.0.distance(&other.0, None)
    }

    /// The volume, as the Python API binds `size` to it.
    fn size(&self) -> f64 {
        self.0.volume()
    }

    fn center(&self) -> [f64; 3] {
        list3(&self.0.center())
    }

    fn width(&self) -> f64 {
        self.0.width()
    }

    fn height(&self) -> f64 {
        self.0.height()
    }

    fn depth(&self) -> f64 {
        self.0.depth()
    }

    fn volume(&self) -> f64 {
        self.0.volume()
    }

    /// `(core, ratio)`, `(delta)` with a scalar or a 3-vector; returns `self`.
    #[pyo3(signature = (*args))]
    fn expand<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, Self>> {
        match args.len() {
            2 => {
                let core = args.get_item(0)?.cast::<Self>()?.borrow().0;
                let ratio: f64 = args.get_item(1)?.extract()?;
                slf.borrow_mut().0.expand_ratio(&core, ratio);
            }
            1 => {
                let arg = args.get_item(0)?;
                if let Ok(delta) = arg.extract::<f64>() {
                    slf.borrow_mut().0.expand_scalar(delta);
                } else {
                    let delta = vec3(arg.extract()?);
                    slf.borrow_mut().0.expand(&delta);
                }
            }
            _ => return Err(no_overload("AABB.expand", args)),
        }
        Ok(slf.clone())
    }

    fn __add__(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }

    // Takes both as Bound so `a += a` does not hit a borrow conflict.
    fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(b) = other.cast::<Self>() {
            let b = b.borrow().0;
            slf.borrow_mut().0 += b;
        } else {
            let p = vec3(other.extract()?);
            slf.borrow_mut().0 += p;
        }
        Ok(())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        reduce(slf.as_any(), &slf.borrow().0)
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
        slf.borrow_mut().0 = from_state(slf.as_any(), state)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("AABB(min_={:?}, max_={:?})", self.min_(), self.max_())
    }
}

/// `aabb` moved by `t`.
#[pyfunction]
fn translate(aabb: &PyAabb, t: [f64; 3]) -> PyAabb {
    PyAabb(aabb::translate(&aabb.0, &vec3(t)))
}

/// Smallest `AABB` containing `aabb` rotated by `R`.
#[pyfunction]
#[pyo3(signature = (aabb, R))]
#[expect(non_snake_case, reason = "keeps the Python API's keyword name")]
fn rotate(aabb: &PyAabb, R: [[f64; 3]; 3]) -> PyAabb {
    PyAabb(aabb::rotate(&aabb.0, &Matrix3s::from_fn(|i, j| R[i][j])))
}

/// Adds the bounding volume classes and functions to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAabb>()?;
    m.add_function(wrap_pyfunction!(translate, m)?)?;
    m.add_function(wrap_pyfunction!(rotate, m)?)?;
    Ok(())
}
