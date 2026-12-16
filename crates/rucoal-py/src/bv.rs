//! Bindings of rucoal's bounding volumes: `AABB` with `translate` and `rotate`,
//! the only bounding volume the Python API exposes.

use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::bv::aabb::{self, Aabb};
use rucoal::math::{Matrix3s, Vec3s};

use crate::math::{list3, vec3};
use crate::{Reduced, copy_arg, from_state, no_overload, reduce};

/// Python `AABB`.
///
/// The box is stored as atomics rather than behind the class's borrow flag, so broad
/// phase managers read the boxes of their objects without an atomic read-modify-write
/// per box. The interpreter lock orders every access, so relaxed loads and stores
/// suffice.
#[pyclass(name = "AABB", module = "rucoal", eq, frozen)]
pub(crate) struct PyAabb([AtomicU64; 6]);

impl PyAabb {
    pub(crate) fn get(&self) -> Aabb {
        let v = |i: usize| f64::from_bits(self.0[i].load(Ordering::Relaxed));
        Aabb {
            min: Vec3s::new(v(0), v(1), v(2)),
            max: Vec3s::new(v(3), v(4), v(5)),
        }
    }

    pub(crate) fn set(&self, aabb: Aabb) {
        for (a, v) in self.0.iter().zip(aabb.min.iter().chain(aabb.max.iter())) {
            a.store(v.to_bits(), Ordering::Relaxed);
        }
    }
}

impl From<Aabb> for PyAabb {
    fn from(aabb: Aabb) -> Self {
        let b = Self(Default::default());
        b.set(aabb);
        b
    }
}

impl Clone for PyAabb {
    fn clone(&self) -> Self {
        self.get().into()
    }
}

impl PartialEq for PyAabb {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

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
        Ok(match args.len() {
            0 => Aabb::default(),
            1 => Aabb::from_point(v(0)?),
            2 => {
                if let Ok(core) = args.get_item(0)?.cast::<Self>() {
                    Aabb::from_core(&core.get().get(), &v(1)?)
                } else {
                    Aabb::from_points(&v(0)?, &v(1)?)
                }
            }
            3 => Aabb::from_three_points(&v(0)?, &v(1)?, &v(2)?),
            _ => return Err(no_overload("AABB", args)),
        }
        .into())
    }

    #[getter]
    fn min_(&self) -> [f64; 3] {
        list3(&self.get().min)
    }

    #[setter]
    fn set_min_(&self, v: [f64; 3]) {
        let mut aabb = self.get();
        aabb.min = vec3(v);
        self.set(aabb);
    }

    #[getter]
    fn max_(&self) -> [f64; 3] {
        list3(&self.get().max)
    }

    #[setter]
    fn set_max_(&self, v: [f64; 3]) {
        let mut aabb = self.get();
        aabb.max = vec3(v);
        self.set(aabb);
    }

    /// Whether the box contains a point or another `AABB`.
    fn contain(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(b) = other.cast::<Self>() {
            return Ok(self.get().contain_aabb(&b.get().get()));
        }
        Ok(self.get().contain(&vec3(other.extract()?)))
    }

    /// Whether the boxes overlap; with `overlapping_part`, also writes the intersection there.
    #[pyo3(signature = (other, overlapping_part = None))]
    fn overlap(&self, other: &Self, overlapping_part: Option<&Bound<'_, Self>>) -> bool {
        match overlapping_part {
            Some(part) => {
                let part = part.get();
                let mut out = part.get();
                let hit = self.get().overlap_with_part(&other.get(), &mut out);
                part.set(out);
                hit
            }
            None => self.get().overlap(&other.get()),
        }
    }

    fn distance(&self, other: &Self) -> f64 {
        self.get().distance(&other.get(), None)
    }

    /// The volume, as the Python API binds `size` to it.
    fn size(&self) -> f64 {
        self.get().volume()
    }

    fn center(&self) -> [f64; 3] {
        list3(&self.get().center())
    }

    fn width(&self) -> f64 {
        self.get().width()
    }

    fn height(&self) -> f64 {
        self.get().height()
    }

    fn depth(&self) -> f64 {
        self.get().depth()
    }

    fn volume(&self) -> f64 {
        self.get().volume()
    }

    /// `(core, ratio)`, `(delta)` with a scalar or a 3-vector; returns `self`.
    #[pyo3(signature = (*args))]
    fn expand<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, Self>> {
        let mut aabb = slf.get().get();
        match args.len() {
            2 => {
                let core = args.get_item(0)?.cast::<Self>()?.get().get();
                let ratio: f64 = args.get_item(1)?.extract()?;
                aabb.expand_ratio(&core, ratio);
            }
            1 => {
                let arg = args.get_item(0)?;
                if let Ok(delta) = arg.extract::<f64>() {
                    aabb.expand_scalar(delta);
                } else {
                    aabb.expand(&vec3(arg.extract()?));
                }
            }
            _ => return Err(no_overload("AABB.expand", args)),
        }
        slf.get().set(aabb);
        Ok(slf.clone())
    }

    fn __add__(&self, other: &Self) -> Self {
        (self.get() + other.get()).into()
    }

    fn __iadd__(&self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut aabb = self.get();
        if let Ok(b) = other.cast::<Self>() {
            aabb += b.get().get();
        } else {
            aabb += vec3(other.extract()?);
        }
        self.set(aabb);
        Ok(())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        reduce(slf.as_any(), &slf.get().get())
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
        slf.get().set(from_state(slf.as_any(), state)?);
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("AABB(min_={:?}, max_={:?})", self.min_(), self.max_())
    }
}

/// `aabb` moved by `t`.
#[pyfunction]
fn translate(aabb: &PyAabb, t: [f64; 3]) -> PyAabb {
    aabb::translate(&aabb.get(), &vec3(t)).into()
}

/// Smallest `AABB` containing `aabb` rotated by `R`.
#[pyfunction]
#[pyo3(signature = (aabb, R))]
#[expect(non_snake_case, reason = "keeps the Python API's keyword name")]
fn rotate(aabb: &PyAabb, R: [[f64; 3]; 3]) -> PyAabb {
    aabb::rotate(&aabb.get(), &Matrix3s::from_fn(|i, j| R[i][j])).into()
}

/// Adds the bounding volume classes and functions to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAabb>()?;
    m.add_function(wrap_pyfunction!(translate, m)?)?;
    m.add_function(wrap_pyfunction!(rotate, m)?)?;
    Ok(())
}
