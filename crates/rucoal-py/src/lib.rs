//! Python bindings of rucoal, imported as `rucoal._rucoal`.
//!
//! One file per area, each with a `register` function called from the module init below.
//! Classes and methods carry coal's Python names so tests can run the same code on both.

use nalgebra::Isometry3;
use pyo3::PyClass;
use pyo3::exceptions::{PyDeprecationWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

/// Defines a Python enum mirroring a rucoal enum, with conversions both ways.
macro_rules! py_enum {
    ($py:ident = $rust:ident, $name:literal { $($variant:ident = $pyname:literal),* $(,)? }) => {
        #[pyclass(name = $name, module = "rucoal", eq, eq_int, frozen, from_py_object)]
        #[derive(Clone, Copy, PartialEq, Eq)]
        // Variant names mirror coal's, which may share a postfix.
        #[allow(clippy::enum_variant_names)]
        pub(crate) enum $py {
            $(
                #[pyo3(name = $pyname)]
                $variant,
            )*
        }

        impl From<$rust> for $py {
            fn from(v: $rust) -> Self {
                match v {
                    $($rust::$variant => Self::$variant,)*
                }
            }
        }

        impl From<$py> for $rust {
            fn from(v: $py) -> Self {
                match v {
                    $($py::$variant => Self::$variant,)*
                }
            }
        }
    };
}

mod collision;
mod math;
mod shape;

/// Error for argument combinations no overload of `class` accepts.
fn no_overload(class: &str, args: &Bound<'_, PyTuple>) -> PyErr {
    PyTypeError::new_err(format!(
        "no {class} constructor takes these {} arguments",
        args.len()
    ))
}

/// The single argument if it is a `T`, for copy constructors.
fn copy_arg<T: PyClass + Clone>(args: &Bound<'_, PyTuple>) -> PyResult<Option<T>> {
    if args.len() != 1 {
        return Ok(None);
    }
    Ok(args
        .get_item(0)?
        .cast::<T>()
        .ok()
        .map(|b| b.borrow().clone()))
}

/// Converts a rucoal error into a Python `ValueError`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "used as map_err(value_error)"
)]
fn value_error(e: rucoal::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Emits a `DeprecationWarning` like coal does for deprecated attributes.
fn deprecated(py: Python<'_>, msg: &std::ffi::CStr) -> PyResult<()> {
    PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), msg, 1)
}

/// Signed distance in metres between two spheres given by centre and radius.
#[pyfunction]
fn sphere_sphere_distance(c1: [f64; 3], r1: f64, c2: [f64; 3], r2: f64) -> f64 {
    rucoal::sphere_sphere_distance(
        &rucoal::Sphere { radius: r1 },
        &Isometry3::translation(c1[0], c1[1], c1[2]),
        &rucoal::Sphere { radius: r2 },
        &Isometry3::translation(c2[0], c2[1], c2[2]),
    )
}

/// Native module behind the `rucoal` Python package.
#[pymodule]
#[pyo3(name = "_rucoal")]
fn rucoal_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sphere_sphere_distance, m)?)?;
    math::register(m)?;
    shape::register(m)?;
    collision::register(m)?;
    Ok(())
}
