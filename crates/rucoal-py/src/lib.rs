//! Python bindings of rucoal, imported as `rucoal._rucoal`.
//!
//! One file per area, each with a `register` function called from the module init below.
//! Classes and methods keep the reference Python API names for API compatibility.

use pyo3::PyClass;
use pyo3::exceptions::{PyDeprecationWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple, PyType};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Defines a Python enum mirroring a rucoal enum, with conversions both ways.
macro_rules! py_enum {
    ($py:ident = $rust:ident, $name:literal { $($variant:ident = $pyname:literal),* $(,)? }) => {
        #[pyclass(name = $name, module = "rucoal", eq, eq_int, frozen, from_py_object)]
        #[derive(Clone, Copy, PartialEq, Eq)]
        // Variant names are kept for API compatibility and may share a postfix.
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

mod broadphase;
mod bv;
mod bvh;
mod collision;
mod gjk;
mod math;
mod mesh_loader;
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

/// Emits a `DeprecationWarning` for deprecated attributes.
fn deprecated(py: Python<'_>, msg: &std::ffi::CStr) -> PyResult<()> {
    PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), msg, 1)
}

/// Pickle reduction: the class, called without arguments on unpickling, and the
/// `MessagePack` state then passed to `__setstate__`.
type Reduced<'py> = (Bound<'py, PyType>, (), Bound<'py, PyBytes>);

/// `__reduce__` of a class wrapping the serializable `value`.
fn reduce<'py, T: Serialize>(obj: &Bound<'py, PyAny>, value: &T) -> PyResult<Reduced<'py>> {
    let state = rmp_serde::to_vec(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((obj.get_type(), (), PyBytes::new(obj.py(), &state)))
}

/// Value of a pickle state made by [`reduce`].
fn from_state<T: DeserializeOwned>(state: &[u8]) -> PyResult<T> {
    rmp_serde::from_slice(state).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Native module behind the `rucoal` Python package.
#[pymodule]
#[pyo3(name = "_rucoal")]
fn rucoal_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    math::register(m)?;
    shape::register(m)?;
    collision::register(m)?;
    bv::register(m)?;
    gjk::register(m)?;
    bvh::register(m)?;
    mesh_loader::register(m)?;
    broadphase::register(m)?;
    Ok(())
}
