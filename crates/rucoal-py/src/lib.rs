//! Python bindings of rucoal, imported as `rucoal._rucoal`.
//!
//! One file per area, each with a `register` function called from the module init below.
//! Classes and methods keep the reference Python API names for API compatibility.

use pyo3::PyClass;
use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple, PyType};
use serde::Serialize;
use serde::de::{DeserializeOwned, IgnoredAny};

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
mod contact_patch;
mod gjk;
mod hfield;
mod math;
mod mesh_loader;
mod octree;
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

/// Error of `__new__` for classes Python cannot instantiate: a `RuntimeError`, as the
/// reference raises, that is also the `TypeError` Python raises by default.
fn not_instantiable<T>(py: Python<'_>) -> PyResult<T> {
    let error = py.import("rucoal")?.getattr("_RuntimeTypeError")?;
    Err(PyErr::from_value(error.call1((
        "This class cannot be instantiated from Python",
    ))?))
}

/// Converts a rucoal error into the matching Python exception.
#[expect(clippy::needless_pass_by_value, reason = "used as map_err(py_error)")]
fn py_error(e: rucoal::Error) -> PyErr {
    match e {
        rucoal::Error::Runtime(_) => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// Emits a `DeprecationWarning` for deprecated attributes.
fn deprecated(py: Python<'_>, msg: &std::ffi::CStr) -> PyResult<()> {
    PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), msg, 1)
}

/// Pickle reduction: the class, called without arguments on unpickling, and the
/// `MessagePack` state then passed to `__setstate__`.
type Reduced<'py> = (Bound<'py, PyType>, (), Bound<'py, PyBytes>);

/// Version of the pickle state layout; bump it when a pickled struct changes.
const STATE_VERSION: u32 = 1;

/// `__reduce__` of a class wrapping the serializable `value`.
///
/// The state names the class and the layout version, so a state never loads into a class
/// with the same field layout or into a changed layout.
fn reduce<'py, T: Serialize>(obj: &Bound<'py, PyAny>, value: &T) -> PyResult<Reduced<'py>> {
    let cls = obj.get_type();
    let state = rmp_serde::to_vec(&(cls.name()?.to_str()?, STATE_VERSION, value))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((cls, (), PyBytes::new(obj.py(), &state)))
}

/// Value of `obj`'s class from a pickle state made by [`reduce`].
fn from_state<T: DeserializeOwned>(obj: &Bound<'_, PyAny>, state: &[u8]) -> PyResult<T> {
    let (name, version, _): (String, u32, IgnoredAny) =
        rmp_serde::from_slice(state).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cls = obj.get_type().name()?;
    if name != cls.to_str()? || version != STATE_VERSION {
        return Err(PyValueError::new_err(format!(
            "state of {name} version {version} does not fit {cls} version {STATE_VERSION}"
        )));
    }
    let (_, _, value): (IgnoredAny, IgnoredAny, T) =
        rmp_serde::from_slice(state).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(value)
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
    hfield::register(m)?;
    octree::register(m)?;
    contact_patch::register(m)?;
    Ok(())
}
