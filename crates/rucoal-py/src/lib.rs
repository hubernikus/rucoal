//! Python bindings of rucoal, imported as `rucoal._rucoal`.
//!
//! One file per area, each with a `register` function called from the module init below.
//! Classes and methods keep the reference Python API names for API compatibility.

use pyo3::PyClass;
use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyInt, PyTuple, PyType};
use serde::Serialize;
use serde::de::{DeserializeOwned, IgnoredAny};

/// A Rust enum exposed to Python as an `enum.IntEnum` subclass, which the `rucoal`
/// package builds from [`IntEnum::MEMBERS`] at import, so members are true `int`s.
pub(crate) trait IntEnum: Sized {
    /// The Python class name.
    const NAME: &'static str;
    /// The named members with their values.
    const MEMBERS: &'static [(&'static str, i32)];
    /// Whether every integer is a value, named or not, as for a bit set.
    const FLAG: bool = false;

    fn value(&self) -> i32;

    fn from_value(value: i32) -> Option<Self>;
}

/// The specs [`add_enum`] adds, by class name; the package replaces each with its class.
static ENUMS: PyOnceLock<Py<PyDict>> = PyOnceLock::new();

fn enums(py: Python<'_>) -> &Bound<'_, PyDict> {
    ENUMS.get_or_init(py, || PyDict::new(py).unbind()).bind(py)
}

/// Adds the spec `(members, flag)` of `T` to the module's `_ENUMS`.
fn add_enum<T: IntEnum>(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let enums = enums(m.py());
    enums.set_item(T::NAME, (T::MEMBERS.to_vec(), T::FLAG))?;
    m.add("_ENUMS", enums)
}

/// The Python class of an [`IntEnum`] and its named members, looked up once.
pub(crate) struct EnumClass {
    class: Py<PyType>,
    members: Vec<(i32, Py<PyAny>)>,
}

/// The class of `T`, cached in `cache` once the package has built it.
fn enum_class<'a, T: IntEnum>(
    py: Python<'_>,
    cache: &'a PyOnceLock<EnumClass>,
) -> PyResult<&'a EnumClass> {
    cache.get_or_try_init(py, || {
        let class = enums(py)
            .as_any()
            .get_item(T::NAME)?
            .cast_into::<PyType>()?;
        let members = T::MEMBERS
            .iter()
            .map(|&(name, value)| Ok((value, class.getattr(name)?.unbind())))
            .collect::<PyResult<_>>()?;
        Ok(EnumClass {
            class: class.unbind(),
            members,
        })
    })
}

/// The Python member of `v`.
fn enum_to_py<'py, T: IntEnum>(
    py: Python<'py>,
    v: &T,
    cache: &PyOnceLock<EnumClass>,
) -> PyResult<Bound<'py, PyAny>> {
    let class = enum_class::<T>(py, cache)?;
    let value = v.value();
    match class.members.iter().find(|m| m.0 == value) {
        Some((_, member)) => Ok(member.bind(py).clone()),
        None => class.class.bind(py).call1((value,)),
    }
}

/// The value of a member of `T`'s class; other objects, plain integers too, raise
/// `TypeError`, as they do in the reference.
fn enum_from_py<T: IntEnum>(
    obj: Borrowed<'_, '_, PyAny>,
    cache: &PyOnceLock<EnumClass>,
) -> PyResult<T> {
    if !obj.is_instance(enum_class::<T>(obj.py(), cache)?.class.bind(obj.py()))? {
        return Err(PyTypeError::new_err(format!(
            "expected {}, got {}",
            T::NAME,
            obj.get_type().name()?
        )));
    }
    let value: i32 = obj.extract()?;
    T::from_value(value)
        .ok_or_else(|| PyValueError::new_err(format!("{value} is not a valid {}", T::NAME)))
}

/// Converts `$py`, an [`IntEnum`], from and to its Python class's members.
macro_rules! int_enum_conversions {
    ($py:ty) => {
        impl $py {
            /// The Python class, looked up on first use.
            fn class_cache() -> &'static pyo3::sync::PyOnceLock<$crate::EnumClass> {
                static CLASS: pyo3::sync::PyOnceLock<$crate::EnumClass> =
                    pyo3::sync::PyOnceLock::new();
                &CLASS
            }
        }

        impl pyo3::FromPyObject<'_, '_> for $py {
            type Error = pyo3::PyErr;

            fn extract(obj: pyo3::Borrowed<'_, '_, pyo3::PyAny>) -> pyo3::PyResult<Self> {
                $crate::enum_from_py(obj, Self::class_cache())
            }
        }

        impl<'py> pyo3::IntoPyObject<'py> for $py {
            type Target = pyo3::PyAny;
            type Output = pyo3::Bound<'py, pyo3::PyAny>;
            type Error = pyo3::PyErr;

            fn into_pyobject(self, py: pyo3::Python<'py>) -> pyo3::PyResult<Self::Output> {
                $crate::enum_to_py(py, &self, Self::class_cache())
            }
        }
    };
}

/// Defines a Python enum mirroring a rucoal enum, with conversions both ways.
macro_rules! py_enum {
    ($py:ident = $rust:ident, $name:literal { $($variant:ident = $pyname:literal),* $(,)? }) => {
        #[derive(Clone, Copy, PartialEq, Eq)]
        // Variant names are kept for API compatibility and may share a postfix.
        #[allow(clippy::enum_variant_names)]
        pub(crate) enum $py {
            $($variant,)*
        }

        impl $crate::IntEnum for $py {
            const NAME: &'static str = $name;
            const MEMBERS: &'static [(&'static str, i32)] = &[$(($pyname, Self::$variant as i32)),*];

            fn value(&self) -> i32 {
                *self as i32
            }

            fn from_value(value: i32) -> Option<Self> {
                [$(Self::$variant),*].into_iter().find(|v| *v as i32 == value)
            }
        }

        int_enum_conversions!($py);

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

/// A bool argument that also takes integers, this package's enums (which are integers) and
/// `None`, as the reference's bool arguments do; other types, numpy scalars included, raise
/// `TypeError`.
#[derive(Clone, Copy)]
struct IntBool(bool);

impl FromPyObject<'_, '_> for IntBool {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            return Ok(Self(false));
        }
        if obj.is_instance_of::<PyInt>() {
            return Ok(Self(obj.is_truthy()?));
        }
        Err(PyTypeError::new_err(format!(
            "expected bool, int or None, got {}",
            obj.get_type().name()?
        )))
    }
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
///
/// It needs the interpreter lock: `AABB` relies on it to update its six values together.
/// A free-threaded interpreter turns the lock back on when it imports the module.
#[pymodule(gil_used = true)]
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
