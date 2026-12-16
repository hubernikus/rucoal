//! Python bindings of rucoal, imported as `rucoal._rucoal`.
//!
//! One file per area, each with a `register` function called from the module init below.
//! Classes and methods keep the reference Python API names for API compatibility.

use pyo3::PyClass;
use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyTuple, PyType};
use serde::Serialize;
use serde::de::{DeserializeOwned, IgnoredAny};

/// Defines a Python enum mirroring a rucoal enum, with conversions both ways.
macro_rules! py_enum {
    ($py:ident = $rust:ident, $name:literal { $($variant:ident = $pyname:literal),* $(,)? }) => {
        #[pyclass(name = $name, module = "rucoal", frozen, from_py_object)]
        #[derive(Clone, Copy, PartialEq, Eq)]
        // Variant names are kept for API compatibility and may share a postfix.
        #[allow(clippy::enum_variant_names)]
        pub(crate) enum $py {
            $(
                #[pyo3(name = $pyname)]
                $variant,
            )*
        }

        impl $py {
            const fn value(self) -> i32 {
                self as i32
            }

            const fn name_of(self) -> Option<&'static str> {
                match self {
                    $(Self::$variant => Some($pyname),)*
                }
            }
        }

        int_enum_methods!($py, $name {
            /// The member with integer `value`; an enum holds only its named values.
            #[new]
            #[pyo3(signature = (value = 0))]
            fn new(value: i64) -> PyResult<Self> {
                [$(Self::$variant),*]
                    .into_iter()
                    .find(|v| i64::from(v.value()) == value)
                    .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("{value} is not a valid {}", $name)))
            }
        });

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

/// Python methods that make an enum act as the integer it stands for, as the reference's
/// enums are `int`s: operators give plain integers, comparisons and hashes are the integer's.
///
/// `$py`, named `$name` in Python, needs `value(self) -> i32` and `name_of(self) -> Option<&'static str>`;
/// `$extra` holds further methods of the same `#[pymethods]` block.
macro_rules! int_enum_methods {
    ($py:ident, $name:literal { $($extra:tt)* }) => {
        int_enum_methods!(@impl $py, $name { $($extra)* } [
            (__add__, __radd__, add),
            (__sub__, __rsub__, sub),
            (__mul__, __rmul__, mul),
            (__truediv__, __rtruediv__, div),
            (__floordiv__, __rfloordiv__, floor_div),
            (__mod__, __rmod__, rem),
            (__divmod__, __rdivmod__, divmod),
            (__lshift__, __rlshift__, lshift),
            (__rshift__, __rrshift__, rshift),
            (__and__, __rand__, bitand),
            (__xor__, __rxor__, bitxor),
            (__or__, __ror__, bitor),
        ]);
    };
    (@impl $py:ident, $name:literal { $($extra:tt)* } [$(($op:ident, $rop:ident, $method:ident)),* $(,)?]) => {
        #[pymethods]
        impl $py {
            $($extra)*

            #[getter]
            fn name(&self) -> PyResult<&'static str> {
                self.name_of().ok_or_else(|| {
                    pyo3::exceptions::PyAttributeError::new_err(format!("{} has no name", self.value()))
                })
            }

            fn __repr__(&self) -> String {
                match self.name_of() {
                    Some(name) => format!("rucoal.{}.{name}", $name),
                    None => format!("rucoal.{}({})", $name, self.value()),
                }
            }

            fn __str__(&self) -> String {
                self.name_of().map_or_else(|| self.__repr__(), str::to_owned)
            }

            /// The name for an empty spec, as `str`; the integer formatted otherwise.
            fn __format__(&self, py: Python<'_>, spec: &str) -> PyResult<String> {
                if spec.is_empty() {
                    return Ok(self.__str__());
                }
                self.int(py).call_method1("__format__", (spec,))?.extract()
            }

            fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
                self.int(py).hash()
            }

            fn __richcmp__<'py>(
                &self,
                other: &Bound<'py, PyAny>,
                op: pyo3::basic::CompareOp,
            ) -> PyResult<Bound<'py, PyAny>> {
                self.int(other.py()).rich_compare(other, op)
            }

            const fn __bool__(&self) -> bool {
                self.value() != 0
            }

            const fn __int__(&self) -> i32 {
                self.value()
            }

            const fn __index__(&self) -> i32 {
                self.value()
            }

            const fn __trunc__(&self) -> i32 {
                self.value()
            }

            #[pyo3(signature = (ndigits = None))]
            fn __round__<'py>(
                &self,
                py: Python<'py>,
                ndigits: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                match ndigits {
                    Some(n) => self.int(py).call_method1("__round__", (n,)),
                    None => self.int(py).call_method0("__round__"),
                }
            }

            fn __float__(&self) -> f64 {
                f64::from(self.value())
            }

            fn __neg__(&self) -> i64 {
                -i64::from(self.value())
            }

            const fn __pos__(&self) -> i32 {
                self.value()
            }

            fn __abs__(&self) -> i64 {
                i64::from(self.value()).abs()
            }

            const fn __invert__(&self) -> i32 {
                !self.value()
            }

            fn __pow__<'py>(
                &self,
                other: &Bound<'py, PyAny>,
                modulo: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                self.int(other.py()).pow(other, modulo)
            }

            fn __rpow__<'py>(
                &self,
                other: &Bound<'py, PyAny>,
                modulo: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                other.pow(self.int(other.py()), modulo)
            }

            $(
                fn $op<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
                    self.int(other.py()).$method(other)
                }

                fn $rop<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
                    other.$method(self.int(other.py()))
                }
            )*
        }

        impl $py {
            fn int<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyInt> {
                pyo3::types::PyInt::new(py, self.value())
            }
        }
    };
}

/// A bool argument that also takes integers, this package's enums and `None`, as the
/// reference's bool arguments do; other types, numpy scalars included, raise `TypeError`.
#[derive(Clone, Copy)]
struct IntBool(bool);

impl FromPyObject<'_, '_> for IntBool {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            return Ok(Self(false));
        }
        let ty = obj.get_type();
        let is_enum = ty.module()? == "rucoal" && ty.hasattr("__int__")?;
        if obj.is_instance_of::<PyInt>() || is_enum {
            return Ok(Self(obj.is_truthy()?));
        }
        Err(PyTypeError::new_err(format!(
            "expected bool, int or None, got {}",
            ty.name()?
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
