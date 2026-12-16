//! Bindings of rucoal's broad phase: the dynamic AABB tree manager and its callbacks.
//!
//! The manager tracks Python `CollisionObject`s by identity and reads their world boxes
//! as last computed by `computeAABB`. The callbacks run in Rust; overriding their methods
//! in a Python subclass does not change what a manager query calls.

use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyEllipsis, PyTuple};
use rucoal::Error;
use rucoal::broadphase::{
    BroadPhaseCollisionManager, BroadPhaseObject, CollisionCallBackBase, CollisionCallBackCollect,
    CollisionData, DistanceCallBackBase, DistanceData, DynamicAABBTreeCollisionManager,
    default_collision_function, default_distance_function,
};
use rucoal::bv::aabb::Aabb;
use rucoal::collision::CollisionObject;

use crate::bv::PyAabb;
use crate::collision::{
    Borrowed, KeepObjects, PyCollisionObject, PyCollisionRequest, PyCollisionResult,
    PyDistanceRequest, PyDistanceResult,
};
use crate::shape::{PyHalfspace, PyPlane};
use crate::{not_instantiable, py_error};

/// A Python `CollisionObject` tracked by a manager, compared by identity.
///
/// Clones share one allocation, so copying a handle does not touch the interpreter.
#[derive(Clone)]
struct Handle(Arc<HandleData>);

struct HandleData {
    obj: Py<PyCollisionObject>,
    /// The object's world box, the one its `getAABB` returns.
    aabb: Py<PyAabb>,
    unbounded: Arc<AtomicBool>,
}

impl Handle {
    fn new(obj: &Bound<'_, PyCollisionObject>) -> Self {
        let o = obj.borrow();
        Self(Arc::new(HandleData {
            obj: obj.clone().unbind(),
            aabb: o.aabb.clone_ref(obj.py()),
            unbounded: Arc::clone(&o.unbounded),
        }))
    }

    fn obj(&self, py: Python<'_>) -> Py<PyCollisionObject> {
        self.0.obj.clone_ref(py)
    }
}

impl PartialEq for Handle {
    fn eq(&self, other: &Self) -> bool {
        self.0.obj.is(&other.0.obj)
    }
}

impl Eq for Handle {}

impl Hash for Handle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::ptr::hash(self.0.obj.as_ptr(), state);
    }
}

impl BroadPhaseObject for Handle {
    type BV = Aabb;

    fn aabb(&self) -> Aabb {
        Python::attach(|py| {
            let aabb = self.0.aabb.bind(py);
            // A guard skips the reference count changes of `borrow`; a failed borrow
            // falls back to `borrow` for its panic.
            PyClassGuard::try_from(aabb).map_or_else(|_| aabb.borrow().0, |guard| guard.0)
        })
    }

    fn is_unbounded(&self) -> bool {
        self.0.unbounded.load(Ordering::Relaxed)
    }

    fn overlap_unbounded(&self, bv: &Aabb) -> bool {
        Python::attach(|py| {
            let o = self.0.obj.bind(py).borrow();
            let g = o.geometry.bind(py);
            if let Ok(h) = g.cast::<PyHalfspace>() {
                return bv.overlap_halfspace(&h.borrow().0.transform(&o.tf));
            }
            if let Ok(p) = g.cast::<PyPlane>() {
                return bv.overlap_plane(&p.borrow().0.transform(&o.tf));
            }
            true
        })
    }
}

/// Runs `f` on the Rust objects of two Python `CollisionObject`s.
fn with_objects<R>(
    py: Python<'_>,
    o1: &Py<PyCollisionObject>,
    o2: &Py<PyCollisionObject>,
    f: impl FnOnce(&CollisionObject<'_>, &CollisionObject<'_>) -> Result<R, Error>,
) -> PyResult<R> {
    let (o1, o2) = (o1.bind(py).borrow(), o2.bind(py).borrow());
    let b1 = Borrowed::new(o1.geometry.bind(py).as_any())?;
    let b2 = Borrowed::new(o2.geometry.bind(py).as_any())?;
    let c1 = CollisionObject::new(b1.as_ref(), o1.tf);
    let c2 = CollisionObject::new(b2.as_ref(), o2.tf);
    f(&c1, &c2).map_err(py_error)
}

/// Defines the Python data class of a default callback: a request, a result and `done`,
/// with the request and result shared with the objects their getters return.
macro_rules! data_class {
    ($py:ident = $rust:ident, $name:literal, $req:ident, $res:ident) => {
        #[doc = concat!("Python `", $name, "`.")]
        #[pyclass(name = $name, module = "rucoal")]
        pub(crate) struct $py {
            request: Py<$req>,
            result: Py<$res>,
            #[pyo3(get, set)]
            done: bool,
        }

        impl $py {
            /// Runs `f` on the data moved into its Rust struct, then moves it back.
            fn with<R>(&mut self, py: Python<'_>, f: impl FnOnce(&mut $rust) -> R) -> R {
                let mut req = self.request.bind(py).borrow_mut();
                let mut res = self.result.bind(py).borrow_mut();
                let mut data = $rust {
                    request: std::mem::take(&mut req.0),
                    result: std::mem::take(&mut res.0),
                    done: self.done,
                };
                let ret = f(&mut data);
                req.0 = data.request;
                res.0 = data.result;
                self.done = data.done;
                ret
            }

            /// Copies the values of `other` into this data.
            fn assign(&mut self, py: Python<'_>, other: &Self) {
                let req = other.request.bind(py).borrow().0.clone();
                let other_res = other.result.bind(py).borrow();
                self.request.bind(py).borrow_mut().0 = req;
                let mut res = self.result.bind(py).borrow_mut();
                res.0 = other_res.0.clone();
                res.copy_objects(py, &other_res);
                self.done = other.done;
            }
        }

        #[pymethods]
        impl $py {
            #[new]
            fn new(py: Python<'_>) -> PyResult<Self> {
                Ok(Self {
                    request: Py::new(py, $req(Default::default()))?,
                    result: Py::new(py, $res::default())?,
                    done: false,
                })
            }

            #[getter]
            fn request(&self, py: Python<'_>) -> Py<$req> {
                self.request.clone_ref(py)
            }

            #[setter]
            fn set_request(&self, py: Python<'_>, v: &Bound<'_, $req>) {
                let value = v.borrow().0.clone();
                self.request.bind(py).borrow_mut().0 = value;
            }

            #[getter]
            fn result(&self, py: Python<'_>) -> Py<$res> {
                self.result.clone_ref(py)
            }

            #[setter]
            fn set_result(&self, py: Python<'_>, v: &Bound<'_, $res>) {
                if v.is(&self.result) {
                    return;
                }
                let value = v.borrow();
                let mut res = self.result.bind(py).borrow_mut();
                res.0 = value.0.clone();
                res.copy_objects(py, &value);
            }

            fn clear(&mut self, py: Python<'_>) {
                self.with(py, $rust::clear);
                self.result.bind(py).borrow_mut().clear_objects();
            }
        }
    };
}

data_class!(
    PyCollisionData = CollisionData,
    "CollisionData",
    PyCollisionRequest,
    PyCollisionResult
);
data_class!(
    PyDistanceData = DistanceData,
    "DistanceData",
    PyDistanceRequest,
    PyDistanceResult
);

fn pure_virtual() -> PyErr {
    PyRuntimeError::new_err("Pure virtual function called")
}

/// Python `CollisionCallBackBase`: handles the candidate pairs of a collision query.
#[pyclass(name = "CollisionCallBackBase", module = "rucoal", subclass)]
pub(crate) struct PyCollisionCallBackBase;

#[pymethods]
impl PyCollisionCallBackBase {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        not_instantiable(py)
    }

    fn init(_slf: &Bound<'_, Self>) -> PyResult<()> {
        Err(pure_virtual())
    }

    #[pyo3(signature = (*_args))]
    fn collide(_slf: &Bound<'_, Self>, _args: &Bound<'_, PyTuple>) -> PyResult<bool> {
        Err(pure_virtual())
    }

    fn __call__(
        slf: &Bound<'_, Self>,
        o1: &Bound<'_, PyCollisionObject>,
        o2: &Bound<'_, PyCollisionObject>,
    ) -> PyResult<bool> {
        slf.call_method1("collide", (o1, o2))?.extract()
    }
}

/// Python `DistanceCallBackBase`: handles the candidate pairs of a distance query.
#[pyclass(name = "DistanceCallBackBase", module = "rucoal", subclass)]
pub(crate) struct PyDistanceCallBackBase;

#[pymethods]
impl PyDistanceCallBackBase {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        not_instantiable(py)
    }

    fn init(_slf: &Bound<'_, Self>) -> PyResult<()> {
        Err(pure_virtual())
    }

    #[pyo3(signature = (*_args))]
    fn distance(_slf: &Bound<'_, Self>, _args: &Bound<'_, PyTuple>) -> PyResult<bool> {
        Err(pure_virtual())
    }

    fn __call__(
        slf: &Bound<'_, Self>,
        o1: &Bound<'_, PyCollisionObject>,
        o2: &Bound<'_, PyCollisionObject>,
        dist: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        slf.call_method1("distance", (o1, o2, dist))?.extract()
    }
}

/// Python `CollisionCallBackDefault`: runs the collision query on each pair into `data`.
#[pyclass(name = "CollisionCallBackDefault", module = "rucoal", extends = PyCollisionCallBackBase, subclass)]
pub(crate) struct PyCollisionCallBackDefault {
    data: Py<PyCollisionData>,
}

impl PyCollisionCallBackDefault {
    fn run(
        &self,
        py: Python<'_>,
        o1: &Py<PyCollisionObject>,
        o2: &Py<PyCollisionObject>,
    ) -> PyResult<bool> {
        let mut data = self.data.bind(py).borrow_mut();
        let result = data.result.clone_ref(py);
        let before = result.bind(py).borrow().num_contacts_before();
        let mut ids = None;
        let ret = data.with(py, |data| {
            with_objects(py, o1, o2, |a, b| {
                ids = Some((
                    a.collision_geometry().geometry.id(),
                    b.collision_geometry().geometry.id(),
                ));
                default_collision_function(a, b, data)
            })
        });
        if let Some((id1, id2)) = ids {
            let (o1, o2) = (o1.bind(py).borrow(), o2.bind(py).borrow());
            result.bind(py).borrow_mut().keep_objects(
                before,
                [
                    (id1, o1.geometry.bind(py).as_any()),
                    (id2, o2.geometry.bind(py).as_any()),
                ],
            );
        }
        ret
    }
}

#[pymethods]
impl PyCollisionCallBackDefault {
    #[new]
    fn new(py: Python<'_>) -> PyResult<PyClassInitializer<Self>> {
        let data = Py::new(py, PyCollisionData::new(py)?)?;
        Ok(PyClassInitializer::from(PyCollisionCallBackBase).add_subclass(Self { data }))
    }

    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyCollisionData> {
        self.data.clone_ref(py)
    }

    #[setter]
    fn set_data(&self, py: Python<'_>, v: &Bound<'_, PyCollisionData>) {
        if !v.is(&self.data) {
            self.data.bind(py).borrow_mut().assign(py, &v.borrow());
        }
    }

    fn init(&self, py: Python<'_>) {
        self.data.bind(py).borrow_mut().clear(py);
    }

    fn collide(
        &self,
        py: Python<'_>,
        o1: &Bound<'_, PyCollisionObject>,
        o2: &Bound<'_, PyCollisionObject>,
    ) -> PyResult<bool> {
        self.run(py, o1.as_unbound(), o2.as_unbound())
    }
}

/// Python `DistanceCallBackDefault`: runs the distance query on each pair into `data`.
#[pyclass(name = "DistanceCallBackDefault", module = "rucoal", extends = PyDistanceCallBackBase, subclass)]
pub(crate) struct PyDistanceCallBackDefault {
    data: Py<PyDistanceData>,
}

impl PyDistanceCallBackDefault {
    fn run(
        &self,
        py: Python<'_>,
        o1: &Py<PyCollisionObject>,
        o2: &Py<PyCollisionObject>,
        dist: &mut f64,
    ) -> PyResult<bool> {
        self.data.bind(py).borrow_mut().with(py, |data| {
            with_objects(py, o1, o2, |a, b| {
                default_distance_function(a, b, data, dist)
            })
        })
    }
}

#[pymethods]
impl PyDistanceCallBackDefault {
    #[new]
    fn new(py: Python<'_>) -> PyResult<PyClassInitializer<Self>> {
        let data = Py::new(py, PyDistanceData::new(py)?)?;
        Ok(PyClassInitializer::from(PyDistanceCallBackBase).add_subclass(Self { data }))
    }

    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyDistanceData> {
        self.data.clone_ref(py)
    }

    #[setter]
    fn set_data(&self, py: Python<'_>, v: &Bound<'_, PyDistanceData>) {
        if !v.is(&self.data) {
            self.data.bind(py).borrow_mut().assign(py, &v.borrow());
        }
    }

    fn init(&self, py: Python<'_>) {
        self.data.bind(py).borrow_mut().clear(py);
    }

    /// Writes the pruning bound into the one-element float array `dist` in place.
    fn distance(
        &self,
        py: Python<'_>,
        o1: &Bound<'_, PyCollisionObject>,
        o2: &Bound<'_, PyCollisionObject>,
        dist: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        // An integer array would silently truncate the bound.
        if dist
            .getattr("dtype")?
            .getattr("kind")?
            .extract::<String>()?
            != "f"
        {
            return Err(PyTypeError::new_err(
                "dist must be a one-element float array",
            ));
        }
        let mut d: f64 = dist.call_method0("item")?.extract()?;
        let stop = self.run(py, o1.as_unbound(), o2.as_unbound(), &mut d)?;
        dist.set_item(PyEllipsis::get(py), d)?;
        Ok(stop)
    }
}

/// Python `CollisionCallBackCollect`: collects the candidate pairs.
#[pyclass(name = "CollisionCallBackCollect", module = "rucoal", extends = PyCollisionCallBackBase, subclass)]
pub(crate) struct PyCollisionCallBackCollect(CollisionCallBackCollect<Handle>);

#[pymethods]
impl PyCollisionCallBackCollect {
    #[new]
    fn new(max_size: usize) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyCollisionCallBackBase)
            .add_subclass(Self(CollisionCallBackCollect::new(max_size)))
    }

    fn init(&mut self) {
        self.0.init();
    }

    fn collide(
        &mut self,
        o1: &Bound<'_, PyCollisionObject>,
        o2: &Bound<'_, PyCollisionObject>,
    ) -> bool {
        self.0.collide(&Handle::new(o1), &Handle::new(o2))
    }

    #[pyo3(name = "numCollisionPairs")]
    fn num_collision_pairs(&self) -> usize {
        self.0.num_collision_pairs()
    }

    #[pyo3(name = "getCollisionPairs")]
    fn get_collision_pairs(
        &self,
        py: Python<'_>,
    ) -> Vec<(Py<PyCollisionObject>, Py<PyCollisionObject>)> {
        self.0
            .get_collision_pairs()
            .iter()
            .map(|(a, b)| (a.obj(py), b.obj(py)))
            .collect()
    }

    /// `exist(o1, o2)` or `exist((o1, o2))`: whether the pair was collected in this order.
    #[pyo3(signature = (*args))]
    fn exist(&self, args: &Bound<'_, PyTuple>) -> PyResult<bool> {
        let (o1, o2): (Bound<'_, PyCollisionObject>, Bound<'_, PyCollisionObject>) =
            match args.len() {
                1 => args.get_item(0)?.extract()?,
                2 => args.extract()?,
                n => {
                    return Err(PyTypeError::new_err(format!(
                        "no exist overload takes {n} arguments"
                    )));
                }
            };
        Ok(self.0.exist(&Handle::new(&o1), &Handle::new(&o2)))
    }
}

/// A Python collision callback a manager query drives.
enum CollisionTarget<'py> {
    Default(PyRef<'py, PyCollisionCallBackDefault>),
    Collect(PyRefMut<'py, PyCollisionCallBackCollect>),
}

/// Rust callback around a Python one; an error stops the query and is kept in `err`.
struct CollisionAdapter<'py> {
    py: Python<'py>,
    target: CollisionTarget<'py>,
    err: Option<PyErr>,
}

impl CollisionCallBackBase<Handle> for CollisionAdapter<'_> {
    fn init(&mut self) {
        match &mut self.target {
            CollisionTarget::Default(cb) => cb.init(self.py),
            CollisionTarget::Collect(cb) => cb.0.init(),
        }
    }

    fn collide(&mut self, o1: &Handle, o2: &Handle) -> bool {
        if self.err.is_some() {
            return true;
        }
        match &mut self.target {
            CollisionTarget::Default(cb) => {
                cb.run(self.py, &o1.0.obj, &o2.0.obj).unwrap_or_else(|e| {
                    self.err = Some(e);
                    true
                })
            }
            CollisionTarget::Collect(cb) => cb.0.collide(o1, o2),
        }
    }
}

/// Runs a manager collision query with the Python callback `cb`.
fn run_collision(
    cb: &Bound<'_, PyAny>,
    query: impl FnOnce(&mut dyn CollisionCallBackBase<Handle>),
) -> PyResult<()> {
    let target = if let Ok(d) = cb.cast::<PyCollisionCallBackDefault>() {
        CollisionTarget::Default(d.try_borrow()?)
    } else if let Ok(c) = cb.cast::<PyCollisionCallBackCollect>() {
        CollisionTarget::Collect(c.try_borrow_mut()?)
    } else {
        return Err(PyTypeError::new_err(format!(
            "unsupported collision callback {}",
            cb.get_type().name()?
        )));
    };
    let mut adapter = CollisionAdapter {
        py: cb.py(),
        target,
        err: None,
    };
    query(&mut adapter);
    adapter.err.map_or(Ok(()), Err)
}

/// Rust callback around a Python one; an error stops the query and is kept in `err`.
struct DistanceAdapter<'py> {
    py: Python<'py>,
    target: PyRef<'py, PyDistanceCallBackDefault>,
    err: Option<PyErr>,
}

impl DistanceCallBackBase<Handle> for DistanceAdapter<'_> {
    fn init(&mut self) {
        self.target.init(self.py);
    }

    fn distance(&mut self, o1: &Handle, o2: &Handle, dist: &mut f64) -> bool {
        if self.err.is_some() {
            return true;
        }
        self.target
            .run(self.py, &o1.0.obj, &o2.0.obj, dist)
            .unwrap_or_else(|e| {
                self.err = Some(e);
                true
            })
    }
}

/// Runs a manager distance query with the Python callback `cb`.
fn run_distance(
    cb: &Bound<'_, PyAny>,
    query: impl FnOnce(&mut dyn DistanceCallBackBase<Handle>),
) -> PyResult<()> {
    let Ok(target) = cb.cast::<PyDistanceCallBackDefault>() else {
        return Err(PyTypeError::new_err(format!(
            "unsupported distance callback {}",
            cb.get_type().name()?
        )));
    };
    let mut adapter = DistanceAdapter {
        py: cb.py(),
        target: target.try_borrow()?,
        err: None,
    };
    query(&mut adapter);
    adapter.err.map_or(Ok(()), Err)
}

type Manager = DynamicAABBTreeCollisionManager<Handle>;

/// What a two-argument query runs against: one object or another manager.
enum QueryWith<'py> {
    Object(Handle),
    Manager(PyRef<'py, PyBroadPhaseCollisionManager>),
}

/// Splits the arguments `(callback)` or `(object or manager, callback)` of a query.
fn query_args<'py>(
    name: &str,
    args: &Bound<'py, PyTuple>,
) -> PyResult<(Option<QueryWith<'py>>, Bound<'py, PyAny>)> {
    match args.len() {
        1 => Ok((None, args.get_item(0)?)),
        2 => {
            let first = args.get_item(0)?;
            let with = if let Ok(o) = first.cast::<PyCollisionObject>() {
                QueryWith::Object(Handle::new(o))
            } else {
                QueryWith::Manager(first.cast::<PyBroadPhaseCollisionManager>()?.try_borrow()?)
            };
            Ok((Some(with), args.get_item(1)?))
        }
        n => Err(PyTypeError::new_err(format!(
            "no {name} overload takes {n} arguments"
        ))),
    }
}

/// Python `BroadPhaseCollisionManager`: the manager interface. It holds the dynamic
/// AABB tree, the only manager there is.
#[pyclass(name = "BroadPhaseCollisionManager", module = "rucoal", subclass)]
pub(crate) struct PyBroadPhaseCollisionManager(Manager);

#[pymethods]
impl PyBroadPhaseCollisionManager {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        not_instantiable(py)
    }

    #[pyo3(name = "registerObjects")]
    fn register_objects(&mut self, other_objs: Vec<Bound<'_, PyCollisionObject>>) {
        let objs: Vec<Handle> = other_objs.into_iter().map(|o| Handle::new(&o)).collect();
        self.0.register_objects(&objs);
    }

    #[pyo3(name = "registerObject")]
    fn register_object(&mut self, obj: &Bound<'_, PyCollisionObject>) {
        self.0.register_object(Handle::new(obj));
    }

    #[pyo3(name = "unregisterObject")]
    fn unregister_object(&mut self, obj: &Bound<'_, PyCollisionObject>) {
        self.0.unregister_object(&Handle::new(obj));
    }

    /// `update()`, `update(obj)` or `update(objs)`: reads the objects' boxes again.
    #[pyo3(signature = (*args))]
    fn update(&mut self, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let ret = match args.len() {
            0 => self.0.update(),
            1 => {
                let arg = args.get_item(0)?;
                if let Ok(o) = arg.cast::<PyCollisionObject>() {
                    self.0.update_object(&Handle::new(o))
                } else {
                    let objs: Vec<Bound<'_, PyCollisionObject>> = arg.extract()?;
                    let objs: Vec<Handle> = objs.iter().map(Handle::new).collect();
                    self.0.update_objects(&objs)
                }
            }
            n => {
                return Err(PyTypeError::new_err(format!(
                    "no update overload takes {n} arguments"
                )));
            }
        };
        ret.map_err(py_error)
    }

    fn setup(&mut self) {
        self.0.setup();
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    fn empty(&self) -> bool {
        self.0.empty()
    }

    fn size(&self) -> usize {
        self.0.size()
    }

    #[pyo3(name = "getObjects")]
    fn get_objects(&self, py: Python<'_>) -> Vec<Py<PyCollisionObject>> {
        self.0.get_objects().iter().map(|h| h.obj(py)).collect()
    }

    /// `collide(callback)`, `collide(obj, callback)` or `collide(other_manager, callback)`.
    #[pyo3(signature = (*args))]
    fn collide(&self, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let (with, cb) = query_args("collide", args)?;
        run_collision(&cb, |cb| match &with {
            None => self.0.collide(cb),
            Some(QueryWith::Object(o)) => self.0.collide_object(o, cb),
            Some(QueryWith::Manager(m)) => self.0.collide_manager(&m.0, cb),
        })
    }

    /// `distance(callback)`, `distance(obj, callback)` or `distance(other_manager, callback)`.
    #[pyo3(signature = (*args))]
    fn distance(&self, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let (with, cb) = query_args("distance", args)?;
        run_distance(&cb, |cb| match &with {
            None => self.0.distance(cb),
            Some(QueryWith::Object(o)) => self.0.distance_object(o, cb),
            Some(QueryWith::Manager(m)) => self.0.distance_manager(&m.0, cb),
        })
    }
}

/// Python `DynamicAABBTreeCollisionManager`.
#[pyclass(name = "DynamicAABBTreeCollisionManager", module = "rucoal", extends = PyBroadPhaseCollisionManager)]
pub(crate) struct PyDynamicAabbTreeCollisionManager;

#[pymethods]
impl PyDynamicAabbTreeCollisionManager {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyBroadPhaseCollisionManager(Manager::new())).add_subclass(Self)
    }
}

/// Adds the broad phase manager and callback classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCollisionCallBackBase>()?;
    m.add_class::<PyDistanceCallBackBase>()?;
    m.add_class::<PyCollisionCallBackDefault>()?;
    m.add_class::<PyDistanceCallBackDefault>()?;
    m.add_class::<PyCollisionCallBackCollect>()?;
    m.add_class::<PyCollisionData>()?;
    m.add_class::<PyDistanceData>()?;
    m.add_class::<PyBroadPhaseCollisionManager>()?;
    m.add_class::<PyDynamicAabbTreeCollisionManager>()?;
    Ok(())
}
