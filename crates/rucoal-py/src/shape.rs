//! Bindings of `rucoal::shape`.

use std::sync::Arc;

use pyo3::PyClass;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::collision::{CollisionGeometry, NodeType, ObjectType};
use rucoal::math::{Triangle, Vec3s};
use rucoal::shape::convex::Convex;
use rucoal::shape::geometric_shapes_utility::MassProperties;
use rucoal::shape::{
    Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Shape, Sphere, TriangleP,
};

use crate::bv::PyAabb;
use crate::collision::Geometry;
use crate::math::{PyTriangle, list3, rows3, vec3};
use crate::{
    Reduced, copy_arg, deprecated, from_state, no_overload, not_instantiable, py_error, reduce,
};

py_enum!(PyObjectType = ObjectType, "OBJECT_TYPE" {
    Unknown = "OT_UNKNOWN",
    Bvh = "OT_BVH",
    Geom = "OT_GEOM",
    Octree = "OT_OCTREE",
    HField = "OT_HFIELD",
});

py_enum!(PyNodeType = NodeType, "NODE_TYPE" {
    BvUnknown = "BV_UNKNOWN",
    BvAabb = "BV_AABB",
    BvObb = "BV_OBB",
    BvRss = "BV_RSS",
    BvKios = "BV_kIOS",
    BvObbrss = "BV_OBBRSS",
    BvKdop16 = "BV_KDOP16",
    BvKdop18 = "BV_KDOP18",
    BvKdop24 = "BV_KDOP24",
    GeomBox = "GEOM_BOX",
    GeomSphere = "GEOM_SPHERE",
    GeomCapsule = "GEOM_CAPSULE",
    GeomCone = "GEOM_CONE",
    GeomCylinder = "GEOM_CYLINDER",
    GeomConvex = "GEOM_CONVEX",
    GeomPlane = "GEOM_PLANE",
    GeomHalfspace = "GEOM_HALFSPACE",
    GeomTriangle = "GEOM_TRIANGLE",
    GeomOctree = "GEOM_OCTREE",
    GeomEllipsoid = "GEOM_ELLIPSOID",
    HfAabb = "HF_AABB",
    HfObbrss = "HF_OBBRSS",
});

/// Python `CollisionGeometry`, base of every geometry class; not constructible.
///
/// Meshes keep their local box in their model, so `BVHModelBase` overrides the box attributes.
#[pyclass(name = "CollisionGeometry", module = "rucoal", subclass)]
#[derive(Default)]
pub(crate) struct PyCollisionGeometry(pub(crate) CollisionGeometry);

#[pymethods]
impl PyCollisionGeometry {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        not_instantiable(py)
    }

    #[pyo3(name = "computeLocalAABB")]
    fn compute_local_aabb(slf: &Bound<'_, Self>) -> PyResult<()> {
        // The shape borrow covers the whole object, so update a copy.
        let mut data = slf.borrow().0;
        let geometry = Geometry::new(slf.as_any())?;
        let shape = geometry
            .shape_ref()
            .ok_or_else(|| PyTypeError::new_err("computeLocalAABB needs a shape"))?;
        data.compute_local_aabb(shape).map_err(py_error)?;
        drop(geometry);
        slf.borrow_mut().0 = data;
        Ok(())
    }

    #[getter]
    fn aabb_local(&self) -> PyAabb {
        self.0.aabb_local.into()
    }

    #[setter]
    fn set_aabb_local(&mut self, aabb: &Bound<'_, PyAabb>) {
        self.0.aabb_local = aabb.get().get();
    }

    #[getter]
    fn aabb_center(&self) -> [f64; 3] {
        list3(&self.0.aabb_center)
    }

    #[setter]
    fn set_aabb_center(&mut self, c: [f64; 3]) {
        self.0.aabb_center = vec3(c);
    }

    #[getter]
    fn aabb_radius(&self) -> f64 {
        self.0.aabb_radius
    }

    #[setter]
    fn set_aabb_radius(&mut self, r: f64) {
        self.0.aabb_radius = r;
    }

    #[getter]
    fn cost_density(&self) -> f64 {
        self.0.cost_density
    }

    #[setter]
    fn set_cost_density(&mut self, v: f64) {
        self.0.cost_density = v;
    }

    #[getter]
    fn threshold_occupied(&self) -> f64 {
        self.0.threshold_occupied
    }

    #[setter]
    fn set_threshold_occupied(&mut self, v: f64) {
        self.0.threshold_occupied = v;
    }

    #[getter]
    fn threshold_free(&self) -> f64 {
        self.0.threshold_free
    }

    #[setter]
    fn set_threshold_free(&mut self, v: f64) {
        self.0.threshold_free = v;
    }

    #[pyo3(name = "isOccupied")]
    fn is_occupied(&self) -> bool {
        self.0.is_occupied()
    }

    #[pyo3(name = "isFree")]
    fn is_free(&self) -> bool {
        self.0.is_free()
    }

    #[pyo3(name = "isUncertain")]
    fn is_uncertain(&self) -> bool {
        self.0.is_uncertain()
    }
}

/// Python `ShapeBase`, base of every shape class; not constructible.
#[pyclass(name = "ShapeBase", module = "rucoal", extends = PyCollisionGeometry, subclass)]
pub(crate) struct PyShapeBase;

#[pymethods]
impl PyShapeBase {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        not_instantiable(py)
    }
}

/// Initializer of a shape class with its `ShapeBase` and `CollisionGeometry` bases.
pub(crate) fn shape_init<T: PyClass<BaseType = PyShapeBase>>(shape: T) -> PyClassInitializer<T> {
    PyClassInitializer::from(PyCollisionGeometry::default())
        .add_subclass(PyShapeBase)
        .add_subclass(shape)
}

/// Defines a Python shape class extending `ShapeBase`, with the reference's `ShapeBase` methods,
/// the mass properties every shape has, the copy constructor, the constructor overloads in `new` and `methods`.
/// `PyConvexBase` and `PyConvex` repeat these methods by hand; add new ones there too.
macro_rules! shape_class {
    ($py:ident = $rust:ident, $name:literal, new($args:ident) $new:block, { $($methods:tt)* }) => {
        #[pyclass(name = $name, module = "rucoal", extends = PyShapeBase, eq)]
        #[derive(Clone, PartialEq)]
        pub(crate) struct $py(pub(crate) $rust);

        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = (*args))]
            fn new($args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
                let shape = match copy_arg::<Self>($args)? {
                    Some(copy) => copy,
                    None => Self($new),
                };
                Ok(shape_init(shape))
            }

            #[pyo3(name = "getSweptSphereRadius")]
            fn get_swept_sphere_radius(&self) -> f64 {
                self.0.base.swept_sphere_radius()
            }

            #[pyo3(name = "setSweptSphereRadius")]
            fn set_swept_sphere_radius(&mut self, radius: f64) -> PyResult<()> {
                self.0.base.set_swept_sphere_radius(radius).map_err(py_error)
            }

            #[pyo3(name = "getNodeType")]
            fn get_node_type(&self) -> PyNodeType {
                self.0.node_type().into()
            }

            #[pyo3(name = "getObjectType")]
            fn get_object_type(&self) -> PyObjectType {
                self.0.object_type().into()
            }

            #[pyo3(name = "clone")]
            fn py_clone<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
                Bound::new(py, shape_init(self.clone()))
            }

            #[pyo3(name = "computeVolume")]
            fn compute_volume(&self) -> f64 {
                self.0.compute_volume()
            }

            #[pyo3(name = "computeCOM")]
            fn compute_com(&self) -> [f64; 3] {
                list3(&self.0.compute_com())
            }

            #[pyo3(name = "computeMomentofInertia")]
            fn compute_moment_of_inertia(&self) -> [[f64; 3]; 3] {
                rows3(&self.0.compute_moment_of_inertia())
            }

            #[pyo3(name = "computeMomentofInertiaRelatedToCOM")]
            fn compute_moment_of_inertia_related_to_com(&self) -> [[f64; 3]; 3] {
                rows3(&self.0.compute_moment_of_inertia_related_to_com())
            }

            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
                reduce(slf.as_any(), &slf.borrow().0)
            }

            fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
                slf.borrow_mut().0 = from_state(slf.as_any(), state)?;
                Ok(())
            }

            $($methods)*
        }
    };
}

shape_class!(PyTriangleP = TriangleP, "TriangleP", new(args) {
    match args.len() {
        0 => TriangleP::default(),
        3 => TriangleP::new(
            vec3(args.get_item(0)?.extract()?),
            vec3(args.get_item(1)?.extract()?),
            vec3(args.get_item(2)?.extract()?),
        ),
        _ => return Err(no_overload("TriangleP", args)),
    }
}, {
    #[getter]
    fn a(&self) -> [f64; 3] {
        list3(&self.0.a)
    }

    #[setter]
    fn set_a(&mut self, v: [f64; 3]) {
        self.0.a = vec3(v);
    }

    #[getter]
    fn b(&self) -> [f64; 3] {
        list3(&self.0.b)
    }

    #[setter]
    fn set_b(&mut self, v: [f64; 3]) {
        self.0.b = vec3(v);
    }

    #[getter]
    fn c(&self) -> [f64; 3] {
        list3(&self.0.c)
    }

    #[setter]
    fn set_c(&mut self, v: [f64; 3]) {
        self.0.c = vec3(v);
    }
});

shape_class!(PyBox = Box, "Box", new(args) {
    match args.len() {
        0 => Box::default(),
        1 => Box::from_side(&vec3(args.get_item(0)?.extract()?)),
        3 => Box::new(
            args.get_item(0)?.extract()?,
            args.get_item(1)?.extract()?,
            args.get_item(2)?.extract()?,
        ),
        _ => return Err(no_overload("Box", args)),
    }
}, {
    #[getter(halfSide)]
    fn half_side(&self) -> [f64; 3] {
        list3(&self.0.half_side)
    }

    #[setter(halfSide)]
    fn set_half_side(&mut self, v: [f64; 3]) {
        self.0.half_side = vec3(v);
    }
});

shape_class!(PySphere = Sphere, "Sphere", new(args) {
    match args.len() {
        0 => Sphere::default(),
        1 => Sphere::new(args.get_item(0)?.extract()?),
        _ => return Err(no_overload("Sphere", args)),
    }
}, {
    #[getter]
    fn radius(&self) -> f64 {
        self.0.radius
    }

    #[setter]
    fn set_radius(&mut self, v: f64) {
        self.0.radius = v;
    }
});

shape_class!(PyEllipsoid = Ellipsoid, "Ellipsoid", new(args) {
    match args.len() {
        0 => Ellipsoid::default(),
        1 => Ellipsoid::from_radii(vec3(args.get_item(0)?.extract()?)),
        3 => Ellipsoid::new(
            args.get_item(0)?.extract()?,
            args.get_item(1)?.extract()?,
            args.get_item(2)?.extract()?,
        ),
        _ => return Err(no_overload("Ellipsoid", args)),
    }
}, {
    #[getter]
    fn radii(&self) -> [f64; 3] {
        list3(&self.0.radii)
    }

    #[setter]
    fn set_radii(&mut self, v: [f64; 3]) {
        self.0.radii = vec3(v);
    }
});

/// Capsule, cone and cylinder share the `(radius, lz)` interface.
macro_rules! radius_length_class {
    ($py:ident = $rust:ident, $name:literal) => {
        shape_class!($py = $rust, $name, new(args) {
            match args.len() {
                0 => $rust::default(),
                2 => $rust::new(args.get_item(0)?.extract()?, args.get_item(1)?.extract()?),
                _ => return Err(no_overload($name, args)),
            }
        }, {
            #[getter]
            fn radius(&self) -> f64 {
                self.0.radius
            }

            #[setter]
            fn set_radius(&mut self, v: f64) {
                self.0.radius = v;
            }

            #[getter(halfLength)]
            fn half_length(&self) -> f64 {
                self.0.half_length
            }

            #[setter(halfLength)]
            fn set_half_length(&mut self, v: f64) {
                self.0.half_length = v;
            }
        });
    };
}

radius_length_class!(PyCapsule = Capsule, "Capsule");
radius_length_class!(PyCone = Cone, "Cone");
radius_length_class!(PyCylinder = Cylinder, "Cylinder");

/// Halfspace and plane share the `(n, d)` interface.
macro_rules! normal_offset_class {
    ($py:ident = $rust:ident, $name:literal) => {
        shape_class!($py = $rust, $name, new(args) {
            match args.len() {
                0 => $rust::default(),
                2 => $rust::new(
                    vec3(args.get_item(0)?.extract()?),
                    args.get_item(1)?.extract()?,
                ),
                4 => $rust::from_coefficients(
                    args.get_item(0)?.extract()?,
                    args.get_item(1)?.extract()?,
                    args.get_item(2)?.extract()?,
                    args.get_item(3)?.extract()?,
                ),
                _ => return Err(no_overload($name, args)),
            }
        }, {
            #[getter]
            fn n(&self) -> [f64; 3] {
                list3(&self.0.n)
            }

            #[setter]
            fn set_n(&mut self, v: [f64; 3]) {
                self.0.n = vec3(v);
            }

            #[getter]
            fn d(&self) -> f64 {
                self.0.d
            }

            #[setter]
            fn set_d(&mut self, v: f64) {
                self.0.d = v;
            }
        });
    };
}

normal_offset_class!(PyHalfspace = Halfspace, "Halfspace");
normal_offset_class!(PyPlane = Plane, "Plane");

/// Element `i` of the first `count` items, or Python's `IndexError` beyond them.
fn item<T: Copy>(items: Option<&Arc<Vec<T>>>, count: u32, i: usize) -> PyResult<T> {
    match items {
        Some(items) if i < count as usize => Ok(items[i]),
        _ => Err(PyIndexError::new_err("index is out of range")),
    }
}

/// The first `count` elements of `items`, empty without items.
fn all<T: Copy>(items: Option<&Arc<Vec<T>>>, count: u32) -> Vec<T> {
    items.map_or_else(Vec::new, |v| {
        v.iter().take(count as usize).copied().collect()
    })
}

const POINTS_DEPRECATED: &std::ffi::CStr =
    c"This class member has been marked as deprecated and will be removed in a future release.";

/// Python `ConvexBase`: a convex polytope without faces, as `convexHull` returns it
/// without triangles; not constructible.
///
/// It holds a `Convex` whose polygons only `Convex` instances expose.
/// `shape_class!` cannot define it (no constructor, a subclass), so it repeats that
/// macro's methods by hand: `getSweptSphereRadius`, `setSweptSphereRadius`,
/// `getNodeType`, `getObjectType`, `clone` and the four mass properties; `Convex` adds
/// `clone`, the mass properties and pickling. Mirror new `shape_class!` methods here.
#[pyclass(name = "ConvexBase", module = "rucoal", extends = PyShapeBase, subclass)]
#[derive(Clone)]
pub(crate) struct PyConvexBase(pub(crate) Convex<Triangle>);

impl PyConvexBase {
    fn convex(&self) -> &ConvexBase {
        &self.0.base
    }
}

#[pymethods]
impl PyConvexBase {
    #[new]
    #[pyo3(signature = (*_args))]
    fn new(py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        not_instantiable(py)
    }

    #[getter]
    fn center(&self) -> [f64; 3] {
        list3(&self.convex().center)
    }

    #[getter]
    fn num_points(&self) -> u32 {
        self.convex().num_points
    }

    #[getter]
    fn num_normals_and_offsets(&self) -> u32 {
        self.convex().num_normals_and_offsets
    }

    fn point(&self, index: usize) -> PyResult<[f64; 3]> {
        let c = self.convex();
        Ok(list3(&item(c.points.as_ref(), c.num_points, index)?))
    }

    /// All points, or with `index` the deprecated form returning that one point.
    #[pyo3(signature = (index = None))]
    fn points<'py>(&self, py: Python<'py>, index: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(i) = index {
            deprecated(py, POINTS_DEPRECATED)?;
            return self.point(i)?.into_pyobject(py).map(Bound::into_any);
        }
        let c = self.convex();
        let points: Vec<[f64; 3]> = all(c.points.as_ref(), c.num_points)
            .iter()
            .map(list3)
            .collect();
        points.into_pyobject(py)
    }

    fn normal(&self, index: usize) -> PyResult<[f64; 3]> {
        let c = self.convex();
        Ok(list3(&item(
            c.normals.as_ref(),
            c.num_normals_and_offsets,
            index,
        )?))
    }

    fn normals(&self) -> Vec<[f64; 3]> {
        let c = self.convex();
        all(c.normals.as_ref(), c.num_normals_and_offsets)
            .iter()
            .map(list3)
            .collect()
    }

    fn offset(&self, index: usize) -> PyResult<f64> {
        let c = self.convex();
        item(c.offsets.as_ref(), c.num_normals_and_offsets, index)
    }

    fn offsets(&self) -> Vec<f64> {
        let c = self.convex();
        all(c.offsets.as_ref(), c.num_normals_and_offsets)
    }

    fn neighbors(&self, index: usize) -> PyResult<Vec<u32>> {
        let c = self.convex();
        match &c.neighbors {
            Some(n) if index < n.len() => Ok(n[index].to_vec()),
            _ => Err(PyIndexError::new_err("index is out of range")),
        }
    }

    /// Hull of `points`: a `Convex` with `keepTri`, else a `ConvexBase`.
    #[staticmethod]
    #[pyo3(name = "convexHull", signature = (points, keepTri, qhullCommand = None))]
    #[expect(non_snake_case, reason = "argument names of the Python API")]
    fn convex_hull(
        py: Python<'_>,
        points: Vec<[f64; 3]>,
        keepTri: bool,
        qhullCommand: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let points: Vec<Vec3s> = points.into_iter().map(vec3).collect();
        let hull = ConvexBase::convex_hull(&points, keepTri, qhullCommand).map_err(py_error)?;
        let init = shape_init(Self(hull));
        Ok(if keepTri {
            Bound::new(py, init.add_subclass(PyConvex))?
                .into_any()
                .unbind()
        } else {
            Bound::new(py, init)?.into_any().unbind()
        })
    }

    /// Equal points, neighbours, planes, centre, support warm starts and swept-sphere
    /// radius; the polygons are not compared.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.borrow().0.base == self.0.base)
    }

    #[pyo3(name = "clone")]
    fn py_clone<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        Bound::new(py, shape_init(self.clone()))
    }

    #[pyo3(name = "getSweptSphereRadius")]
    fn get_swept_sphere_radius(&self) -> f64 {
        self.0.base().swept_sphere_radius()
    }

    #[pyo3(name = "setSweptSphereRadius")]
    fn set_swept_sphere_radius(&mut self, radius: f64) -> PyResult<()> {
        self.0
            .base
            .base
            .set_swept_sphere_radius(radius)
            .map_err(py_error)
    }

    #[pyo3(name = "getNodeType")]
    fn get_node_type(&self) -> PyNodeType {
        self.0.node_type().into()
    }

    #[pyo3(name = "getObjectType")]
    fn get_object_type(&self) -> PyObjectType {
        self.0.object_type().into()
    }

    #[pyo3(name = "computeVolume")]
    fn compute_volume(&self) -> f64 {
        self.convex().compute_volume()
    }

    #[pyo3(name = "computeCOM")]
    fn compute_com(&self) -> [f64; 3] {
        list3(&self.convex().compute_com())
    }

    #[pyo3(name = "computeMomentofInertia")]
    fn compute_moment_of_inertia(&self) -> [[f64; 3]; 3] {
        rows3(&self.convex().compute_moment_of_inertia())
    }

    #[pyo3(name = "computeMomentofInertiaRelatedToCOM")]
    fn compute_moment_of_inertia_related_to_com(&self) -> [[f64; 3]; 3] {
        rows3(&self.convex().compute_moment_of_inertia_related_to_com())
    }
}

/// Python `Convex`: a convex polytope with triangular faces.
#[pyclass(name = "Convex", module = "rucoal", extends = PyConvexBase)]
pub(crate) struct PyConvex;

#[pymethods]
impl PyConvex {
    /// `()`, `(other)` or `(points, triangles)`.
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        let convex = match args.len() {
            0 => Convex::default(),
            1 => match args.get_item(0)?.cast::<Self>() {
                Ok(other) => other.as_super().borrow().0.clone(),
                Err(_) => return Err(no_overload("Convex", args)),
            },
            2 => {
                let points: Vec<[f64; 3]> = args.get_item(0)?.extract()?;
                let mut triangles = Vec::new();
                for tri in args.get_item(1)?.try_iter()? {
                    triangles.push(tri?.cast::<PyTriangle>()?.borrow().0);
                }
                Convex::new(
                    Arc::new(points.into_iter().map(vec3).collect()),
                    Arc::new(triangles),
                )
                .map_err(py_error)?
            }
            _ => return Err(no_overload("Convex", args)),
        };
        Ok(shape_init(PyConvexBase(convex)).add_subclass(Self))
    }

    #[getter]
    fn num_polygons(slf: &Bound<'_, Self>) -> u32 {
        slf.as_super().borrow().0.num_polygons
    }

    fn polygons(slf: &Bound<'_, Self>, index: usize) -> PyResult<PyTriangle> {
        let base = slf.as_super().borrow();
        let c = &base.0;
        item(c.polygons.as_ref(), c.num_polygons, index).map(PyTriangle)
    }

    #[pyo3(name = "clone")]
    fn py_clone<'py>(slf: &Bound<'_, Self>, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let convex = PyConvexBase(slf.as_super().borrow().0.clone());
        Bound::new(py, shape_init(convex).add_subclass(Self))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        reduce(slf.as_any(), &slf.as_super().borrow().0)
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
        slf.as_super().borrow_mut().0 = from_state(slf.as_any(), state)?;
        Ok(())
    }

    #[pyo3(name = "computeVolume")]
    fn compute_volume(slf: &Bound<'_, Self>) -> f64 {
        slf.as_super().borrow().0.compute_volume()
    }

    #[pyo3(name = "computeCOM")]
    fn compute_com(slf: &Bound<'_, Self>) -> [f64; 3] {
        list3(&slf.as_super().borrow().0.compute_com())
    }

    #[pyo3(name = "computeMomentofInertia")]
    fn compute_moment_of_inertia(slf: &Bound<'_, Self>) -> [[f64; 3]; 3] {
        rows3(&slf.as_super().borrow().0.compute_moment_of_inertia())
    }

    #[pyo3(name = "computeMomentofInertiaRelatedToCOM")]
    fn compute_moment_of_inertia_related_to_com(slf: &Bound<'_, Self>) -> [[f64; 3]; 3] {
        rows3(
            &slf.as_super()
                .borrow()
                .0
                .compute_moment_of_inertia_related_to_com(),
        )
    }
}

/// Adds the shape classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::add_enum::<PyObjectType>(m)?;
    crate::add_enum::<PyNodeType>(m)?;
    m.add_class::<PyCollisionGeometry>()?;
    m.add_class::<PyShapeBase>()?;
    m.add_class::<PyTriangleP>()?;
    m.add_class::<PyBox>()?;
    m.add_class::<PySphere>()?;
    m.add_class::<PyEllipsoid>()?;
    m.add_class::<PyCapsule>()?;
    m.add_class::<PyCone>()?;
    m.add_class::<PyCylinder>()?;
    m.add_class::<PyHalfspace>()?;
    m.add_class::<PyPlane>()?;
    m.add_class::<PyConvexBase>()?;
    m.add_class::<PyConvex>()?;
    Ok(())
}
