//! Bindings of `rucoal::shape`.

use pyo3::PyClass;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::collision::{NodeType, ObjectType};
use rucoal::shape::geometric_shapes_utility::MassProperties;
use rucoal::shape::{
    Box, Capsule, Cone, Cylinder, Ellipsoid, Halfspace, Plane, Shape, Sphere, TriangleP,
};

use crate::math::{list3, rows3, vec3};
use crate::{Reduced, copy_arg, from_state, no_overload, reduce, value_error};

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
#[pyclass(name = "CollisionGeometry", module = "rucoal", subclass)]
pub(crate) struct PyCollisionGeometry;

/// Python `ShapeBase`, base of every shape class; not constructible.
#[pyclass(name = "ShapeBase", module = "rucoal", extends = PyCollisionGeometry, subclass)]
pub(crate) struct PyShapeBase;

/// Initializer of a shape class with its `ShapeBase` and `CollisionGeometry` bases.
fn shape_init<T: PyClass<BaseType = PyShapeBase>>(shape: T) -> PyClassInitializer<T> {
    PyClassInitializer::from(PyCollisionGeometry)
        .add_subclass(PyShapeBase)
        .add_subclass(shape)
}

/// Defines a Python shape class extending `ShapeBase`, with coal's `ShapeBase` methods,
/// the mass properties every shape has, the copy constructor, the constructor overloads in `new` and `methods`.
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
                self.0.base.set_swept_sphere_radius(radius).map_err(value_error)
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

/// Adds the shape classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyObjectType>()?;
    m.add_class::<PyNodeType>()?;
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
    Ok(())
}
