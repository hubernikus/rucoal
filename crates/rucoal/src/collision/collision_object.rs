//! Object and node type tags, the data every collision geometry carries, and collision
//! objects: a geometry placed in the world.

use crate::Error;
use crate::bv::aabb::{Aabb, translate};
use crate::bv::kdop::Kdop;
use crate::bv::kios::Kios;
use crate::bv::obb::Obb;
use crate::bv::obbrss::Obbrss;
use crate::bv::rss::Rss;
use crate::bvh::{AnyBvhModel, BvhModel, BvhModelType};
use crate::hfield::HeightField;
use crate::math::{DUMMY_PRECISION, Matrix3s, Transform3s, Vec3s};
use crate::octree::OcTree;
use crate::shape::{
    Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Shape, Sphere, TriangleP,
};
use crate::traversal::AnyShapeRef;

/// Evaluates `$e` with `$x` bound to the concrete shape behind `$s`, so trait methods
/// dispatch statically.
macro_rules! with_shape {
    ($s:expr, $x:ident => $e:expr) => {
        match $s {
            AnyShapeRef::Triangle($x) => $e,
            AnyShapeRef::Box($x) => $e,
            AnyShapeRef::Sphere($x) => $e,
            AnyShapeRef::Ellipsoid($x) => $e,
            AnyShapeRef::Capsule($x) => $e,
            AnyShapeRef::Cone($x) => $e,
            AnyShapeRef::Cylinder($x) => $e,
            AnyShapeRef::Convex($x) => $e,
            AnyShapeRef::Halfspace($x) => $e,
            AnyShapeRef::Plane($x) => $e,
        }
    };
}

/// Kind of collision object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ObjectType {
    /// Unknown (`OT_UNKNOWN`).
    #[default]
    Unknown,
    /// BVH model (`OT_BVH`).
    Bvh,
    /// Geometric shape (`OT_GEOM`).
    Geom,
    /// Octree (`OT_OCTREE`).
    Octree,
    /// Height field (`OT_HFIELD`).
    HField,
}

/// Bounding volume or shape type of a node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NodeType {
    /// `BV_UNKNOWN`.
    #[default]
    BvUnknown,
    /// `BV_AABB`.
    BvAabb,
    /// `BV_OBB`.
    BvObb,
    /// `BV_RSS`.
    BvRss,
    /// `BV_kIOS`.
    BvKios,
    /// `BV_OBBRSS`.
    BvObbrss,
    /// `BV_KDOP16`.
    BvKdop16,
    /// `BV_KDOP18`.
    BvKdop18,
    /// `BV_KDOP24`.
    BvKdop24,
    /// `GEOM_BOX`.
    GeomBox,
    /// `GEOM_SPHERE`.
    GeomSphere,
    /// `GEOM_CAPSULE`.
    GeomCapsule,
    /// `GEOM_CONE`.
    GeomCone,
    /// `GEOM_CYLINDER`.
    GeomCylinder,
    /// `GEOM_CONVEX`.
    GeomConvex,
    /// `GEOM_PLANE`.
    GeomPlane,
    /// `GEOM_HALFSPACE`.
    GeomHalfspace,
    /// `GEOM_TRIANGLE`.
    GeomTriangle,
    /// `GEOM_OCTREE`.
    GeomOctree,
    /// `GEOM_ELLIPSOID`.
    GeomEllipsoid,
    /// `HF_AABB`.
    HfAabb,
    /// `HF_OBBRSS`.
    HfObbrss,
}

impl ObjectType {
    /// Name of the type tag, such as `"OT_BVH"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unknown => "OT_UNKNOWN",
            Self::Bvh => "OT_BVH",
            Self::Geom => "OT_GEOM",
            Self::Octree => "OT_OCTREE",
            Self::HField => "OT_HFIELD",
        }
    }
}

impl NodeType {
    /// Name of the type tag, such as `"GEOM_BOX"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::BvUnknown => "BV_UNKNOWN",
            Self::BvAabb => "BV_AABB",
            Self::BvObb => "BV_OBB",
            Self::BvRss => "BV_RSS",
            Self::BvKios => "BV_kIOS",
            Self::BvObbrss => "BV_OBBRSS",
            Self::BvKdop16 => "BV_KDOP16",
            Self::BvKdop18 => "BV_KDOP18",
            Self::BvKdop24 => "BV_KDOP24",
            Self::GeomBox => "GEOM_BOX",
            Self::GeomSphere => "GEOM_SPHERE",
            Self::GeomCapsule => "GEOM_CAPSULE",
            Self::GeomCone => "GEOM_CONE",
            Self::GeomCylinder => "GEOM_CYLINDER",
            Self::GeomConvex => "GEOM_CONVEX",
            Self::GeomPlane => "GEOM_PLANE",
            Self::GeomHalfspace => "GEOM_HALFSPACE",
            Self::GeomTriangle => "GEOM_TRIANGLE",
            Self::GeomOctree => "GEOM_OCTREE",
            Self::GeomEllipsoid => "GEOM_ELLIPSOID",
            Self::HfAabb => "HF_AABB",
            Self::HfObbrss => "HF_OBBRSS",
        }
    }
}

/// Identity of a geometry, recorded in contacts and distance results.
///
/// It is the address of the geometry's data: equal ids mean the same geometry while it
/// lives and does not move. It cannot be turned back into a reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GeometryId(usize);

impl GeometryId {
    /// Id of `geometry`.
    #[must_use]
    pub fn of<T>(geometry: &T) -> Self {
        Self(std::ptr::from_ref(geometry).addr())
    }
}

/// Data every collision geometry carries besides its shape or mesh: the local bounding
/// box and the occupancy of the space it covers.
///
/// Triangle meshes keep their local box in their [`BvhModelBase`](crate::bvh::BvhModelBase).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CollisionGeometry {
    /// Centre of `aabb_local`.
    pub aabb_center: Vec3s,
    /// Radius of a ball around `aabb_center` holding the geometry, in metres.
    pub aabb_radius: f64,
    /// Bounding box in the geometry frame.
    pub aabb_local: Aabb,
    /// Collision cost per unit volume.
    pub cost_density: f64,
    /// Cost density from which the geometry counts as occupied.
    pub threshold_occupied: f64,
    /// Cost density up to which the geometry counts as free.
    pub threshold_free: f64,
}

impl Default for CollisionGeometry {
    /// No local box yet (an empty box, radius -1), cost density 1, occupied from 1, free
    /// up to 0.
    fn default() -> Self {
        Self {
            aabb_center: Vec3s::repeat(f64::MAX),
            aabb_radius: -1.0,
            aabb_local: Aabb::default(),
            cost_density: 1.0,
            threshold_occupied: 1.0,
            threshold_free: 0.0,
        }
    }
}

impl CollisionGeometry {
    /// Whether the cost density reaches the occupied threshold.
    #[must_use]
    pub fn is_occupied(&self) -> bool {
        self.cost_density >= self.threshold_occupied
    }

    /// Whether the cost density is at most the free threshold.
    #[must_use]
    pub fn is_free(&self) -> bool {
        self.cost_density <= self.threshold_free
    }

    /// Whether the geometry is neither occupied nor free.
    #[must_use]
    pub fn is_uncertain(&self) -> bool {
        !self.is_occupied() && !self.is_free()
    }

    /// Sets the local box, its centre and radius from `shape`, grown by the swept-sphere
    /// radius. A sphere's radius is its own.
    ///
    /// # Errors
    /// The errors of [`ComputeBv`](crate::shape::geometric_shapes_utility::ComputeBv) for axis-aligned boxes; no shape has any.
    pub fn compute_local_aabb(&mut self, shape: AnyShapeRef<'_>) -> Result<(), Error> {
        let mut aabb = shape.compute_aabb(&Transform3s::identity())?;
        let ssr = with_shape!(shape, x => x.base().swept_sphere_radius());
        if ssr > 0.0 {
            aabb.min -= Vec3s::repeat(ssr);
            aabb.max += Vec3s::repeat(ssr);
        }
        self.aabb_local = aabb;
        self.aabb_center = aabb.center();
        self.aabb_radius = match shape {
            AnyShapeRef::Sphere(s) => s.radius,
            _ => (aabb.min - self.aabb_center).norm(),
        };
        Ok(())
    }
}

/// Reference to any geometry a query takes: a shape, a triangle mesh, a height field or an
/// octree.
#[derive(Clone, Copy, Debug)]
pub enum AnyGeometryRef<'a> {
    /// Shape.
    Shape(AnyShapeRef<'a>),
    /// Mesh with axis-aligned boxes.
    Aabb(&'a BvhModel<Aabb>),
    /// Mesh with oriented boxes.
    Obb(&'a BvhModel<Obb>),
    /// Mesh with swept rectangles.
    Rss(&'a BvhModel<Rss>),
    /// Mesh with sphere intersections.
    Kios(&'a BvhModel<Kios>),
    /// Mesh with oriented boxes and swept rectangles.
    Obbrss(&'a BvhModel<Obbrss>),
    /// Mesh with 16-DOPs.
    Kdop16(&'a BvhModel<Kdop<16>>),
    /// Mesh with 18-DOPs.
    Kdop18(&'a BvhModel<Kdop<18>>),
    /// Mesh with 24-DOPs.
    Kdop24(&'a BvhModel<Kdop<24>>),
    /// Height field with axis-aligned boxes.
    HfAabb(&'a HeightField<Aabb>),
    /// Height field with oriented boxes and swept rectangles.
    HfObbrss(&'a HeightField<Obbrss>),
    /// Occupancy octree.
    Octree(&'a OcTree),
}

/// Evaluates `$e` with `$m` bound to the model of a mesh variant of `$g`, `$hf` with `$h`
/// bound to a height field, `$oct` with `$o` bound to an octree, else `$shape`.
macro_rules! with_mesh {
    ($g:expr, $s:ident => $shape:expr, $m:ident => $e:expr, $h:ident => $hf:expr,
     $o:ident => $oct:expr) => {
        match $g {
            AnyGeometryRef::Shape($s) => $shape,
            AnyGeometryRef::Aabb($m) => $e,
            AnyGeometryRef::Obb($m) => $e,
            AnyGeometryRef::Rss($m) => $e,
            AnyGeometryRef::Kios($m) => $e,
            AnyGeometryRef::Obbrss($m) => $e,
            AnyGeometryRef::Kdop16($m) => $e,
            AnyGeometryRef::Kdop18($m) => $e,
            AnyGeometryRef::Kdop24($m) => $e,
            AnyGeometryRef::HfAabb($h) => $hf,
            AnyGeometryRef::HfObbrss($h) => $hf,
            AnyGeometryRef::Octree($o) => $oct,
        }
    };
}

impl AnyGeometryRef<'_> {
    /// Object type tag.
    #[must_use]
    pub fn object_type(self) -> ObjectType {
        with_mesh!(self, s => with_shape!(s, x => x.object_type()), m => m.base.object_type(), h => h.object_type(), o => o.object_type())
    }

    /// Node type tag.
    #[must_use]
    pub fn node_type(self) -> NodeType {
        with_mesh!(self, s => with_shape!(s, x => x.node_type()), m => m.node_type(), h => h.node_type(), o => o.node_type())
    }

    /// Identity of the geometry.
    #[must_use]
    pub fn id(self) -> GeometryId {
        with_mesh!(self, s => with_shape!(s, x => GeometryId::of(x)), m => GeometryId::of(m), h => GeometryId::of(h), o => GeometryId::of(o))
    }

    /// Local bounding box of a mesh, height field or octree, as last computed; `None` for
    /// a shape, whose box is kept in its [`CollisionGeometry`].
    #[must_use]
    pub fn mesh_aabb_local(self) -> Option<Aabb> {
        with_mesh!(self, _s => None, m => Some(m.base.aabb_local), h => Some(h.base.aabb_local),
            o => Some(o.base.aabb_local))
    }

    /// Why no query can run on the geometry: a convex polytope without points, a triangle
    /// mesh whose hierarchy is not built, or a height field without cells.
    #[must_use]
    pub fn missing_data(self) -> Option<&'static str> {
        with_mesh!(self,
            s => matches!(s, AnyShapeRef::Convex(c) if c.num_points == 0)
                .then_some("The convex polytope has no points."),
            m => (m.base.model_type() == BvhModelType::Triangles && m.get_num_bvs() == 0)
                .then_some("The BVH model is not built: call endModel first."),
            h => h.nodes().is_empty().then_some("The height field has no cells."),
            _o => None)
    }

    /// Whether a height field or octree is neither occupied nor free; `false` for shapes
    /// and meshes, whose occupancy is kept by their owner.
    #[must_use]
    pub fn is_uncertain(self) -> bool {
        with_mesh!(self, _s => false, _m => false, h => h.base.is_uncertain(),
            o => o.base.is_uncertain())
    }
}

impl<'a> From<AnyShapeRef<'a>> for AnyGeometryRef<'a> {
    fn from(s: AnyShapeRef<'a>) -> Self {
        Self::Shape(s)
    }
}

macro_rules! any_geometry_ref_from {
    (shapes: $($shape:ident),*; meshes: $($bv:ty => $variant:ident),*) => {
        $(
            impl<'a> From<&'a $shape> for AnyGeometryRef<'a> {
                fn from(s: &'a $shape) -> Self {
                    Self::Shape(s.into())
                }
            }

            impl<'a> From<&'a $shape> for CollisionGeometryRef<'a> {
                /// A shape whose local box was never computed.
                fn from(s: &'a $shape) -> Self {
                    AnyGeometryRef::from(s).into()
                }
            }
        )*
        $(
            impl<'a> From<&'a BvhModel<$bv>> for AnyGeometryRef<'a> {
                fn from(m: &'a BvhModel<$bv>) -> Self {
                    Self::$variant(m)
                }
            }

            impl<'a> From<&'a BvhModel<$bv>> for CollisionGeometryRef<'a> {
                fn from(m: &'a BvhModel<$bv>) -> Self {
                    AnyGeometryRef::from(m).into()
                }
            }
        )*
    };
}

any_geometry_ref_from!(
    shapes: TriangleP, Box, Sphere, Ellipsoid, Capsule, Cone, Cylinder, ConvexBase, Halfspace,
        Plane;
    meshes: Aabb => Aabb, Obb => Obb, Rss => Rss, Kios => Kios, Obbrss => Obbrss,
        Kdop<16> => Kdop16, Kdop<18> => Kdop18, Kdop<24> => Kdop24
);

macro_rules! any_geometry_ref_from_hfield {
    ($($bv:ty => $variant:ident),*) => {$(
        impl<'a> From<&'a HeightField<$bv>> for AnyGeometryRef<'a> {
            fn from(h: &'a HeightField<$bv>) -> Self {
                Self::$variant(h)
            }
        }

        impl<'a> From<&'a HeightField<$bv>> for CollisionGeometryRef<'a> {
            fn from(h: &'a HeightField<$bv>) -> Self {
                AnyGeometryRef::from(h).into()
            }
        }
    )*};
}

any_geometry_ref_from_hfield!(Aabb => HfAabb, Obbrss => HfObbrss);

impl<'a> From<&'a OcTree> for AnyGeometryRef<'a> {
    fn from(o: &'a OcTree) -> Self {
        Self::Octree(o)
    }
}

impl<'a> From<&'a OcTree> for CollisionGeometryRef<'a> {
    fn from(o: &'a OcTree) -> Self {
        AnyGeometryRef::from(o).into()
    }
}

impl<'a> From<&'a AnyBvhModel> for AnyGeometryRef<'a> {
    fn from(m: &'a AnyBvhModel) -> Self {
        match m {
            AnyBvhModel::Aabb(m) => Self::Aabb(m),
            AnyBvhModel::Obb(m) => Self::Obb(m),
            AnyBvhModel::Rss(m) => Self::Rss(m),
            AnyBvhModel::Kios(m) => Self::Kios(m),
            AnyBvhModel::Obbrss(m) => Self::Obbrss(m),
            AnyBvhModel::Kdop16(m) => Self::Kdop16(m),
            AnyBvhModel::Kdop18(m) => Self::Kdop18(m),
            AnyBvhModel::Kdop24(m) => Self::Kdop24(m),
        }
    }
}

impl<'a> From<&'a AnyBvhModel> for CollisionGeometryRef<'a> {
    fn from(m: &'a AnyBvhModel) -> Self {
        AnyGeometryRef::from(m).into()
    }
}

/// A geometry as queries see it: the shape or mesh, its local bounding box and whether
/// it is uncertain.
#[derive(Clone, Copy, Debug)]
pub struct CollisionGeometryRef<'a> {
    /// The shape or mesh.
    pub geometry: AnyGeometryRef<'a>,
    /// Bounding box in the geometry frame; empty until computed.
    pub aabb_local: Aabb,
    /// Whether the geometry is neither occupied nor free; octree queries skip it then.
    pub uncertain: bool,
}

impl<'a> CollisionGeometryRef<'a> {
    /// `geometry` with the local box of `data`.
    #[must_use]
    pub fn new(geometry: impl Into<AnyGeometryRef<'a>>, data: &CollisionGeometry) -> Self {
        Self {
            geometry: geometry.into(),
            aabb_local: data.aabb_local,
            uncertain: data.is_uncertain(),
        }
    }

    /// Centre of the local box, or `None` if the box was never computed (negative
    /// volume).
    #[must_use]
    pub fn computed_aabb_center(&self) -> Option<Vec3s> {
        (self.aabb_local.volume() >= 0.0).then(|| self.aabb_local.center())
    }
}

impl<'a> From<AnyGeometryRef<'a>> for CollisionGeometryRef<'a> {
    /// A mesh, height field or octree with its local box and occupancy, or a shape whose
    /// local box was never computed.
    fn from(geometry: AnyGeometryRef<'a>) -> Self {
        Self {
            geometry,
            aabb_local: geometry.mesh_aabb_local().unwrap_or_default(),
            uncertain: geometry.is_uncertain(),
        }
    }
}

/// Smallest axis-aligned box holding `aabb_local` moved by `tf`, axis by axis.
#[must_use]
pub fn compute_world_aabb(aabb_local: &Aabb, tf: &Transform3s) -> Aabb {
    if is_identity_rotation(tf.rotation()) {
        return translate(aabb_local, tf.translation());
    }
    let r = tf.rotation();
    let t = tf.translation();
    let mut aabb = Aabb { min: *t, max: *t };
    for k in 0..3 {
        let lo = |j: usize| r[(k, j)] * aabb_local.min[j];
        let hi = |j: usize| r[(k, j)] * aabb_local.max[j];
        // The smaller of two values unless the second is not smaller, and the reverse.
        let min = |a: f64, b: f64| if b < a { b } else { a };
        let max = |a: f64, b: f64| if a < b { b } else { a };
        aabb.min[k] += min(lo(0), hi(0)) + min(lo(1), hi(1)) + min(lo(2), hi(2));
        aabb.max[k] += max(lo(0), hi(0)) + max(lo(1), hi(1)) + max(lo(2), hi(2));
    }
    aabb
}

fn is_identity_rotation(r: &Matrix3s) -> bool {
    Transform3s::from_rotation(*r).is_identity(DUMMY_PRECISION)
}

/// A geometry placed in the world, with its world bounding box.
///
/// The object borrows its geometry; the local box of a shape must be computed (see
/// [`CollisionGeometry::compute_local_aabb`]) before the object is made.
#[derive(Clone, Copy, Debug)]
pub struct CollisionObject<'a> {
    geometry: CollisionGeometryRef<'a>,
    t: Transform3s,
    aabb: Aabb,
}

impl<'a> CollisionObject<'a> {
    /// `geometry` at `t`, with its world box computed.
    #[must_use]
    pub fn new(geometry: impl Into<CollisionGeometryRef<'a>>, t: Transform3s) -> Self {
        let mut obj = Self {
            geometry: geometry.into(),
            t,
            aabb: Aabb::default(),
        };
        obj.compute_aabb();
        obj
    }

    /// Object type of the geometry.
    #[must_use]
    pub fn object_type(&self) -> ObjectType {
        self.geometry.geometry.object_type()
    }

    /// Node type of the geometry.
    #[must_use]
    pub fn node_type(&self) -> NodeType {
        self.geometry.geometry.node_type()
    }

    /// World bounding box, as last computed.
    #[must_use]
    pub const fn aabb(&self) -> &Aabb {
        &self.aabb
    }

    /// Recomputes the world bounding box from the local one and the pose.
    pub fn compute_aabb(&mut self) {
        self.aabb = compute_world_aabb(&self.geometry.aabb_local, &self.t);
    }

    /// Position.
    #[must_use]
    pub const fn translation(&self) -> &Vec3s {
        self.t.translation()
    }

    /// Orientation.
    #[must_use]
    pub const fn rotation(&self) -> &Matrix3s {
        self.t.rotation()
    }

    /// Pose.
    #[must_use]
    pub const fn transform(&self) -> &Transform3s {
        &self.t
    }

    /// Sets the orientation; the world box is not updated.
    pub const fn set_rotation(&mut self, r: Matrix3s) {
        self.t.set_rotation(r);
    }

    /// Sets the position; the world box is not updated.
    pub const fn set_translation(&mut self, t: Vec3s) {
        self.t.set_translation(t);
    }

    /// Sets the pose; the world box is not updated.
    pub const fn set_transform(&mut self, tf: Transform3s) {
        self.t = tf;
    }

    /// Whether the pose is the identity, within [`DUMMY_PRECISION`].
    #[must_use]
    pub fn is_identity_transform(&self) -> bool {
        self.t.is_identity(DUMMY_PRECISION)
    }

    /// Sets the pose to the identity; the world box is not updated.
    pub fn set_identity_transform(&mut self) {
        self.t.set_identity();
    }

    /// The geometry.
    #[must_use]
    pub const fn collision_geometry(&self) -> CollisionGeometryRef<'a> {
        self.geometry
    }

    /// Replaces the geometry, unless it is the same one, and recomputes the world box.
    pub fn set_collision_geometry(&mut self, geometry: impl Into<CollisionGeometryRef<'a>>) {
        let geometry = geometry.into();
        if geometry.geometry.id() != self.geometry.geometry.id() {
            self.geometry = geometry;
            self.compute_aabb();
        }
    }
}
