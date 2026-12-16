//! Primitive shapes as plain data.
//!
//! Shapes hold only their own data plus [`ShapeBase`]; the cached AABB of the
//! `CollisionGeometry` base belongs to the collision object, not to the shape.

use std::sync::Arc;

use crate::Error;
use crate::collision::{NodeType, ObjectType};
use crate::math::Vec3s;

/// Data every shape has.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShapeBase {
    #[cfg_attr(feature = "serde", serde(deserialize_with = "swept_sphere_radius"))]
    swept_sphere_radius: f64,
}

impl ShapeBase {
    /// Radius of the sphere swept over the shape, in metres (0 by default).
    #[must_use]
    pub const fn swept_sphere_radius(&self) -> f64 {
        self.swept_sphere_radius
    }

    /// Sets the swept-sphere radius.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `radius` is negative.
    pub fn set_swept_sphere_radius(&mut self, radius: f64) -> Result<(), Error> {
        if radius < 0.0 {
            return Err(Error::InvalidArgument(
                "Swept-sphere radius must be positive.",
            ));
        }
        self.swept_sphere_radius = radius;
        Ok(())
    }
}

/// Loads the swept-sphere radius through its setter, which rejects a negative radius
/// (`serialization/geometric_shapes.h`).
#[cfg(feature = "serde")]
fn swept_sphere_radius<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    let mut base = ShapeBase::default();
    base.set_swept_sphere_radius(serde::Deserialize::deserialize(d)?)
        .map_err(serde::de::Error::custom)?;
    Ok(base.swept_sphere_radius)
}

/// Behaviour shared by all shapes.
pub trait Shape {
    /// The common shape data.
    fn base(&self) -> &ShapeBase;

    /// Shape type tag.
    fn node_type(&self) -> NodeType;

    /// Object type tag, always [`ObjectType::Geom`].
    fn object_type(&self) -> ObjectType {
        ObjectType::Geom
    }
}

macro_rules! impl_shape {
    ($($shape:ty => $node:ident),* $(,)?) => {$(
        impl Shape for $shape {
            fn base(&self) -> &ShapeBase {
                &self.base
            }

            fn node_type(&self) -> NodeType {
                NodeType::$node
            }
        }
    )*};
}

impl_shape!(
    TriangleP => GeomTriangle,
    Box => GeomBox,
    Sphere => GeomSphere,
    Ellipsoid => GeomEllipsoid,
    Capsule => GeomCapsule,
    Cone => GeomCone,
    Cylinder => GeomCylinder,
    ConvexBase => GeomConvex,
    Halfspace => GeomHalfspace,
    Plane => GeomPlane,
);

/// Triangle given by its three vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TriangleP {
    /// Common shape data.
    pub base: ShapeBase,
    /// First vertex.
    pub a: Vec3s,
    /// Second vertex.
    pub b: Vec3s,
    /// Third vertex.
    pub c: Vec3s,
}

impl TriangleP {
    /// Triangle with vertices `a`, `b`, `c`.
    #[must_use]
    pub fn new(a: Vec3s, b: Vec3s, c: Vec3s) -> Self {
        Self {
            base: ShapeBase::default(),
            a,
            b,
            c,
        }
    }
}

/// Box centred at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Box {
    /// Common shape data.
    pub base: ShapeBase,
    /// Half side lengths in metres.
    pub half_side: Vec3s,
}

impl Box {
    /// Box with side lengths `x`, `y`, `z`.
    #[must_use]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self::from_half_side(Vec3s::new(x / 2.0, y / 2.0, z / 2.0))
    }

    /// Box with side lengths `side`.
    #[must_use]
    pub fn from_side(side: &Vec3s) -> Self {
        Self::from_half_side(side / 2.0)
    }

    fn from_half_side(half_side: Vec3s) -> Self {
        Self {
            base: ShapeBase::default(),
            half_side,
        }
    }
}

/// Sphere centred at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sphere {
    /// Common shape data.
    pub base: ShapeBase,
    /// Radius in metres.
    pub radius: f64,
}

impl Sphere {
    /// Sphere of radius `radius`.
    #[must_use]
    pub fn new(radius: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            radius,
        }
    }
}

/// Axis-aligned ellipsoid centred at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ellipsoid {
    /// Common shape data.
    pub base: ShapeBase,
    /// Radii along x, y, z in metres.
    pub radii: Vec3s,
}

impl Ellipsoid {
    /// Ellipsoid with radii `rx`, `ry`, `rz`.
    #[must_use]
    pub fn new(rx: f64, ry: f64, rz: f64) -> Self {
        Self::from_radii(Vec3s::new(rx, ry, rz))
    }

    /// Ellipsoid with radii `radii`.
    #[must_use]
    pub fn from_radii(radii: Vec3s) -> Self {
        Self {
            base: ShapeBase::default(),
            radii,
        }
    }
}

/// Capsule along z centred at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Capsule {
    /// Common shape data.
    pub base: ShapeBase,
    /// Radius in metres.
    pub radius: f64,
    /// Half length of the segment in metres.
    pub half_length: f64,
}

impl Capsule {
    /// Capsule of `radius` with segment length `lz`.
    #[must_use]
    pub fn new(radius: f64, lz: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            radius,
            half_length: lz / 2.0,
        }
    }
}

/// Cone along z centred at the origin, apex at `+half_length`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cone {
    /// Common shape data.
    pub base: ShapeBase,
    /// Base radius in metres.
    pub radius: f64,
    /// Half height in metres.
    pub half_length: f64,
}

impl Cone {
    /// Cone of base `radius` and height `lz`.
    #[must_use]
    pub fn new(radius: f64, lz: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            radius,
            half_length: lz / 2.0,
        }
    }
}

/// Cylinder along z centred at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cylinder {
    /// Common shape data.
    pub base: ShapeBase,
    /// Radius in metres.
    pub radius: f64,
    /// Half height in metres.
    pub half_length: f64,
}

impl Cylinder {
    /// Cylinder of `radius` and height `lz`.
    #[must_use]
    pub fn new(radius: f64, lz: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            radius,
            half_length: lz / 2.0,
        }
    }
}

/// Neighbouring vertices of every vertex of a convex polytope, in one flat array:
/// those of vertex `i` are `indices[offsets[i]..offsets[i + 1]]`, read as `neighbors[i]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Neighbors {
    /// Start of each vertex's neighbours in `indices`, plus the total count at the end.
    pub offsets: Vec<u32>,
    /// Neighbour vertex indices of all vertices.
    pub indices: Vec<u32>,
}

impl Neighbors {
    /// Number of vertices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// True without vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::ops::Index<usize> for Neighbors {
    type Output = [u32];

    fn index(&self, i: usize) -> &[u32] {
        &self.indices[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

/// Points and vertex indices that warm-start the support function.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SupportWarmStartPolytope {
    /// Support points.
    pub points: Vec<Vec3s>,
    /// Vertex index of each support point.
    pub indices: Vec<i32>,
}

/// Convex polytope.
///
/// Data only: building it (`initialize`, `convexHull`, support warm starts) comes
/// with the convex hull and support function tracks.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(remote = "Self")
)]
pub struct ConvexBase {
    /// Common shape data.
    pub base: ShapeBase,
    /// Vertices, shared between clones.
    pub points: Option<Arc<Vec<Vec3s>>>,
    /// Number of vertices.
    pub num_points: u32,
    /// Unit outward face normals.
    pub normals: Option<Arc<Vec<Vec3s>>>,
    /// Face offsets: a point `x` is inside face `i` if `normals[i] . x + offsets[i] <= 0`.
    pub offsets: Option<Arc<Vec<f64>>>,
    /// Number of normals and offsets.
    pub num_normals_and_offsets: u32,
    /// Neighbouring vertices of each vertex.
    pub neighbors: Option<Arc<Neighbors>>,
    /// Centre of the vertices.
    pub center: Vec3s,
    /// Support function warm starts.
    pub support_warm_starts: SupportWarmStartPolytope,
}

#[cfg(feature = "serde")]
serde_checked!(ConvexBase, check);

/// Length of an optional shared array, 0 if absent.
fn len_of<T>(v: Option<&Arc<Vec<T>>>) -> usize {
    v.map_or(0, |v| v.len())
}

impl ConvexBase {
    /// Whether the counts match the arrays and every vertex index points to a vertex.
    fn check(&self) -> Result<(), &'static str> {
        let n = self.num_points as usize;
        let num_planes = self.num_normals_and_offsets as usize;
        if len_of(self.points.as_ref()) != n
            || len_of(self.normals.as_ref()) != num_planes
            || len_of(self.offsets.as_ref()) != num_planes
        {
            return Err("a count differs from its array");
        }
        let neighbors_fit = self.neighbors.as_deref().is_none_or(|nn| {
            nn.offsets.len() == n + 1
                && nn.offsets.windows(2).all(|w| w[0] <= w[1])
                && nn
                    .offsets
                    .last()
                    .is_some_and(|&end| end as usize == nn.indices.len())
                && nn.indices.iter().all(|&i| (i as usize) < n)
        });
        let warm = &self.support_warm_starts;
        let warm_fit = warm.points.len() == warm.indices.len()
            && warm
                .indices
                .iter()
                .all(|&i| usize::try_from(i).is_ok_and(|i| i < n));
        if !neighbors_fit || !warm_fit {
            return Err("a neighbour or warm start indexes a missing vertex");
        }
        Ok(())
    }

    /// Number of vertices above which the support function uses hill climbing.
    pub const NUM_VERTICES_LARGE_CONVEX_THRESHOLD: usize = 32;
    /// Number of support warm starts.
    pub const NUM_SUPPORT_WARM_STARTS: usize = 14;
}

/// Normalises `(n, d)`, or falls back to `x = 0` for a zero normal.
fn unit_normal(n: Vec3s, d: f64) -> (Vec3s, f64) {
    let l = n.norm();
    if l > 0.0 {
        let inv_l = 1.0 / l;
        (n * inv_l, d * inv_l)
    } else {
        (Vec3s::x(), 0.0)
    }
}

/// Half-space `n . x <= d`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Halfspace {
    /// Common shape data.
    pub base: ShapeBase,
    /// Unit normal, pointing out of the half-space.
    pub n: Vec3s,
    /// Offset in metres.
    pub d: f64,
}

impl Default for Halfspace {
    fn default() -> Self {
        Self::from_unit_normal((Vec3s::x(), 0.0))
    }
}

impl Halfspace {
    /// Half-space `n . x <= d`, normalised.
    #[must_use]
    pub fn new(n: Vec3s, d: f64) -> Self {
        Self::from_unit_normal(unit_normal(n, d))
    }

    /// Half-space `a x + b y + c z <= d`, normalised.
    #[must_use]
    pub fn from_coefficients(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self::new(Vec3s::new(a, b, c), d)
    }

    fn from_unit_normal((n, d): (Vec3s, f64)) -> Self {
        Self {
            base: ShapeBase::default(),
            n,
            d,
        }
    }
}

/// Plane `n . x = d`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Plane {
    /// Common shape data.
    pub base: ShapeBase,
    /// Unit normal.
    pub n: Vec3s,
    /// Offset in metres.
    pub d: f64,
}

impl Default for Plane {
    fn default() -> Self {
        Self::from_unit_normal((Vec3s::x(), 0.0))
    }
}

impl Plane {
    /// Plane `n . x = d`, normalised.
    #[must_use]
    pub fn new(n: Vec3s, d: f64) -> Self {
        Self::from_unit_normal(unit_normal(n, d))
    }

    /// Plane `a x + b y + c z = d`, normalised.
    #[must_use]
    pub fn from_coefficients(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self::new(Vec3s::new(a, b, c), d)
    }

    fn from_unit_normal((n, d): (Vec3s, f64)) -> Self {
        Self {
            base: ShapeBase::default(),
            n,
            d,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swept_sphere_radius_rejects_negative() {
        let mut s = Sphere::new(1.0);
        assert_eq!(s.base.swept_sphere_radius(), 0.0);
        assert!(s.base.set_swept_sphere_radius(-0.1).is_err());
        s.base.set_swept_sphere_radius(0.2).unwrap();
        assert_eq!(s.base().swept_sphere_radius(), 0.2);
        assert_ne!(s, Sphere::new(1.0));
    }

    #[test]
    fn constructors_store_half_lengths() {
        assert_eq!(Box::new(1.0, 2.0, 3.0).half_side, Vec3s::new(0.5, 1.0, 1.5));
        assert_eq!(
            Box::from_side(&Vec3s::new(1.0, 2.0, 3.0)),
            Box::new(1.0, 2.0, 3.0)
        );
        assert_eq!(Capsule::new(0.1, 2.0).half_length, 1.0);
        assert_eq!(Cone::new(0.1, 3.0).half_length, 1.5);
        assert_eq!(
            Cylinder::new(0.4, 1.0),
            Cylinder {
                base: ShapeBase::default(),
                radius: 0.4,
                half_length: 0.5
            }
        );
        assert_eq!(
            Ellipsoid::new(1.0, 2.0, 3.0).radii,
            Vec3s::new(1.0, 2.0, 3.0)
        );
        assert_eq!(Sphere::new(0.3).radius, 0.3);
        let t = TriangleP::new(Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert_eq!((t.a, t.b, t.c), (Vec3s::x(), Vec3s::y(), Vec3s::z()));
    }

    #[test]
    fn halfspace_and_plane_are_normalised() {
        let h = Halfspace::from_coefficients(0.0, 0.0, 2.0, 4.0);
        assert_eq!((h.n, h.d), (Vec3s::z(), 2.0));
        let p = Plane::new(Vec3s::new(0.0, 3.0, 0.0), 6.0);
        assert_eq!((p.n, p.d), (Vec3s::y(), 2.0));
        let zero = Plane::new(Vec3s::zeros(), 1.0);
        assert_eq!((zero.n, zero.d), (Vec3s::x(), 0.0));
        assert_eq!(Halfspace::new(Vec3s::zeros(), 1.0), Halfspace::default());
    }

    #[test]
    fn node_and_object_types() {
        let shapes: [(&dyn Shape, NodeType); 10] = [
            (&TriangleP::default(), NodeType::GeomTriangle),
            (&Box::default(), NodeType::GeomBox),
            (&Sphere::default(), NodeType::GeomSphere),
            (&Ellipsoid::default(), NodeType::GeomEllipsoid),
            (&Capsule::default(), NodeType::GeomCapsule),
            (&Cone::default(), NodeType::GeomCone),
            (&Cylinder::default(), NodeType::GeomCylinder),
            (&ConvexBase::default(), NodeType::GeomConvex),
            (&Halfspace::default(), NodeType::GeomHalfspace),
            (&Plane::default(), NodeType::GeomPlane),
        ];
        for (shape, node) in shapes {
            assert_eq!(shape.node_type(), node);
            assert_eq!(shape.object_type(), ObjectType::Geom);
            assert_eq!(shape.base().swept_sphere_radius(), 0.0);
        }
    }
}
