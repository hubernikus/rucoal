//! Object and node type tags.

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
