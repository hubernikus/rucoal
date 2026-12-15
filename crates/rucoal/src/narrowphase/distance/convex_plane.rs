//! Distance between a convex polytope and a plane.

super::support_pair!(
    "a plane and a convex polytope",
    Plane,
    ConvexBase,
    plane_distance,
    plane_convex_distance,
    convex_plane_distance
);
