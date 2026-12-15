//! Distance between a convex polytope and a half-space.

super::support_pair!(
    "a half-space and a convex polytope",
    Halfspace,
    ConvexBase,
    halfspace_distance,
    halfspace_convex_distance,
    convex_halfspace_distance
);
