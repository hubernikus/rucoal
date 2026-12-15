//! Distance between an ellipsoid and a half-space.

super::support_pair!(
    "a half-space and an ellipsoid",
    Halfspace,
    Ellipsoid,
    halfspace_distance,
    halfspace_ellipsoid_distance,
    ellipsoid_halfspace_distance
);
