//! Distance between an ellipsoid and a plane.

super::support_pair!(
    "a plane and an ellipsoid",
    Plane,
    Ellipsoid,
    plane_distance,
    plane_ellipsoid_distance,
    ellipsoid_plane_distance
);
