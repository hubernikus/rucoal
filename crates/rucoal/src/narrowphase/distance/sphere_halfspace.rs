//! Distance between a sphere and a half-space.

super::support_pair!(
    "a half-space and a sphere",
    Halfspace,
    Sphere,
    halfspace_distance,
    halfspace_sphere_distance,
    sphere_halfspace_distance
);
