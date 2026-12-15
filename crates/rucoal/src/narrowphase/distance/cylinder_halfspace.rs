//! Distance between a cylinder and a half-space.

super::support_pair!(
    "a half-space and a cylinder",
    Halfspace,
    Cylinder,
    halfspace_distance,
    halfspace_cylinder_distance,
    cylinder_halfspace_distance
);
