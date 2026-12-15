//! Distance between a capsule and a half-space.

super::support_pair!(
    "a half-space and a capsule",
    Halfspace,
    Capsule,
    halfspace_distance,
    halfspace_capsule_distance,
    capsule_halfspace_distance
);
