//! Distance between a box and a half-space.

super::support_pair!(
    "a half-space and a box",
    Halfspace,
    Box,
    halfspace_distance,
    halfspace_box_distance,
    box_halfspace_distance
);
