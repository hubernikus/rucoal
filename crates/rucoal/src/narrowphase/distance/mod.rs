//! Analytic distance between shape pairs, one file per pair.
//!
//! Port of coal `src/distance/*.cpp` and the matching functions of
//! `src/narrowphase/details.h`.

pub mod box_halfspace;
pub mod box_plane;
pub mod box_sphere;
pub mod capsule_capsule;
pub mod capsule_halfspace;
pub mod capsule_plane;
pub mod cone_halfspace;
pub mod cone_plane;
pub mod convex_halfspace;
pub mod convex_plane;
pub mod cylinder_halfspace;
pub mod cylinder_plane;
pub mod ellipsoid_halfspace;
pub mod ellipsoid_plane;
pub mod halfspace_halfspace;
pub mod halfspace_plane;
pub mod plane_plane;
pub mod sphere_capsule;
pub mod sphere_cylinder;
pub mod sphere_halfspace;
pub mod sphere_plane;
pub mod sphere_sphere;
pub mod triangle_halfspace;
pub mod triangle_plane;
pub mod triangle_sphere;
pub mod triangle_triangle;
