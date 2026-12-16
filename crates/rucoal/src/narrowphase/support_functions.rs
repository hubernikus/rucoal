//! Support functions of shapes for GJK and EPA.
//!
//! A support function returns a point of a shape that is furthest along a direction,
//! expressed in the local frame of the shape.

use std::sync::OnceLock;

use crate::collision::contact_patch::SupportSet;
use crate::math::transform::construct_orthonormal_basis_from_vector;
use crate::math::{DUMMY_PRECISION, Vec2s, Vec3s};
use crate::shape::{Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Sphere, TriangleP};

/// Whether support points include the swept-sphere radius of the shapes.
///
/// GJK and EPA use [`SupportOptions::NoSweptSphere`] and correct their solution with the
/// radii once they have converged: the radius makes corners look strictly convex,
/// which slows their convergence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SupportOptions {
    /// Ignore the swept-sphere radius.
    #[default]
    NoSweptSphere,
    /// Add the swept-sphere radius along the direction.
    WithSweptSphere,
}

/// Temporary data of the support computation of one shape.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShapeSupportData {
    /// Vertices of a convex already visited by the hill climbing.
    pub visited: Vec<bool>,
    /// Last support direction, used to warm-start the convex support function.
    pub last_dir: Vec3s,
    /// Support set points before their convex hull is taken; for boxes and convexes.
    pub polygon: Vec<Vec2s>,
}

/// A shape GJK and EPA can work on, borrowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShapeRef<'a> {
    /// Triangle.
    Triangle(&'a TriangleP),
    /// Box.
    Box(&'a Box),
    /// Sphere.
    Sphere(&'a Sphere),
    /// Ellipsoid.
    Ellipsoid(&'a Ellipsoid),
    /// Capsule.
    Capsule(&'a Capsule),
    /// Cone.
    Cone(&'a Cone),
    /// Cylinder.
    Cylinder(&'a Cylinder),
    /// Convex polytope.
    Convex(&'a ConvexBase),
}

macro_rules! shape_ref_from {
    ($($shape:ident => $variant:ident),* $(,)?) => {$(
        impl<'a> From<&'a $shape> for ShapeRef<'a> {
            fn from(s: &'a $shape) -> Self {
                Self::$variant(s)
            }
        }
    )*};
}

shape_ref_from!(
    TriangleP => Triangle,
    Box => Box,
    Sphere => Sphere,
    Ellipsoid => Ellipsoid,
    Capsule => Capsule,
    Cone => Cone,
    Cylinder => Cylinder,
    ConvexBase => Convex,
);

impl ShapeRef<'_> {
    /// Swept-sphere radius of the shape.
    #[must_use]
    pub const fn swept_sphere_radius(&self) -> f64 {
        match self {
            Self::Triangle(s) => s.base.swept_sphere_radius(),
            Self::Box(s) => s.base.swept_sphere_radius(),
            Self::Sphere(s) => s.base.swept_sphere_radius(),
            Self::Ellipsoid(s) => s.base.swept_sphere_radius(),
            Self::Capsule(s) => s.base.swept_sphere_radius(),
            Self::Cone(s) => s.base.swept_sphere_radius(),
            Self::Cylinder(s) => s.base.swept_sphere_radius(),
            Self::Convex(s) => s.base.swept_sphere_radius(),
        }
    }
}

/// `v` normalised, or `v` itself if its norm is zero, as Eigen's `normalized`.
pub(crate) fn normalized(v: &Vec3s) -> Vec3s {
    let n = v.norm_squared();
    if n > 0.0 { v / n.sqrt() } else { *v }
}

/// True if every coefficient is within the default fuzzy precision of zero,
/// as Eigen's `isZero()`.
pub(crate) fn is_zero(v: &Vec3s) -> bool {
    v.iter().all(|x| x.abs() <= DUMMY_PRECISION)
}

/// Adds the swept-sphere radius along `dir` if `options` asks for it.
fn add_swept_sphere(options: SupportOptions, radius: f64, dir: &Vec3s, support: &mut Vec3s) {
    if options == SupportOptions::WithSweptSphere {
        *support += radius * normalized(dir);
    }
}

/// Support point of `shape` along `dir`, in the local frame of the shape.
///
/// `hint` warm-starts the search on convex polytopes and returns the vertex index found.
#[must_use]
pub fn get_support(
    shape: ShapeRef<'_>,
    dir: &Vec3s,
    hint: &mut i32,
    options: SupportOptions,
) -> Vec3s {
    let mut data = ShapeSupportData::default();
    match shape {
        ShapeRef::Convex(c) => get_convex_support(c, dir, hint, &mut data, options),
        _ => get_shape_support(shape, dir, hint, &mut data, options),
    }
}

/// Support point of `shape` along `dir`; a convex polytope uses the linear search.
pub(crate) fn get_shape_support(
    shape: ShapeRef<'_>,
    dir: &Vec3s,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    match shape {
        ShapeRef::Triangle(s) => triangle_support(s, dir, options),
        ShapeRef::Box(s) => box_support(s, dir, options),
        ShapeRef::Sphere(s) => sphere_support(s, dir, options),
        ShapeRef::Ellipsoid(s) => ellipsoid_support(s, dir, options),
        ShapeRef::Capsule(s) => capsule_support(s, dir, options),
        ShapeRef::Cone(s) => cone_support(s, dir, options),
        ShapeRef::Cylinder(s) => cylinder_support(s, dir, options),
        ShapeRef::Convex(s) => convex_support_linear(s, dir, hint, data, options),
    }
}

/// Triangle support: the vertex with the largest projection on `dir`.
#[must_use]
pub fn triangle_support(triangle: &TriangleP, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    let [da, db, dc] = [triangle.a, triangle.b, triangle.c].map(|v| dir.dot(&v));
    let mut support = if da > db {
        if dc > da { triangle.c } else { triangle.a }
    } else if dc > db {
        triangle.c
    } else {
        triangle.b
    };
    add_swept_sphere(
        options,
        triangle.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Box support: the corner in the octant of `dir`, 0 along near-zero components.
#[must_use]
pub fn box_support(b: &Box, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    // Gives the box a preferred side in edge cases. The factor is fixed once per process
    // and option, by whether the first direction has a zero component. Without the swept
    // sphere, that direction nearly always is GJK's default guess, the x axis, hence the
    // constant; with it, it is the first half-space or plane normal, which can be any.
    // The first call on any thread wins, so tests must not depend on the swept factor.
    const INFLATE: f64 = 1.0 + 1e-10;
    static SWEPT_INFLATE: OnceLock<f64> = OnceLock::new();
    let inflate = match options {
        SupportOptions::NoSweptSphere => INFLATE,
        SupportOptions::WithSweptSphere => *SWEPT_INFLATE.get_or_init(|| {
            if dir.iter().any(|&x| x == 0.0) {
                INFLATE
            } else {
                1.0
            }
        }),
    };
    let mut support = Vec3s::zeros();
    for i in 0..3 {
        let s1 = if dir[i] > DUMMY_PRECISION {
            b.half_side[i]
        } else {
            0.0
        };
        let s2 = if dir[i] < -DUMMY_PRECISION {
            -inflate * b.half_side[i]
        } else {
            0.0
        };
        support[i] = s1 + s2;
    }
    add_swept_sphere(options, b.base.swept_sphere_radius(), dir, &mut support);
    support
}

/// Sphere support: the centre, since GJK treats a sphere as a swept point;
/// with the swept sphere, the surface point along `dir`.
#[must_use]
pub fn sphere_support(sphere: &Sphere, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    if options == SupportOptions::WithSweptSphere {
        (sphere.radius + sphere.base.swept_sphere_radius()) * normalized(dir)
    } else {
        Vec3s::zeros()
    }
}

/// Ellipsoid support: the surface point whose normal is `dir`.
#[must_use]
pub fn ellipsoid_support(ellipsoid: &Ellipsoid, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    let a2 = ellipsoid.radii[0] * ellipsoid.radii[0];
    let b2 = ellipsoid.radii[1] * ellipsoid.radii[1];
    let c2 = ellipsoid.radii[2] * ellipsoid.radii[2];
    let v = Vec3s::new(a2 * dir[0], b2 * dir[1], c2 * dir[2]);
    let d = v.dot(dir).sqrt();
    let mut support = v / d;
    add_swept_sphere(
        options,
        ellipsoid.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Capsule support: the end of the segment along `dir`, since GJK treats a capsule as
/// a swept segment; with the swept sphere, the surface point.
#[must_use]
pub fn capsule_support(capsule: &Capsule, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    let mut support = Vec3s::zeros();
    if dir[2] > DUMMY_PRECISION {
        support[2] = capsule.half_length;
    } else if dir[2] < -DUMMY_PRECISION {
        support[2] = -capsule.half_length;
    }
    if options == SupportOptions::WithSweptSphere {
        support += (capsule.radius + capsule.base.swept_sphere_radius()) * normalized(dir);
    }
    support
}

/// Cone support: the apex or a point of the base circle.
#[must_use]
pub fn cone_support(cone: &Cone, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    // Gives the cone a preferred side in edge cases.
    const INFLATE: f64 = 1.0 + 1e-10;
    let h = cone.half_length;
    let r = cone.radius;
    let mut support = Vec3s::zeros();
    if dir[0].abs() <= DUMMY_PRECISION && dir[1].abs() <= DUMMY_PRECISION {
        support[2] = if dir[2] > DUMMY_PRECISION {
            h
        } else {
            -INFLATE * h
        };
    } else {
        let mut zdist = dir[0] * dir[0] + dir[1] * dir[1];
        let len = zdist + dir[2] * dir[2];
        zdist = zdist.sqrt();
        let rad = r / zdist;
        let base = Vec3s::new(rad * dir[0], rad * dir[1], -h);
        support = if dir[2] <= 0.0 {
            base
        } else {
            let sin_a = r / (r * r + 4.0 * h * h).sqrt();
            if dir[2] > len.sqrt() * sin_a {
                Vec3s::new(0.0, 0.0, h)
            } else {
                base
            }
        };
    }
    add_swept_sphere(options, cone.base.swept_sphere_radius(), dir, &mut support);
    support
}

/// Cylinder support: a point of the rim of a cap, or of the side along `dir`.
#[must_use]
pub fn cylinder_support(cylinder: &Cylinder, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    // Gives the cylinder a preferred side in edge cases.
    const INFLATE: f64 = 1.0 + 1e-10;
    let mut half_h = cylinder.half_length;
    let mut r = cylinder.radius;
    let mut support = Vec3s::zeros();
    let dir_is_aligned_with_z = dir[0].abs() <= DUMMY_PRECISION && dir[1].abs() <= DUMMY_PRECISION;
    if dir_is_aligned_with_z {
        half_h *= INFLATE;
    }
    if dir[2] > DUMMY_PRECISION {
        support[2] = half_h;
    } else if dir[2] < -DUMMY_PRECISION {
        support[2] = -half_h;
    } else {
        r *= INFLATE;
    }
    if !dir_is_aligned_with_z {
        let head = normalized(&Vec3s::new(dir[0], dir[1], 0.0)) * r;
        support[0] = head[0];
        support[1] = head[1];
    }
    add_swept_sphere(
        options,
        cylinder.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Vertices of a convex, or none if it has no vertex storage.
fn convex_points(convex: &ConvexBase) -> &[Vec3s] {
    convex.points.as_deref().map_or(&[], Vec::as_slice)
}

/// Vertex index as a support hint.
fn hint_of(i: usize) -> i32 {
    i32::try_from(i).unwrap_or(i32::MAX)
}

/// Convex support with hill climbing over the vertex neighbours.
///
/// When the direction turned by more than about 25 degrees since the last call, the
/// search restarts from the best support warm start. Falls back to the linear search
/// if the convex has no neighbours.
pub fn convex_support_log(
    convex: &ConvexBase,
    dir: &Vec3s,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    const USE_WARM_START_THRESHOLD: f64 = 0.9;
    let Some(nn) = convex.neighbors.as_deref() else {
        return convex_support_linear(convex, dir, hint, data, options);
    };
    let dir_normalized = normalized(dir);
    let warm = &convex.support_warm_starts;
    if !is_zero(&data.last_dir)
        && !warm.points.is_empty()
        && data.last_dir.dot(&dir_normalized) < USE_WARM_START_THRESHOLD
    {
        let mut maxdot = warm.points[0].dot(dir);
        *hint = warm.indices[0];
        for (p, &i) in warm.points.iter().zip(&warm.indices).skip(1) {
            let dot = p.dot(dir);
            if dot > maxdot {
                maxdot = dot;
                *hint = i;
            }
        }
    }
    data.last_dir = dir_normalized;

    let pts = convex_points(convex);
    let num_points = convex.num_points as usize;
    let mut h = usize::try_from(*hint)
        .ok()
        .filter(|&h| h < num_points)
        .unwrap_or(0);
    let mut maxdot = pts[h].dot(dir);
    data.visited.clear();
    data.visited.resize(num_points, false);
    data.visited[h] = true;
    // When the first face is orthogonal to dir, all the dot products are equal,
    // yet the neighbours must be visited.
    let mut found = true;
    let mut loose_check = true;
    while found {
        found = false;
        for &ip in &nn[h] {
            let ip = ip as usize;
            if data.visited[ip] {
                continue;
            }
            data.visited[ip] = true;
            let dot = pts[ip].dot(dir);
            let mut better = false;
            if dot > maxdot {
                better = true;
                loose_check = false;
            } else if loose_check && {
                #[expect(
                    clippy::float_cmp,
                    reason = "exact ties keep the climb moving on flat faces"
                )]
                let tie = dot == maxdot;
                tie
            } {
                better = true;
            }
            if better {
                maxdot = dot;
                h = ip;
                found = true;
            }
        }
    }
    *hint = hint_of(h);
    let mut support = pts[h];
    add_swept_sphere(
        options,
        convex.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Convex support by checking every vertex.
pub fn convex_support_linear(
    convex: &ConvexBase,
    dir: &Vec3s,
    hint: &mut i32,
    _data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    let pts = convex_points(convex);
    let mut h = 0;
    let mut maxdot = pts[0].dot(dir);
    for (i, p) in pts
        .iter()
        .enumerate()
        .take(convex.num_points as usize)
        .skip(1)
    {
        let dot = p.dot(dir);
        if dot > maxdot {
            maxdot = dot;
            h = i;
        }
    }
    *hint = hint_of(h);
    let mut support = pts[h];
    add_swept_sphere(
        options,
        convex.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Convex support: hill climbing for large convexes with neighbours, else linear.
pub fn get_convex_support(
    convex: &ConvexBase,
    dir: &Vec3s,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    if convex.num_points as usize > ConvexBase::NUM_VERTICES_LARGE_CONVEX_THRESHOLD
        && convex.neighbors.is_some()
    {
        convex_support_log(convex, dir, hint, data, options)
    } else {
        convex_support_linear(convex, dir, hint, data, options)
    }
}

// ============================================================================
// Support sets
// ============================================================================

/// Point `p` of the shape frame as a 2D point of the support set's plane.
fn set_point(support_set: &SupportSet, p: &Vec3s) -> Vec2s {
    let q = support_set.tf.inverse_transform(p);
    Vec2s::new(q.x, q.y)
}

/// `p` plus the swept-sphere radius along `dir` if `options` asks for it.
fn with_swept(options: SupportOptions, radius: f64, dir: &Vec3s, p: Vec3s) -> Vec3s {
    if options == SupportOptions::WithSweptSphere {
        p + radius * dir
    } else {
        p
    }
}

/// Support set of `shape` in the frame of `support_set`, whose normal (its frame's
/// z-axis, negated if inverted) is the direction, in the shape's local frame.
///
/// Points within `tol` metres of the support plane belong to the set. Circular bases of
/// cones and cylinders are sampled with `num_sampled_supports` points. `hint` and `data`
/// warm-start convex polytopes. Half-spaces and planes have no support set.
pub fn get_support_set(
    shape: Option<ShapeRef<'_>>,
    support_set: &mut SupportSet,
    hint: &mut i32,
    num_sampled_supports: usize,
    tol: f64,
    options: SupportOptions,
) {
    let mut data = ShapeSupportData::default();
    if let Some(shape) = shape {
        get_shape_support_set(
            shape,
            support_set,
            hint,
            &mut data,
            num_sampled_supports,
            tol,
            options,
        );
    }
}

/// [`get_support_set`] along `dir`, in the local frame of the shape, which sets the
/// frame's orientation first.
pub fn get_support_set_along(
    shape: Option<ShapeRef<'_>>,
    dir: &Vec3s,
    support_set: &mut SupportSet,
    hint: &mut i32,
    num_sampled_supports: usize,
    tol: f64,
    options: SupportOptions,
) {
    support_set
        .tf
        .set_rotation(construct_orthonormal_basis_from_vector(dir));
    if let Some(s) = shape {
        // Only moves the hint.
        let _ = get_support(s, &support_set.get_normal(), hint, options);
    }
    get_support_set(shape, support_set, hint, num_sampled_supports, tol, options);
}

/// Support set of a shape whose frame is already set; see [`get_support_set`].
pub fn get_shape_support_set(
    shape: ShapeRef<'_>,
    support_set: &mut SupportSet,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    num_sampled_supports: usize,
    tol: f64,
    options: SupportOptions,
) {
    match shape {
        ShapeRef::Triangle(s) => triangle_support_set(s, support_set, tol, options),
        ShapeRef::Box(s) => box_support_set(s, support_set, data, tol, options),
        ShapeRef::Sphere(s) => {
            support_set.points_mut().clear();
            let support = sphere_support(s, &support_set.get_normal(), options);
            support_set.add_point(&support);
        }
        ShapeRef::Ellipsoid(s) => {
            support_set.points_mut().clear();
            let support = ellipsoid_support(s, &support_set.get_normal(), options);
            support_set.add_point(&support);
        }
        ShapeRef::Capsule(s) => capsule_support_set(s, support_set, tol, options),
        ShapeRef::Cone(s) => cone_support_set(s, support_set, num_sampled_supports, tol, options),
        ShapeRef::Cylinder(s) => {
            cylinder_support_set(s, support_set, num_sampled_supports, tol, options);
        }
        ShapeRef::Convex(s) => {
            if s.num_points as usize > ConvexBase::NUM_VERTICES_LARGE_CONVEX_THRESHOLD
                && s.neighbors.is_some()
            {
                convex_support_set_log(s, support_set, hint, data, tol, options);
            } else {
                convex_support_set_linear(s, support_set, hint, data, tol, options);
            }
        }
    }
}

/// Vertices of the triangle within `tol` of the support plane.
fn triangle_support_set(
    triangle: &TriangleP,
    support_set: &mut SupportSet,
    tol: f64,
    options: SupportOptions,
) {
    // Kept for parity: clearing also resets the frame, so the set is taken along the
    // z-axis of the triangle's frame.
    support_set.clear();
    let dir = support_set.get_normal();
    let support_value = triangle_support(triangle, &dir, SupportOptions::NoSweptSphere).dot(&dir);
    let radius = triangle.base.swept_sphere_radius();
    for p in [triangle.a, triangle.b, triangle.c] {
        if support_value - dir.dot(&p) < tol {
            support_set.add_point(&with_swept(options, radius, &dir, p));
        }
    }
}

/// Convex hull of the box corners within `tol` of the support plane.
fn box_support_set(
    bx: &Box,
    support_set: &mut SupportSet,
    data: &mut ShapeSupportData,
    tol: f64,
    options: SupportOptions,
) {
    let dir = support_set.get_normal();
    let support_value = box_support(bx, &dir, SupportOptions::NoSweptSphere).dot(&dir);
    let [x, y, z] = [bx.half_side[0], bx.half_side[1], bx.half_side[2]];
    let corners = [
        Vec3s::new(x, y, z),
        Vec3s::new(-x, y, z),
        Vec3s::new(-x, -y, z),
        Vec3s::new(x, -y, z),
        Vec3s::new(x, y, -z),
        Vec3s::new(-x, y, -z),
        Vec3s::new(-x, -y, -z),
        Vec3s::new(x, -y, -z),
    ];
    let radius = bx.base.swept_sphere_radius();
    data.polygon.clear();
    for corner in corners {
        if support_value - corner.dot(&dir) < tol {
            let p = set_point(support_set, &with_swept(options, radius, &dir, corner));
            data.polygon.push(p);
        }
    }
    compute_support_set_convex_hull(&mut data.polygon, support_set.points_mut());
}

/// Both ends of the capsule's side line along the direction if it is perpendicular to the
/// axis within `tol`, else the support point.
fn capsule_support_set(
    capsule: &Capsule,
    support_set: &mut SupportSet,
    tol: f64,
    options: SupportOptions,
) {
    support_set.points_mut().clear();
    let dir = support_set.get_normal();
    let support = capsule_support(capsule, &dir, SupportOptions::NoSweptSphere);
    let support_value = dir.dot(&(support + capsule.radius * dir));
    let (h, r) = (capsule.half_length, capsule.radius);
    let p1 = Vec3s::new(r * dir[0], r * dir[1], h);
    let p2 = Vec3s::new(r * dir[0], r * dir[1], -h);
    let ssr = capsule.base.swept_sphere_radius();
    if support_value - dir.dot(&p1) <= tol && support_value - dir.dot(&p2) <= tol {
        support_set.add_point(&with_swept(options, ssr, &dir, p1));
        support_set.add_point(&with_swept(options, ssr, &dir, p2));
    } else {
        support_set.add_point(&with_swept(options, ssr, &dir, support));
    }
}

/// `n` points evenly spaced on the circle of radius `r` at height `z`, from angle 0.
fn sample_circle(support_set: &mut SupportSet, n: usize, r: f64, z: f64, shift: &Vec3s) {
    #[expect(clippy::cast_precision_loss, reason = "sample counts are small")]
    let angle_increment = 2.0 * std::f64::consts::PI / (n as f64);
    for i in 0..n {
        #[expect(clippy::cast_precision_loss, reason = "sample counts are small")]
        let theta = (i as f64) * angle_increment;
        let p = Vec3s::new(r * theta.cos(), r * theta.sin(), z) + shift;
        support_set.add_point(&p);
    }
}

/// The sampled base if the direction is along the cone's axis within `tol`, else the apex
/// and the base point that lie within `tol` of the support plane.
fn cone_support_set(
    cone: &Cone,
    support_set: &mut SupportSet,
    num_sampled_supports: usize,
    tol: f64,
    options: SupportOptions,
) {
    support_set.points_mut().clear();
    let dir = support_set.get_normal();
    let support_value = cone_support(cone, &dir, SupportOptions::NoSweptSphere).dot(&dir);
    // Two opposite points of the base circle both within tol of the support plane put
    // the whole circle within tol.
    let r = cone.radius;
    let z = -cone.half_length;
    let p1 = Vec3s::new(r * dir[0], r * dir[1], z);
    let p2 = Vec3s::new(-r * dir[0], -r * dir[1], z);
    let ssr = cone.base.swept_sphere_radius();
    if support_value - dir.dot(&p1) <= tol && support_value - dir.dot(&p2) <= tol {
        let shift = with_swept(options, ssr, &dir, Vec3s::zeros());
        sample_circle(support_set, num_sampled_supports, r, z, &shift);
    } else {
        let cone_tip = Vec3s::new(0.0, 0.0, cone.half_length);
        if support_value - dir.dot(&cone_tip) <= tol {
            support_set.add_point(&with_swept(options, ssr, &dir, cone_tip));
        }
        let point_on_cone_base = Vec3s::new(cone.radius * dir[0], cone.radius * dir[1], z);
        if support_value - dir.dot(&point_on_cone_base) <= tol {
            support_set.add_point(&with_swept(options, ssr, &dir, point_on_cone_base));
        }
    }
}

/// The sampled base facing the direction if it is along the axis within `tol`, else the
/// points of both bases that lie within `tol` of the support plane.
fn cylinder_support_set(
    cylinder: &Cylinder,
    support_set: &mut SupportSet,
    num_sampled_supports: usize,
    tol: f64,
    options: SupportOptions,
) {
    support_set.points_mut().clear();
    let dir = support_set.get_normal();
    let support_value = cylinder_support(cylinder, &dir, SupportOptions::NoSweptSphere).dot(&dir);
    let r = cylinder.radius;
    let z = if dir[2] <= 0.0 {
        -cylinder.half_length
    } else {
        cylinder.half_length
    };
    let p1 = Vec3s::new(r * dir[0], r * dir[1], z);
    let p2 = Vec3s::new(-r * dir[0], -r * dir[1], z);
    let ssr = cylinder.base.swept_sphere_radius();
    if support_value - dir.dot(&p1) <= tol && support_value - dir.dot(&p2) <= tol {
        let shift = with_swept(options, ssr, &dir, Vec3s::zeros());
        sample_circle(support_set, num_sampled_supports, r, z, &shift);
    } else {
        for z in [-cylinder.half_length, cylinder.half_length] {
            let p = Vec3s::new(cylinder.radius * dir[0], cylinder.radius * dir[1], z);
            if support_value - dir.dot(&p) <= tol {
                support_set.add_point(&with_swept(options, ssr, &dir, p));
            }
        }
    }
}

/// Convex hull of the vertices within `tol` of the support plane, checking every vertex.
fn convex_support_set_linear(
    convex: &ConvexBase,
    support_set: &mut SupportSet,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    tol: f64,
    options: SupportOptions,
) {
    let dir = support_set.get_normal();
    let support = get_convex_support(convex, &dir, hint, data, SupportOptions::NoSweptSphere);
    let support_value = dir.dot(&support);
    let radius = convex.base.swept_sphere_radius();
    data.polygon.clear();
    for point in convex_points(convex) {
        if support_value - dir.dot(point) <= tol {
            let p = set_point(support_set, &with_swept(options, radius, &dir, *point));
            data.polygon.push(p);
        }
    }
    compute_support_set_convex_hull(&mut data.polygon, support_set.points_mut());
}

/// Convex hull of the vertices within `tol` of the support plane, found depth first over
/// the neighbours from the support vertex.
fn convex_support_set_log(
    convex: &ConvexBase,
    support_set: &mut SupportSet,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    tol: f64,
    options: SupportOptions,
) {
    let dir = support_set.get_normal();
    let support = convex_support_log(convex, &dir, hint, data, SupportOptions::NoSweptSphere);
    let Some(neighbors) = convex.neighbors.as_deref() else {
        return convex_support_set_linear(convex, support_set, hint, data, tol, options);
    };
    let support_value = support.dot(&dir);
    let points = convex_points(convex);
    let radius = convex.base.swept_sphere_radius();
    // The log support search sized `visited` to the vertices.
    data.visited.fill(false);
    data.polygon.clear();
    let enter = |v: usize, data: &mut ShapeSupportData| {
        if data.visited[v] {
            return false;
        }
        data.visited[v] = true;
        if support_value - points[v].dot(&dir) > tol {
            return false;
        }
        let p = set_point(support_set, &with_swept(options, radius, &dir, points[v]));
        data.polygon.push(p);
        true
    };
    // Depth-first recursion as an explicit stack of (vertex, next neighbour).
    let start = usize::try_from(*hint).unwrap_or(0);
    let mut stack = Vec::new();
    if enter(start, data) {
        stack.push((start, 0));
    }
    while let Some((v, k)) = stack.last_mut() {
        let next = neighbors[*v].get(*k).copied();
        *k += 1;
        match next {
            Some(n) => {
                let n = n as usize;
                if enter(n, data) {
                    stack.push((n, 0));
                }
            }
            None => {
                stack.pop();
            }
        }
    }
    compute_support_set_convex_hull(&mut data.polygon, support_set.points_mut());
}

/// Counter-clockwise convex hull of the 2D points `cloud`, which it reorders, into
/// `cvx_hull`; colinear and repeated points are dropped.
pub fn compute_support_set_convex_hull(cloud: &mut [Vec2s], cvx_hull: &mut Vec<Vec2s>) {
    cvx_hull.clear();
    if cloud.len() <= 2 {
        cvx_hull.extend_from_slice(cloud);
        return;
    }
    let det =
        |a: &Vec2s, b: &Vec2s, c: &Vec2s| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if cloud.len() == 3 {
        // Lowest y first, then counter-clockwise.
        if cloud[0].y > cloud[1].y {
            cloud.swap(0, 1);
        }
        if cloud[0].y > cloud[2].y {
            cloud.swap(0, 2);
        }
        if det(&cloud[0], &cloud[1], &cloud[2]) < 0.0 {
            cloud.swap(1, 2);
        }
        cvx_hull.extend_from_slice(cloud);
        return;
    }

    // Graham scan from the first point of lowest y.
    let mut support_idx = 0;
    let mut support_val = cloud[0].y;
    for (i, p) in cloud.iter().enumerate().skip(1) {
        if p.y < support_val {
            support_val = p.y;
            support_idx = i;
        }
    }
    cloud.swap(0, support_idx);
    let v = cloud[0];
    cvx_hull.push(v);
    // By angle around v; colinear or equal points nearest first.
    stable_sort_by(&mut cloud[1..], &|p1: &Vec2s, p2: &Vec2s| {
        let d = (p1.x - v.x) * (p2.y - v.y) - (p1.y - v.y) * (p2.x - v.x);
        if d.abs() <= DUMMY_PRECISION {
            return (p1 - v).norm_squared() <= (p2 - v).norm_squared();
        }
        d > 0.0
    });
    // A dummy precision keeps colinear and equal points out of the hull.
    let is_right_sided = |p1: &Vec2s, p2: &Vec2s, p3: &Vec2s| det(p1, p2, p3) > DUMMY_PRECISION;
    let mut cloud_beginning_idx = 1;
    while cvx_hull.len() < 3 && cloud_beginning_idx < cloud.len() {
        let vec = cloud[cloud_beginning_idx];
        if let Some(last) = cvx_hull.last()
            && (last - vec).norm_squared() > f64::EPSILON
        {
            cvx_hull.push(vec);
        }
        cloud_beginning_idx += 1;
    }
    for vec in &cloud[cloud_beginning_idx..] {
        while cvx_hull.len() > 1
            && !is_right_sided(
                &cvx_hull[cvx_hull.len() - 2],
                &cvx_hull[cvx_hull.len() - 1],
                vec,
            )
        {
            cvx_hull.pop();
        }
        cvx_hull.push(*vec);
    }
}

/// Sorts `v` with the comparisons of the GNU C++ library's `std::stable_sort`: each half
/// merge sorted from insertion-sorted runs of 7, then the halves merged.
///
/// The hull's "less" predicate is true both ways for ties and not transitive when points
/// lie on both sides of the first point, so only this exact sequence of comparisons gives
/// the same order, and thus the same hull.
fn stable_sort_by<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], less: &F) {
    let len = v.len();
    let mid = len.div_ceil(2);
    let mut buf = Vec::with_capacity(mid);
    merge_sort_with_buffer(&mut v[..mid], &mut buf, less);
    merge_sort_with_buffer(&mut v[mid..], &mut buf, less);
    buf.clear();
    if mid <= len - mid {
        // Forward merge of the first half, moved to the buffer, with the second half.
        buf.extend_from_slice(&v[..mid]);
        let (mut i, mut j) = (0, mid);
        while i < buf.len() && j < len {
            if less(&v[j], &buf[i]) {
                v[i + j - mid] = v[j];
                j += 1;
            } else {
                v[i + j - mid] = buf[i];
                i += 1;
            }
        }
        let k = i + j - mid;
        v[k..k + buf.len() - i].copy_from_slice(&buf[i..]);
        return;
    }
    // Backward merge of the first half with the second half, moved to the buffer.
    buf.extend_from_slice(&v[mid..]);
    let Some(mut j) = buf.len().checked_sub(1) else {
        return;
    };
    let (mut i, mut k) = (mid - 1, len);
    loop {
        k -= 1;
        if less(&buf[j], &v[i]) {
            v[k] = v[i];
            if i == 0 {
                v[k - j - 1..k].copy_from_slice(&buf[..=j]);
                return;
            }
            i -= 1;
        } else {
            v[k] = buf[j];
            if j == 0 {
                return;
            }
            j -= 1;
        }
    }
}

/// Insertion sorts runs of 7, then merges runs of doubling length back and forth between
/// `v` and `buf`.
fn merge_sort_with_buffer<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], buf: &mut Vec<T>, less: &F) {
    const CHUNK: usize = 7;
    for chunk in v.chunks_mut(CHUNK) {
        insertion_sort_by(chunk, less);
    }
    buf.clear();
    buf.extend_from_slice(v);
    let mut step = CHUNK;
    while step < v.len() {
        merge_sort_loop(v, buf, step, less);
        step *= 2;
        merge_sort_loop(buf, v, step, less);
        step *= 2;
    }
}

/// Merges the consecutive runs of length `step` of `src` pairwise into `dst`.
fn merge_sort_loop<T: Copy, F: Fn(&T, &T) -> bool>(
    src: &[T],
    dst: &mut [T],
    step: usize,
    less: &F,
) {
    let len = src.len();
    let mut f = 0;
    while len - f >= 2 * step {
        move_merge(
            &src[f..f + step],
            &src[f + step..f + 2 * step],
            &mut dst[f..f + 2 * step],
            less,
        );
        f += 2 * step;
    }
    let s = step.min(len - f);
    move_merge(&src[f..f + s], &src[f + s..len], &mut dst[f..len], less);
}

/// Merges `first` and `second` into `out`, taking from `second` when its element is
/// "less".
fn move_merge<T: Copy, F: Fn(&T, &T) -> bool>(first: &[T], second: &[T], out: &mut [T], less: &F) {
    let (mut i, mut j) = (0, 0);
    while i < first.len() && j < second.len() {
        if less(&second[j], &first[i]) {
            out[i + j] = second[j];
            j += 1;
        } else {
            out[i + j] = first[i];
            i += 1;
        }
    }
    let rest = first.len() + j;
    out[i + j..rest].copy_from_slice(&first[i..]);
    out[rest..].copy_from_slice(&second[j..]);
}

/// Insertion sort that moves an element before every element it is "less" than.
fn insertion_sort_by<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], less: &F) {
    for i in 1..v.len() {
        let val = v[i];
        if less(&val, &v[0]) {
            v.copy_within(0..i, 1);
            v[0] = val;
        } else {
            let mut j = i;
            while less(&val, &v[j - 1]) {
                v[j] = v[j - 1];
                j -= 1;
            }
            v[j] = val;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::shape::Neighbors;

    const NO: SupportOptions = SupportOptions::NoSweptSphere;
    const WITH: SupportOptions = SupportOptions::WithSweptSphere;

    #[test]
    #[expect(clippy::many_single_char_names, reason = "one letter per shape")]
    fn primitive_supports() {
        let d = Vec3s::new(1.0, -2.0, 0.5);
        let b = Box::new(1.0, 2.0, 3.0);
        assert_eq!(
            box_support(&b, &d, NO),
            Vec3s::new(0.5, -(1.0 + 1e-10), 1.5)
        );
        assert_eq!(sphere_support(&Sphere::new(2.0), &d, NO), Vec3s::zeros());
        let s = sphere_support(&Sphere::new(2.0), &d, WITH);
        assert!((s.norm() - 2.0).abs() < 1e-15 && s.dot(&d) > 0.0);
        let c = capsule_support(&Capsule::new(0.5, 2.0), &d, NO);
        assert_eq!(c, Vec3s::new(0.0, 0.0, 1.0));
        let e = ellipsoid_support(&Ellipsoid::new(1.0, 2.0, 3.0), &Vec3s::x(), NO);
        assert_eq!(e, Vec3s::x());
        let t = TriangleP::new(Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert_eq!(triangle_support(&t, &d, NO), Vec3s::x());
        let cone = Cone::new(1.0, 2.0);
        assert_eq!(cone_support(&cone, &Vec3s::z(), NO), Vec3s::z());
        assert_eq!(
            cone_support(&cone, &-Vec3s::x(), NO),
            Vec3s::new(-1.0, 0.0, -1.0)
        );
        let cyl = Cylinder::new(1.0, 2.0);
        assert_eq!(
            cylinder_support(&cyl, &Vec3s::new(0.0, 2.0, 1.0), NO),
            Vec3s::new(0.0, 1.0, 1.0)
        );
        assert_eq!(
            cylinder_support(&cyl, &Vec3s::x(), NO),
            Vec3s::new(1.0 + 1e-10, 0.0, 0.0)
        );
    }

    #[test]
    fn swept_sphere_adds_radius() {
        let mut b = Box::new(2.0, 2.0, 2.0);
        b.base.set_swept_sphere_radius(0.5).unwrap();
        assert_eq!(
            box_support(&b, &Vec3s::x(), WITH),
            Vec3s::new(1.5, 0.0, 0.0)
        );
        let mut hint = 0;
        assert_eq!(
            get_support(ShapeRef::Box(&b), &Vec3s::x(), &mut hint, NO),
            Vec3s::new(1.0, 0.0, 0.0)
        );
        assert_eq!(ShapeRef::from(&b).swept_sphere_radius(), 0.5);
    }

    /// Bipyramid over a regular `n`-gon, with its vertex neighbours.
    pub(crate) fn bipyramid(n: u32) -> ConvexBase {
        let mut pts = Vec::new();
        let mut nn = Neighbors {
            offsets: vec![0],
            indices: Vec::new(),
        };
        let mut push = |list: &[u32]| {
            nn.indices.extend_from_slice(list);
            nn.offsets.push(u32::try_from(nn.indices.len()).unwrap());
        };
        for i in 0..n {
            let a = f64::from(i) * std::f64::consts::TAU / f64::from(n);
            pts.push(Vec3s::new(a.cos(), a.sin(), 0.0));
            push(&[(i + 1) % n, (i + n - 1) % n, n, n + 1]);
        }
        pts.push(Vec3s::z());
        pts.push(-Vec3s::z());
        let ring: Vec<u32> = (0..n).collect();
        push(&ring);
        push(&ring);
        ConvexBase {
            num_points: n + 2,
            points: Some(Arc::new(pts)),
            neighbors: Some(Arc::new(nn)),
            ..ConvexBase::default()
        }
    }

    #[test]
    fn convex_log_matches_linear() {
        let mut c = bipyramid(40);
        c.build_support_warm_start();
        assert_eq!(
            c.support_warm_starts.points.len(),
            ConvexBase::NUM_SUPPORT_WARM_STARTS
        );
        let mut data = ShapeSupportData::default();
        let mut hint_log = 0;
        for k in 0..50 {
            let a = f64::from(k) * 0.7;
            let d = Vec3s::new(a.cos(), a.sin(), (0.3 * a).sin() * 0.2);
            let mut hint_lin = 0;
            let lin = convex_support_linear(&c, &d, &mut hint_lin, &mut data, NO);
            let log = convex_support_log(&c, &d, &mut hint_log, &mut data, NO);
            assert_eq!(lin.dot(&d), log.dot(&d));
        }
        let mut hint = 0;
        let s = get_support(ShapeRef::Convex(&c), &-Vec3s::z(), &mut hint, NO);
        assert_eq!((s, hint), (-Vec3s::z(), 41));
    }

    #[test]
    fn helpers_follow_eigen() {
        assert_eq!(normalized(&Vec3s::zeros()), Vec3s::zeros());
        assert!(is_zero(&Vec3s::new(1e-13, 0.0, -1e-12)));
        assert!(!is_zero(&Vec3s::new(2e-12, 0.0, 0.0)));
    }

    #[test]
    fn convex_hull_drops_inner_and_repeated_points() {
        let pt = Vec2s::new;
        let mut cloud = vec![
            pt(1.0, 1.0),
            pt(0.0, 0.0),
            pt(0.5, 0.5),
            pt(1.0, 0.0),
            pt(0.0, 1.0),
            pt(1.0, 0.0),
            pt(0.5, 0.0),
        ];
        let mut hull = Vec::new();
        compute_support_set_convex_hull(&mut cloud, &mut hull);
        assert_eq!(
            hull,
            [pt(0.0, 0.0), pt(1.0, 0.0), pt(1.0, 1.0), pt(0.0, 1.0)]
        );
        let mut tri = vec![pt(0.0, 1.0), pt(1.0, 0.0), pt(0.0, 0.0)];
        compute_support_set_convex_hull(&mut tri, &mut hull);
        assert_eq!(hull, [pt(1.0, 0.0), pt(0.0, 1.0), pt(0.0, 0.0)]);
    }

    #[test]
    fn convex_hull_sorts_ties_as_gnu_stable_sort() {
        // Points on both sides of the first point on its row make the angle order cyclic;
        // the expected hulls are those the GNU C++ `std::stable_sort` gives.
        let cloud = |xy: &[(f64, f64)]| -> Vec<Vec2s> {
            xy.iter().map(|&(x, y)| Vec2s::new(x, y)).collect()
        };
        let mut hull = Vec::new();
        let mut small = cloud(&[
            (0.0, 2.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (-1.0, 0.0),
            (-2.0, 0.0),
            (0.0, 0.0),
            (2.0, 2.0),
            (1.0, 1.0),
            (-2.0, 2.0),
            (1.0, 0.0),
        ]);
        compute_support_set_convex_hull(&mut small, &mut hull);
        let want = cloud(&[
            (-1.0, 0.0),
            (0.0, 0.0),
            (1.0, 0.0),
            (2.0, 2.0),
            (-2.0, 2.0),
            (-2.0, 0.0),
        ]);
        assert_eq!(hull, want);
        // Over 14 points to sort, so runs are merged within each half.
        let mut large = cloud(&[
            (-3.0, 2.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 2.0),
            (0.0, 1.0),
            (1.0, 2.0),
            (2.0, 0.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
            (0.0, 2.0),
            (-3.0, 1.0),
            (-2.0, 2.0),
            (1.0, 0.0),
            (-2.0, 0.0),
            (2.0, 1.0),
            (0.0, 1.0),
        ]);
        compute_support_set_convex_hull(&mut large, &mut hull);
        let want = cloud(&[
            (0.0, 0.0),
            (1.0, 0.0),
            (2.0, 0.0),
            (2.0, 1.0),
            (1.0, 2.0),
            (-3.0, 2.0),
            (-3.0, 1.0),
            (-2.0, 0.0),
        ]);
        assert_eq!(hull, want);
    }

    #[test]
    fn support_sets_of_primitives() {
        let along = |dir: Vec3s| {
            let mut set = SupportSet::default();
            set.tf
                .set_rotation(construct_orthonormal_basis_from_vector(&dir));
            set
        };
        let mut data = ShapeSupportData::default();
        let mut hint = 0;
        let mut set = along(Vec3s::z());
        let bx = Box::new(1.0, 2.0, 3.0);
        get_shape_support_set((&bx).into(), &mut set, &mut hint, &mut data, 6, 1e-3, NO);
        assert_eq!(set.size(), 4);
        let mut set = along(Vec3s::x());
        let capsule = Capsule::new(0.5, 2.0);
        get_shape_support_set(
            (&capsule).into(),
            &mut set,
            &mut hint,
            &mut data,
            6,
            1e-3,
            NO,
        );
        assert_eq!(set.size(), 2);
        let mut set = along(-Vec3s::z());
        let cone = Cone::new(0.5, 1.0);
        get_shape_support_set((&cone).into(), &mut set, &mut hint, &mut data, 7, 1e-3, NO);
        assert_eq!(set.size(), 7);
        let mut set = along(Vec3s::z());
        get_shape_support_set((&cone).into(), &mut set, &mut hint, &mut data, 7, 1e-3, NO);
        assert_eq!(set.size(), 1);
        let cylinder = Cylinder::new(0.5, 1.0);
        let mut set = along(Vec3s::y());
        get_shape_support_set(
            (&cylinder).into(),
            &mut set,
            &mut hint,
            &mut data,
            7,
            1e-3,
            WITH,
        );
        assert_eq!(set.size(), 2);
        let sphere = Sphere::new(1.0);
        get_support_set(Some((&sphere).into()), &mut set, &mut hint, 6, 1e-3, NO);
        assert_eq!(set.size(), 1);
        let tri = TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        get_support_set_along(
            Some((&tri).into()),
            &Vec3s::z(),
            &mut set,
            &mut hint,
            6,
            1e-3,
            NO,
        );
        assert_eq!(set.size(), 3);
        get_support_set(None, &mut set, &mut hint, 6, 1e-3, NO);
        assert_eq!(set.size(), 3);
    }

    #[test]
    fn convex_support_set_log_matches_linear() {
        let mut convex = bipyramid(40);
        let sets = [true, false].map(|with_neighbors| {
            if !with_neighbors {
                convex.neighbors = None;
            }
            let mut set = SupportSet::default();
            let dir = Vec3s::new(1.0, 0.0, 1.0).normalize();
            set.tf
                .set_rotation(construct_orthonormal_basis_from_vector(&dir));
            let (mut hint, mut data) = (0, ShapeSupportData::default());
            get_shape_support_set((&convex).into(), &mut set, &mut hint, &mut data, 6, 0.1, NO);
            set
        });
        assert!(sets[0].size() >= 4);
        assert_eq!(sets[0], sets[1]);
    }
}
