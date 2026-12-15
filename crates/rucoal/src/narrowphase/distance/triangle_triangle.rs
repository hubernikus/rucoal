//! Distance between two triangles.

use crate::math::{GjkInitialGuess, SupportFuncGuess, Transform3s, Vec3s};
use crate::narrowphase::gjk::{EpaStatus, GjkStatus};
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::narrowphase::minkowski_difference::MinkowskiDiff;
use crate::narrowphase::support_functions::SupportOptions;
use crate::shape::TriangleP;

/// Signed distance between two triangles with GJK, returned as `(distance, p1, p2, normal)`
/// with `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`.
///
/// On collision the distance is minus [`compute_penetration`], and the normal that of `s1`.
/// Swept-sphere radii are ignored. The run updates the cached guesses of `solver`; EPA
/// does not run.
#[must_use]
pub fn triangle_triangle_distance(
    s1: &TriangleP,
    tf1: &Transform3s,
    s2: &TriangleP,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let t1 = TriangleP::new(
        tf1.transform(&s1.a),
        tf1.transform(&s1.b),
        tf1.transform(&s1.c),
    );
    let t2 = TriangleP::new(
        tf2.transform(&s2.a),
        tf2.transform(&s2.b),
        tf2.transform(&s2.c),
    );

    let mut md =
        MinkowskiDiff::new_identity((&t1).into(), (&t2).into(), SupportOptions::NoSweptSphere);
    solver
        .gjk
        .reset(solver.gjk_max_iterations, solver.gjk_tolerance);

    let guess =
        if solver.gjk_initial_guess == GjkInitialGuess::CachedGuess || solver.enable_cached_guess {
            solver.cached_guess
        } else {
            (t1.a + t1.b + t1.c - t2.a - t2.b - t2.c) / 3.0
        };
    solver.epa.status = EpaStatus::DidNotRun;

    let gjk_status = solver
        .gjk
        .evaluate(&mut md, &guess, &SupportFuncGuess::zeros());

    solver.cached_guess = solver.gjk.get_guess_from_simplex();
    solver.support_func_cached_guess = solver.gjk.support_hint;

    let (p1, p2, mut normal) = solver.gjk.get_witness_points_and_normal(&md);
    let mut distance = solver.gjk.distance;
    if gjk_status == GjkStatus::Collision {
        let (depth, n) = compute_penetration(&t1.a, &t1.b, &t1.c, &t2.a, &t2.b, &t2.c);
        distance = -depth;
        normal = n;
    }
    (distance, p1, p2, normal)
}

/// Upper bound of the penetration depth of triangle `(q1, q2, q3)` into triangle
/// `(p1, p2, p3)`, both in the world frame, returned as `(depth, normal)`.
///
/// The normal is the unit normal of the first triangle; the depth is how far the second
/// triangle must move along it to be collision free.
#[must_use]
pub fn compute_penetration(
    p1: &Vec3s,
    p2: &Vec3s,
    p3: &Vec3s,
    q1: &Vec3s,
    q2: &Vec3s,
    q3: &Vec3s,
) -> (f64, Vec3s) {
    let u = (p2 - p1).cross(&(p3 - p1));
    let normal = u.try_normalize(0.0).unwrap_or(u);
    let depth1 = (p1 - q1).dot(&normal);
    let depth2 = (p1 - q2).dot(&normal);
    let depth3 = (p1 - q3).dot(&normal);
    (depth1.max(depth2.max(depth3)), normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separated_triangles_are_apart_along_z() {
        let t = TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        let up = Transform3s::from_translation(Vec3s::new(0.1, 0.1, 0.5));
        let (d, p1, p2, n) = triangle_triangle_distance(
            &t,
            &Transform3s::identity(),
            &t,
            &up,
            &mut GjkSolver::default(),
        );
        assert!((d - 0.5).abs() < 1e-12);
        assert!((p2 - p1 - 0.5 * Vec3s::z()).norm() < 1e-12);
        assert!((n - Vec3s::z()).norm() < 1e-12);
    }

    #[test]
    fn penetration_is_deepest_vertex_along_first_normal() {
        let (p1, p2, p3) = (Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        let q1 = Vec3s::new(0.2, 0.2, -0.3);
        let q2 = Vec3s::new(0.2, 0.2, 0.5);
        let q3 = Vec3s::new(0.1, 0.3, -0.1);
        let (depth, normal) = compute_penetration(&p1, &p2, &p3, &q1, &q2, &q3);
        assert_eq!(normal, Vec3s::z());
        assert!((depth - 0.3).abs() < 1e-15);
    }
}
