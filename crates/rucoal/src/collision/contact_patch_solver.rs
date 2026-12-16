//! Contact patch of two convex shapes: the support set of each shape along the contact
//! normal, one clipped by the other in the separating plane.

use std::mem::take;

use super::collision_data::Contact;
use super::contact_patch::{
    ContactPatch, ContactPatchRequest, PatchDirection, SupportSet,
    construct_contact_patch_frame_from_contact, is_strictly_convex, reserve_total,
};
use crate::math::{DUMMY_PRECISION, SupportFuncGuess, Transform3s, Vec2s};
use crate::narrowphase::support_functions::{
    ShapeRef, ShapeSupportData, SupportOptions, get_shape_support_set,
};
use crate::shape::ConvexBase;

/// Computes contact patches as the intersection of the two shapes' support sets in the
/// contact normal's direction (`+n` for the first shape, `-n` for the second), clipped
/// with the Sutherland-Hodgman algorithm.
///
/// This is not the support set of the Minkowski difference.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactPatchSolver {
    /// Points sampled on the circular bases of cones and cylinders.
    pub num_samples_curved_shapes: usize,
    /// Distance in metres below which a shape point counts as on the separating plane.
    pub patch_tolerance: f64,
    /// Temporary support data of each shape.
    pub supports_data: [ShapeSupportData; 2],
    /// Support warm starts of each shape.
    pub support_guess: SupportFuncGuess,
    /// Support set of the first shape; invalid after a patch computation.
    pub support_set_shape1: SupportSet,
    /// Support set of the second shape; invalid after a patch computation.
    pub support_set_shape2: SupportSet,
    /// Next iterate of the clipping.
    pub support_set_buffer: SupportSet,
    /// Which points of the clipped polygon are in the current iterate.
    pub added_to_patch: Vec<bool>,
}

impl Default for ContactPatchSolver {
    fn default() -> Self {
        Self::new(&ContactPatchRequest::new(
            1,
            ContactPatch::DEFAULT_PREALLOCATED_SIZE,
            1e-3,
        ))
    }
}

impl ContactPatchSolver {
    /// Points reserved in each support set at least.
    pub const DEFAULT_NUM_PREALLOCATED_SUPPORTS: usize = 16;

    /// Solver set up for `request`.
    #[must_use]
    pub fn new(request: &ContactPatchRequest) -> Self {
        let mut solver = Self {
            num_samples_curved_shapes: 0,
            patch_tolerance: 0.0,
            supports_data: Default::default(),
            support_guess: SupportFuncGuess::zeros(),
            support_set_shape1: SupportSet::default(),
            support_set_shape2: SupportSet::default(),
            support_set_buffer: SupportSet::default(),
            added_to_patch: Vec::new(),
        };
        solver.set(request);
        solver
    }

    /// Sets the sampling and tolerance from `request` and reserves the support sets.
    pub fn set(&mut self, request: &ContactPatchRequest) {
        // Support sets hold every support before their convex hull is taken, so they
        // need more room than a patch.
        let num_preallocated_supports =
            Self::DEFAULT_NUM_PREALLOCATED_SUPPORTS.max(2 * request.num_samples_curved_shapes());
        reserve_total(
            self.support_set_shape1.points_mut(),
            num_preallocated_supports,
        );
        self.support_set_shape1.direction = PatchDirection::Default;
        reserve_total(
            self.support_set_buffer.points_mut(),
            num_preallocated_supports,
        );
        reserve_total(
            self.support_set_shape2.points_mut(),
            num_preallocated_supports,
        );
        self.support_set_shape2.direction = PatchDirection::Inverted;
        self.num_samples_curved_shapes = request.num_samples_curved_shapes();
        self.patch_tolerance = request.patch_tolerance();
    }

    /// Sets the support warm starts of both shapes.
    pub const fn set_support_guess(&mut self, guess: SupportFuncGuess) {
        self.support_guess = guess;
    }

    /// Patch of `s1` at `tf1` and `s2` at `tf2` from `contact` (computed for them): the
    /// intersection of the plane through `contact.pos` normal to `contact.normal` with
    /// both shapes.
    pub fn compute_patch(
        &mut self,
        s1: ShapeRef<'_>,
        tf1: &Transform3s,
        s2: ShapeRef<'_>,
        tf2: &Transform3s,
        contact: &Contact,
        contact_patch: &mut ContactPatch,
    ) {
        construct_contact_patch_frame_from_contact(contact, contact_patch);
        contact_patch.points_mut().clear();
        if is_strictly_convex(s1) || is_strictly_convex(s2) {
            // The support set in any direction is one point: the contact point.
            contact_patch.add_point(&contact.pos);
            return;
        }

        // Support sets of both shapes, counter-clockwise polygons as the clipping needs.
        self.reset(s1, tf1, s2, tf2, contact_patch);
        get_shape_support_set(
            s1,
            &mut self.support_set_shape1,
            &mut self.support_guess[0],
            &mut self.supports_data[0],
            self.num_samples_curved_shapes,
            self.patch_tolerance,
            SupportOptions::NoSweptSphere,
        );
        get_shape_support_set(
            s2,
            &mut self.support_set_shape2,
            &mut self.support_guess[1],
            &mut self.supports_data[1],
            self.num_samples_curved_shapes,
            self.patch_tolerance,
            SupportOptions::NoSweptSphere,
        );

        if self.support_set_shape1.size() <= 1 || self.support_set_shape2.size() <= 1 {
            contact_patch.add_point(&contact.pos);
            return;
        }

        if self.support_set_shape1.size() == 2 && self.support_set_shape2.size() == 2 {
            Self::segment_segment(
                self.support_set_shape1.points(),
                self.support_set_shape2.points(),
                contact,
                contact_patch,
            );
            return;
        }

        self.clip(contact, contact_patch);
    }

    /// Sutherland-Hodgman: the support set with more vertices, at least a triangle, clips
    /// the other, which may be a segment; the result goes to the patch.
    fn clip(&mut self, contact: &Contact, contact_patch: &mut ContactPatch) {
        let eps = DUMMY_PRECISION;
        // The result has at most n1 + n2 points.
        let max_result_size = self.support_set_shape1.size() + self.support_set_shape2.size();
        if self.added_to_patch.len() < max_result_size {
            self.added_to_patch = vec![false; max_result_size];
        }
        let shape1_clips = self.support_set_shape1.size() >= self.support_set_shape2.size();
        let (mut current, clipper) = if shape1_clips {
            (
                take(self.support_set_shape2.points_mut()),
                take(self.support_set_shape1.points_mut()),
            )
        } else {
            (
                take(self.support_set_shape1.points_mut()),
                take(self.support_set_shape2.points_mut()),
            )
        };
        let mut previous = take(self.support_set_buffer.points_mut());
        let clipper_size = clipper.len();
        for i in 0..clipper_size {
            // `previous` is the last iterate; `current` gets it clipped by edge i.
            std::mem::swap(&mut previous, &mut current);
            current.clear();
            let a = clipper[i];
            let b = clipper[(i + 1) % clipper_size];
            let ab = b - a;
            let det = |p: &Vec2s| {
                let ap = p - a;
                ab.x * ap.y - ab.y * ap.x
            };
            if previous.len() == 2 {
                // Segment clipped by a polygon.
                let (p1, p2) = (previous[0], previous[1]);
                let (det1, det2) = (det(&p1), det(&p2));
                if det1 < 0.0 && det2 < 0.0 {
                    // Both outside: no intersection.
                    break;
                }
                if det1 >= 0.0 && det2 >= 0.0 {
                    current.clone_from(&previous);
                    continue;
                }
                let (inside, d) = if det1 >= 0.0 { (p1, det1) } else { (p2, det2) };
                current.push(inside);
                if d > eps {
                    current.push(Self::compute_line_segment_intersection(&a, &b, &p1, &p2));
                    continue;
                }
                // Only the inside point touches the clipper.
                break;
            }
            // Polygon clipped by a polygon.
            let previous_size = previous.len();
            if self.added_to_patch.len() < previous_size {
                self.added_to_patch.resize(previous_size, false);
            }
            self.added_to_patch.fill(false);
            for j in 0..previous_size {
                let p1 = previous[j];
                let p2 = previous[(j + 1) % previous_size];
                let (det1, det2) = (det(&p1), det(&p2));
                if det1 < 0.0 && det2 < 0.0 {
                    continue;
                }
                let mut add = |k: usize, p: Vec2s, current: &mut Vec<Vec2s>| {
                    if !self.added_to_patch[k] {
                        current.push(p);
                        self.added_to_patch[k] = true;
                    }
                };
                if det1 >= 0.0 && det2 >= 0.0 {
                    add(j, p1, &mut current);
                    continue;
                }
                if det1 >= 0.0 {
                    // With det1 <= eps, a, b and p1 are colinear: p1 only.
                    add(j, p1, &mut current);
                    if det1 > eps {
                        current.push(Self::compute_line_segment_intersection(&a, &b, &p1, &p2));
                    }
                } else if det2 > eps {
                    current.push(Self::compute_line_segment_intersection(&a, &b, &p1, &p2));
                } else {
                    add((j + 1) % previous_size, p2, &mut current);
                }
            }
            if current.len() <= 1 {
                // No intersection, or a single point.
                break;
            }
        }
        Self::get_result(contact, &current, contact_patch);

        let (s1_points, s2_points) = if shape1_clips {
            (clipper, current)
        } else {
            (current, clipper)
        };
        *self.support_set_shape1.points_mut() = s1_points;
        *self.support_set_shape2.points_mut() = s2_points;
        *self.support_set_buffer.points_mut() = previous;
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "a, b and c, d are the ends of the two segments"
    )]
    /// Patch of two segments: the projection of the first onto the second if they are
    /// parallel and not degenerate, else the contact point.
    fn segment_segment(
        pts1: &[Vec2s],
        pts2: &[Vec2s],
        contact: &Contact,
        contact_patch: &mut ContactPatch,
    ) {
        let eps = DUMMY_PRECISION;
        let (a, b) = (pts1[0], pts1[1]);
        let (c, d) = (pts2[0], pts2[1]);
        // Kept for parity: the "determinant" is the 0/1 outcome of a comparison of its
        // two products, not their difference.
        let det = if (b.x - a.x) * (d.y - c.y) >= (b.y - a.y) * (d.x - c.x) {
            1.0_f64
        } else {
            0.0
        };
        if det.abs() > eps || (c - d).norm_squared() < eps || (b - a).norm_squared() < eps {
            contact_patch.add_point(&contact.pos);
            return;
        }
        let cd = d - c;
        let l = cd.norm_squared();
        let project = |p: Vec2s| {
            let t = (p - c).dot(&cd);
            let t = if t >= l {
                1.0
            } else if t <= 0.0 {
                0.0
            } else {
                t / l
            };
            c + t * cd
        };
        let p1 = project(a);
        let p2 = project(b);
        let patch = contact_patch.points_mut();
        patch.push(p1);
        if (p1 - p2).norm_squared() >= eps {
            patch.push(p2);
        }
    }

    /// Copies the clipped polygon `result` into the patch, or the contact point if it has
    /// at most one point.
    pub fn get_result(contact: &Contact, result: &[Vec2s], contact_patch: &mut ContactPatch) {
        if result.len() <= 1 {
            contact_patch.add_point(&contact.pos);
            return;
        }
        let patch = contact_patch.points_mut();
        patch.clear();
        patch.extend_from_slice(result);
    }

    /// Clears the support sets and puts them in the local frames of the shapes, with the
    /// patch's orientation.
    fn reset(
        &mut self,
        shape1: ShapeRef<'_>,
        tf1: &Transform3s,
        shape2: ShapeRef<'_>,
        tf2: &Transform3s,
        contact_patch: &ContactPatch,
    ) {
        self.support_set_shape1.clear();
        self.support_set_shape2.clear();
        self.support_set_buffer.clear();

        let tfc = &contact_patch.tf;
        for (set, tf, direction) in [
            (&mut self.support_set_shape1, tf1, PatchDirection::Default),
            (&mut self.support_set_shape2, tf2, PatchDirection::Inverted),
        ] {
            set.direction = direction;
            let rt = tf.rotation().transpose();
            set.tf.set_rotation(rt * tfc.rotation());
            set.tf
                .set_translation(rt * (tfc.translation() - tf.translation()));
        }
        Self::make_support_set_function(shape1, &mut self.supports_data[0]);
        Self::make_support_set_function(shape2, &mut self.supports_data[1]);
    }

    /// Prepares `support_data` for the support sets of `shape`.
    ///
    /// The swept-sphere radius is not needed: the patch frame's origin already accounts
    /// for it.
    pub fn make_support_set_function(shape: ShapeRef<'_>, support_data: &mut ShapeSupportData) {
        match shape {
            ShapeRef::Box(_) => {
                const NUM_CORNERS_BOX: usize = 8;
                reserve_total(&mut support_data.polygon, NUM_CORNERS_BOX);
            }
            ShapeRef::Convex(convex) => {
                reserve_total(
                    &mut support_data.polygon,
                    Self::DEFAULT_NUM_PREALLOCATED_SUPPORTS,
                );
                let num_points = convex.num_points as usize;
                if num_points > ConvexBase::NUM_VERTICES_LARGE_CONVEX_THRESHOLD {
                    support_data.visited = vec![false; num_points];
                    support_data.last_dir.fill(0.0);
                }
            }
            _ => {}
        }
    }

    /// Intersection of the line through `a` and `b` with the segment `[c, d]`, clamped to
    /// the segment; `d` if they are parallel. Assumes `c != d`.
    #[must_use]
    #[expect(
        clippy::many_single_char_names,
        reason = "the line through a and b, the segment from c to d"
    )]
    pub fn compute_line_segment_intersection(a: &Vec2s, b: &Vec2s, c: &Vec2s, d: &Vec2s) -> Vec2s {
        let ab = b - a;
        let n = Vec2s::new(-ab.y, ab.x);
        let denominator = n.dot(&(c - d));
        if denominator.abs() < f64::EPSILON {
            return *d;
        }
        let nominator = n.dot(&(a - d));
        #[expect(clippy::manual_clamp, reason = "a NaN ratio must give 0, not NaN")]
        let alpha = (nominator / denominator).max(0.0).min(1.0);
        alpha * c + (1.0 - alpha) * d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3s;
    use crate::shape::{Box, Cylinder};

    fn contact_down(pos: Vec3s, depth: f64) -> Contact {
        Contact::new(0, 0, pos, Vec3s::z(), depth)
    }

    #[test]
    fn line_segment_intersection_clamps_and_handles_parallel() {
        let cut = ContactPatchSolver::compute_line_segment_intersection;
        let (p0, p1) = (Vec2s::new(0.0, 0.0), Vec2s::new(1.0, 0.0));
        let mid = cut(&p0, &p1, &Vec2s::new(0.5, -1.0), &Vec2s::new(0.5, 1.0));
        assert!((mid - Vec2s::new(0.5, 0.0)).norm() < 1e-15);
        let end = Vec2s::new(3.0, 2.0);
        assert_eq!(cut(&p0, &p1, &Vec2s::new(2.0, 2.0), &end), end);
        let far = cut(&p0, &p1, &Vec2s::new(0.0, 1.0), &Vec2s::new(0.0, 2.0));
        assert_eq!(far, Vec2s::new(0.0, 1.0));
    }

    #[test]
    fn box_on_rotated_box_clips_to_an_octagon() {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf1 = Transform3s::identity();
        let r = nalgebra::Rotation3::from_axis_angle(&Vec3s::z_axis(), std::f64::consts::FRAC_PI_4);
        let tf2 = Transform3s::new(*r.matrix(), Vec3s::new(0.0, 0.0, 0.99));
        let contact = contact_down(Vec3s::new(0.0, 0.0, 0.495), -0.01);
        let mut solver = ContactPatchSolver::default();
        let mut patch = ContactPatch::default();
        solver.compute_patch((&b).into(), &tf1, (&b).into(), &tf2, &contact, &mut patch);
        assert_eq!(patch.size(), 8);
        for k in 0..8 {
            let p = patch.get_point(k).unwrap();
            assert!(p.x.abs() <= 0.5 + 1e-12 && p.y.abs() <= 0.5 + 1e-12);
            assert!((p.z - 0.495).abs() < 1e-12);
        }
    }

    #[test]
    fn cylinder_side_on_box_is_a_segment_and_base_is_sampled() {
        let b = Box::new(1.0, 1.0, 1.0);
        let c = Cylinder::new(0.2, 0.6);
        let tf1 = Transform3s::identity();
        let lying =
            nalgebra::Rotation3::from_axis_angle(&Vec3s::x_axis(), std::f64::consts::FRAC_PI_2);
        let tf2 = Transform3s::new(*lying.matrix(), Vec3s::new(0.0, 0.0, 0.69));
        let contact = contact_down(Vec3s::new(0.0, 0.0, 0.495), -0.01);
        let mut solver = ContactPatchSolver::new(&ContactPatchRequest::new(1, 6, 1e-3));
        let mut patch = ContactPatch::default();
        solver.compute_patch((&b).into(), &tf1, (&c).into(), &tf2, &contact, &mut patch);
        assert_eq!(patch.size(), 2);
        let standing = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 0.79));
        solver.compute_patch(
            (&b).into(),
            &tf1,
            (&c).into(),
            &standing,
            &contact,
            &mut patch,
        );
        assert_eq!(patch.size(), 6);
    }

    #[test]
    fn parallel_segments_project_and_crossing_ones_give_the_contact() {
        let contact = contact_down(Vec3s::new(1.0, 2.0, 3.0), -0.1);
        let mut patch = ContactPatch::default();
        let seg = |x0: f64, x1: f64| vec![Vec2s::new(x0, 0.0), Vec2s::new(x1, 0.0)];
        ContactPatchSolver::segment_segment(&seg(-1.0, 1.0), &seg(0.0, 2.0), &contact, &mut patch);
        // The comparison outcome of these parallel segments is 1, so only the contact.
        assert_eq!(patch.size(), 1);
        patch.points_mut().clear();
        // A comparison outcome of 0 projects the first segment onto the second.
        let tilted = vec![Vec2s::new(0.0, 0.0), Vec2s::new(0.5, 1.0)];
        ContactPatchSolver::segment_segment(&tilted, &seg(-1.0, 1.0), &contact, &mut patch);
        assert_eq!(
            patch.points(),
            &[Vec2s::new(0.0, 0.0), Vec2s::new(0.5, 0.0)]
        );
    }
}
