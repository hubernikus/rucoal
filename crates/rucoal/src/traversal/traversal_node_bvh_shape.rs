//! Traversal nodes for a triangle mesh against a shape: the shape is one leaf with a
//! bounding volume of the mesh's type, tested against each triangle of the mesh.

use std::marker::PhantomData;

use super::shape_shape_func::{AsShapeRef, shape_shape_distance};
use super::traversal_node_base::{
    CollisionTraversalNode, DistanceTraversalNode, TraversalNode, TraversalStatistics,
};
use super::traversal_node_bvhs::{
    Aligned, MODEL1_NOT_TRIANGLES, Oriented, OrientedBv, OrientedDistanceBv, TraversalBv,
    check_triangles, collision_result_access, distance_can_stop, move_to_world, primitive_index,
    triangle_points,
};
use crate::Error;
use crate::bvh::{Bv, BvhModel};
use crate::collision::{
    CollisionRequest, CollisionResult, Contact, DistanceRequest, DistanceResult, NONE,
    update_distance_lower_bound_from_bv, update_distance_lower_bound_from_leaf,
};
use crate::math::Transform3s;
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::shape::TriangleP;
use crate::shape::geometric_shapes_utility::ComputeBv;

/// Tree structure of a BVH model against a single shape leaf.
macro_rules! bvh_shape_tree {
    () => {
        fn is_first_node_leaf(&self, b: usize) -> bool {
            self.model1.get_bv(b).base.is_leaf()
        }

        fn first_left_child(&self, b: usize) -> usize {
            self.model1.get_bv(b).base.left_child()
        }

        fn first_right_child(&self, b: usize) -> usize {
            self.model1.get_bv(b).base.right_child()
        }
    };
}

/// Collision traversal of a triangle mesh against a shape.
///
/// [`Aligned`] works on a mesh already moved into the world frame; [`Oriented`] places the
/// mesh volumes with the mesh pose at each test.
#[derive(Debug)]
pub struct MeshShapeCollisionTraversalNode<'a, BV, S, RT> {
    /// Mesh.
    pub model1: &'a BvhModel<BV>,
    /// Shape.
    pub model2: &'a S,
    /// Volume of the shape in its pose, in the world frame.
    pub model2_bv: BV,
    /// Pose of the mesh.
    pub tf1: Transform3s,
    /// Pose of the shape.
    pub tf2: Transform3s,
    /// Solver of the triangle-shape tests, shared by all leaves.
    pub solver: &'a mut GjkSolver,
    /// Collision request.
    pub request: &'a CollisionRequest,
    /// Result being filled.
    pub result: &'a mut CollisionResult,
    /// Test counters.
    pub stats: TraversalStatistics,
    marker: PhantomData<RT>,
}

impl<'a, BV: Bv, S: AsShapeRef + ComputeBv<BV>>
    MeshShapeCollisionTraversalNode<'a, BV, S, Aligned>
{
    /// Node for `model1` at `tf1` against `model2` at `tf2`; moves the mesh into the world
    /// frame (refitting instead of rebuilding if `use_refit`) and sets `tf1` to the
    /// identity.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless `model1` is a triangle mesh; [`Error::Runtime`] if
    /// the shape's volume cannot be computed.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the setup of the other node types"
    )]
    pub fn new(
        model1: &'a mut BvhModel<BV>,
        tf1: &mut Transform3s,
        model2: &'a S,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &'a CollisionRequest,
        result: &'a mut CollisionResult,
        use_refit: bool,
        refit_bottomup: bool,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        move_to_world(model1, tf1, use_refit, refit_bottomup);
        Self::with_model(model1, tf1, model2, tf2, solver, request, result)
    }
}

impl<'a, BV: OrientedBv, S: AsShapeRef + ComputeBv<BV>>
    MeshShapeCollisionTraversalNode<'a, BV, S, Oriented>
{
    /// Node for `model1` at `tf1` against `model2` at `tf2`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless `model1` is a triangle mesh; [`Error::Runtime`] if
    /// the shape's volume cannot be computed.
    pub fn new(
        model1: &'a BvhModel<BV>,
        tf1: &Transform3s,
        model2: &'a S,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &'a CollisionRequest,
        result: &'a mut CollisionResult,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        Self::with_model(model1, tf1, model2, tf2, solver, request, result)
    }
}

impl<'a, BV: Bv, S: AsShapeRef + ComputeBv<BV>, RT> MeshShapeCollisionTraversalNode<'a, BV, S, RT> {
    fn with_model(
        model1: &'a BvhModel<BV>,
        tf1: &Transform3s,
        model2: &'a S,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &'a CollisionRequest,
        result: &'a mut CollisionResult,
    ) -> Result<Self, Error> {
        Ok(Self {
            model1,
            model2,
            model2_bv: model2.compute_bv(tf2)?,
            tf1: *tf1,
            tf2: *tf2,
            solver,
            request,
            result,
            stats: TraversalStatistics::default(),
            marker: PhantomData,
        })
    }

    fn bv_disjoint_result(&mut self, disjoint: bool, sqr_dist_lower_bound: f64) -> bool {
        if disjoint {
            update_distance_lower_bound_from_bv(self.result, sqr_dist_lower_bound);
        }
        debug_assert!(!disjoint || sqr_dist_lower_bound > 0.0);
        disjoint
    }

    /// Collision of the triangle of leaf `b1`, placed with `tf_tri`, and the shape.
    fn leaf_collides_impl(
        &mut self,
        b1: usize,
        tf_tri: &Transform3s,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error> {
        if self.stats.enable_statistics {
            self.stats.num_leaf_tests += 1;
        }
        let primitive_id = self.model1.get_bv(b1).base.primitive_id();
        let [a, b, c] = triangle_points(self.model1, primitive_id);
        let tri = TriangleP::new(a, b, c);
        let compute_penetration =
            self.request.enable_contact || (self.request.security_margin < 0.0);
        let d = shape_shape_distance(
            (&tri).into(),
            tf_tri,
            self.model2.as_shape_ref(),
            &self.tf2,
            self.solver,
            compute_penetration,
        )?;
        let dist_to_collision = d.distance - self.request.security_margin;
        update_distance_lower_bound_from_leaf(self.result, dist_to_collision, d.p1, d.p2, d.normal);
        if dist_to_collision <= self.request.query.collision_distance_threshold {
            *sqr_dist_lower_bound = 0.0;
            if self.result.num_contacts() < self.request.num_max_contacts {
                self.result.add_contact(Contact::from_points(
                    primitive_index(primitive_id),
                    NONE,
                    d.p1,
                    d.p2,
                    d.normal,
                    d.distance,
                ));
                debug_assert!(self.result.is_collision());
            }
        } else {
            *sqr_dist_lower_bound = dist_to_collision * dist_to_collision;
        }
        debug_assert!(self.result.is_collision() || *sqr_dist_lower_bound > 0.0);
        Ok(())
    }
}

impl<BV: Bv, S, RT> TraversalNode for MeshShapeCollisionTraversalNode<'_, BV, S, RT> {
    bvh_shape_tree!();
}

impl<BV: TraversalBv, S: AsShapeRef + ComputeBv<BV>> CollisionTraversalNode
    for MeshShapeCollisionTraversalNode<'_, BV, S, Aligned>
{
    fn bv_disjoints(&mut self, b1: usize, _b2: usize, sqr_dist_lower_bound: &mut f64) -> bool {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        let disjoint = !self.model1.get_bv(b1).bv.overlap_with_request(
            &self.model2_bv,
            self.request,
            sqr_dist_lower_bound,
        );
        self.bv_disjoint_result(disjoint, *sqr_dist_lower_bound)
    }

    fn leaf_collides(
        &mut self,
        b1: usize,
        _b2: usize,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error> {
        self.leaf_collides_impl(b1, &Transform3s::identity(), sqr_dist_lower_bound)
    }

    collision_result_access!();
}

impl<BV: OrientedBv, S: AsShapeRef + ComputeBv<BV>> CollisionTraversalNode
    for MeshShapeCollisionTraversalNode<'_, BV, S, Oriented>
{
    fn bv_disjoints(&mut self, b1: usize, _b2: usize, sqr_dist_lower_bound: &mut f64) -> bool {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        let disjoint = !BV::overlap_relative(
            self.tf1.rotation(),
            self.tf1.translation(),
            &self.model1.get_bv(b1).bv,
            &self.model2_bv,
            self.request,
            sqr_dist_lower_bound,
        );
        self.bv_disjoint_result(disjoint, *sqr_dist_lower_bound)
    }

    fn leaf_collides(
        &mut self,
        b1: usize,
        _b2: usize,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error> {
        let tf1 = self.tf1;
        self.leaf_collides_impl(b1, &tf1, sqr_dist_lower_bound)
    }

    collision_result_access!();
}

/// Distance traversal of a triangle mesh against a shape.
///
/// [`Aligned`] works on a mesh already moved into the world frame; [`Oriented`] places the
/// mesh volumes with the mesh pose and seeds the result with the first triangle.
#[derive(Debug)]
pub struct MeshShapeDistanceTraversalNode<'a, BV, S, RT> {
    /// Mesh.
    pub model1: &'a BvhModel<BV>,
    /// Shape.
    pub model2: &'a S,
    /// Volume of the shape in its pose, in the world frame.
    pub model2_bv: BV,
    /// Pose of the mesh.
    pub tf1: Transform3s,
    /// Pose of the shape.
    pub tf2: Transform3s,
    /// Solver of the triangle-shape tests, shared by all leaves.
    pub solver: &'a mut GjkSolver,
    /// Distance request.
    pub request: DistanceRequest,
    /// Result being filled.
    pub result: &'a mut DistanceResult,
    /// Test counters.
    pub stats: TraversalStatistics,
    /// Relative error of the stopping test; 0, not taken from `request`.
    pub rel_err: f64,
    /// Absolute error of the stopping test in metres; 0, not taken from `request`.
    pub abs_err: f64,
    marker: PhantomData<RT>,
}

impl<'a, BV: Bv, S: AsShapeRef + ComputeBv<BV>> MeshShapeDistanceTraversalNode<'a, BV, S, Aligned> {
    /// Node for `model1` at `tf1` against `model2` at `tf2`; moves the mesh into the world
    /// frame (refitting instead of rebuilding if `use_refit`) and sets `tf1` to the
    /// identity.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless `model1` is a triangle mesh; [`Error::Runtime`] if
    /// the shape's volume cannot be computed.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the setup of the other node types"
    )]
    pub fn new(
        model1: &'a mut BvhModel<BV>,
        tf1: &mut Transform3s,
        model2: &'a S,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &DistanceRequest,
        result: &'a mut DistanceResult,
        use_refit: bool,
        refit_bottomup: bool,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        move_to_world(model1, tf1, use_refit, refit_bottomup);
        Self::with_model(model1, tf1, model2, tf2, solver, request, result)
    }
}

impl<'a, BV: OrientedDistanceBv, S: AsShapeRef + ComputeBv<BV>>
    MeshShapeDistanceTraversalNode<'a, BV, S, Oriented>
{
    /// Node for `model1` at `tf1` against `model2` at `tf2`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless `model1` is a triangle mesh; [`Error::Runtime`] if
    /// the shape's volume cannot be computed.
    pub fn new(
        model1: &'a BvhModel<BV>,
        tf1: &Transform3s,
        model2: &'a S,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &DistanceRequest,
        result: &'a mut DistanceResult,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        Self::with_model(model1, tf1, model2, tf2, solver, request, result)
    }
}

impl<'a, BV: Bv, S: AsShapeRef + ComputeBv<BV>, RT> MeshShapeDistanceTraversalNode<'a, BV, S, RT> {
    fn with_model(
        model1: &'a BvhModel<BV>,
        tf1: &Transform3s,
        model2: &'a S,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &DistanceRequest,
        result: &'a mut DistanceResult,
    ) -> Result<Self, Error> {
        Ok(Self {
            model1,
            model2,
            model2_bv: model2.compute_bv(tf2)?,
            tf1: *tf1,
            tf2: *tf2,
            solver,
            request: *request,
            result,
            stats: TraversalStatistics::default(),
            rel_err: 0.0,
            abs_err: 0.0,
            marker: PhantomData,
        })
    }

    /// Distance between triangle `primitive_id` and the shape, written into the result if
    /// smaller.
    fn triangle_distance(&mut self, primitive_id: usize) -> Result<(), Error> {
        let [a, b, c] = triangle_points(self.model1, primitive_id);
        let tri = TriangleP::new(a, b, c);
        let d = shape_shape_distance(
            (&tri).into(),
            &self.tf1,
            self.model2.as_shape_ref(),
            &self.tf2,
            self.solver,
            self.request.enable_signed_distance,
        )?;
        self.result.update_with_points(
            d.distance,
            primitive_index(primitive_id),
            NONE,
            d.p1,
            d.p2,
            d.normal,
        );
        Ok(())
    }

    fn leaf_compute_distance_impl(&mut self, b1: usize) -> Result<(), Error> {
        if self.stats.enable_statistics {
            self.stats.num_leaf_tests += 1;
        }
        let primitive_id = self.model1.get_bv(b1).base.primitive_id();
        self.triangle_distance(primitive_id)
    }
}

impl<BV: Bv, S> TraversalNode for MeshShapeDistanceTraversalNode<'_, BV, S, Aligned> {
    bvh_shape_tree!();
}

impl<BV: OrientedDistanceBv, S: AsShapeRef + ComputeBv<BV>> TraversalNode
    for MeshShapeDistanceTraversalNode<'_, BV, S, Oriented>
{
    /// Seeds the result with the distance of the first triangle.
    fn preprocess(&mut self) -> Result<(), Error> {
        self.triangle_distance(0)
    }

    bvh_shape_tree!();
}

impl<BV: TraversalBv, S: AsShapeRef + ComputeBv<BV>> DistanceTraversalNode
    for MeshShapeDistanceTraversalNode<'_, BV, S, Aligned>
{
    fn bv_distance_lower_bound(&mut self, b1: usize, _b2: usize) -> f64 {
        self.model1.get_bv(b1).bv.distance(&self.model2_bv)
    }

    fn leaf_compute_distance(&mut self, b1: usize, _b2: usize) -> Result<(), Error> {
        self.leaf_compute_distance_impl(b1)
    }

    fn can_stop(&self, c: f64) -> bool {
        distance_can_stop(c, self.result.min_distance, self.rel_err, self.abs_err)
    }
}

impl<BV: OrientedDistanceBv, S: AsShapeRef + ComputeBv<BV>> DistanceTraversalNode
    for MeshShapeDistanceTraversalNode<'_, BV, S, Oriented>
{
    /// Distance between the shape volume and the mesh volume placed with the mesh pose.
    fn bv_distance_lower_bound(&mut self, b1: usize, _b2: usize) -> f64 {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        BV::distance_relative(
            self.tf1.rotation(),
            self.tf1.translation(),
            &self.model2_bv,
            &self.model1.get_bv(b1).bv,
        )
    }

    fn leaf_compute_distance(&mut self, b1: usize, _b2: usize) -> Result<(), Error> {
        self.leaf_compute_distance_impl(b1)
    }

    fn can_stop(&self, c: f64) -> bool {
        distance_can_stop(c, self.result.min_distance, self.rel_err, self.abs_err)
    }
}
