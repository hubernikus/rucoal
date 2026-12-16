//! Collision and distance of an occupancy octree against a shape, a mesh, a height field or
//! another octree, descending the tree and testing each occupied leaf as a box.
//!
//! The octree is always the first operand of the traversal; queries with the octree second
//! report their contacts and distances octree first as well. Node indices in contacts and
//! results are arena indices of the tree.

use crate::Error;
use crate::bv::aabb::{Aabb, ConvertBv};
use crate::bv::obb::Obb;
use crate::bvh::BvhModel;
use crate::bvh::bvh_internal::BvhModelType;
use crate::collision::{
    CollisionRequest, CollisionResult, Contact, DistanceRequest, DistanceResult, NONE,
    update_distance_lower_bound_from_bv, update_distance_lower_bound_from_leaf,
};
use crate::hfield::{HeightField, HeightFieldBv};
use crate::math::{Transform3s, Vec3s};
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::octomap::NodeId;
use crate::octree::{OcTree, compute_child_bv, construct_box};
use crate::shape::TriangleP;
use crate::traversal::shape_shape_func::{shape_shape_collide, shape_shape_distance};
use crate::traversal::traversal_node_hfield_shape::{
    build_convex_triangles, is_approx, prisms_shape_distance,
};
use crate::traversal::{AnyShapeRef, TraversalBv};

/// A shape as an octree query sees it: whether it is uncertain and the centre of its
/// local box, if computed, for the bounding-volume GJK guess.
#[derive(Clone, Copy, Debug)]
pub struct ShapeOperand<'a> {
    /// The shape.
    pub shape: AnyShapeRef<'a>,
    /// Whether the shape is neither occupied nor free.
    pub uncertain: bool,
    /// Centre of the shape's local box; `None` if never computed.
    pub aabb_center: Option<Vec3s>,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "contacts store node and primitive indices as i32"
)]
const fn index(i: usize) -> i32 {
    i as i32
}

fn node_index(n: NodeId) -> i32 {
    index(n as usize)
}

fn mesh_triangle<BV>(model: &BvhModel<BV>, primitive_id: usize) -> TriangleP {
    let t = model.base.triangles()[primitive_id];
    let v = model.base.vertices();
    TriangleP::new(v[t[0]], v[t[1]], v[t[2]])
}

fn check_mesh<BV: TraversalBv>(model: &BvhModel<BV>) -> Result<(), Error> {
    if model.base.model_type() == BvhModelType::Triangles && model.get_num_bvs() > 0 {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "An octree query needs a built triangle mesh",
        ))
    }
}

/// Box of `node` with box `bv` placed by `tf`, and its pose; the solver gets the centre of
/// the box's local box and `other_center` for the bounding-volume guess.
fn leaf_box(
    solver: &mut GjkSolver,
    bv: &Aabb,
    tf: &Transform3s,
    other_center: Option<Vec3s>,
) -> (crate::shape::Box, Transform3s) {
    solver.aabb_local_centers = other_center.map(|c| [Vec3s::zeros(), c]);
    construct_box(bv, tf)
}

struct HfLeaf {
    distance: f64,
    dist_to_collision: f64,
    c_box: Vec3s,
    c_hf: Vec3s,
    normal: Vec3s,
    report: bool,
}

struct Intersect<'a> {
    solver: &'a mut GjkSolver,
    request: &'a CollisionRequest,
    result: &'a mut CollisionResult,
}

impl Intersect<'_> {
    #[expect(
        clippy::too_many_arguments,
        reason = "the tree with its current node, volume and pose, and the shape with its own"
    )]
    fn octree_shape(
        &mut self,
        tree: &OcTree,
        root: NodeId,
        bv1: &Aabb,
        s: ShapeOperand<'_>,
        obb2: &Obb,
        tf1: &Transform3s,
        tf2: &Transform3s,
    ) -> Result<bool, Error> {
        if tree.is_node_free(root) || tree.is_node_uncertain(root) || s.uncertain {
            return Ok(false);
        }
        let obb1: Obb = bv1.convert_bv(tf1);
        let mut sqr = 0.0;
        if !obb1.overlap_with_request(obb2, self.request, &mut sqr) {
            update_distance_lower_bound_from_bv(self.result, sqr);
            return Ok(false);
        }
        let t = tree.tree();
        if !t.has_children(root) {
            let (leaf, box_tf) = leaf_box(self.solver, bv1, tf1, s.aabb_center);
            let contact_not_added = self.result.num_contacts() >= self.request.num_max_contacts;
            let n = shape_shape_collide(
                AnyShapeRef::Box(&leaf),
                &box_tf,
                s.shape,
                tf2,
                self.solver,
                self.request,
                self.result,
            )?;
            if !contact_not_added && n == 1 {
                let i = self.result.num_contacts() - 1;
                let contact = self.result.contacts()[i];
                self.result.set_contact(
                    i,
                    Contact::new(
                        node_index(root),
                        contact.b2,
                        contact.pos,
                        contact.normal,
                        contact.penetration_depth,
                    ),
                )?;
            }
            return Ok(self.request.is_satisfied(self.result));
        }
        for i in 0..8 {
            if let Some(child) = t.child(root, i) {
                let child_bv = compute_child_bv(bv1, i);
                if self.octree_shape(tree, child, &child_bv, s, obb2, tf1, tf2)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "both trees with their current nodes, volumes and poses"
    )]
    fn octree_mesh<BV: TraversalBv + ConvertBv<Obb>>(
        &mut self,
        tree1: &OcTree,
        root1: NodeId,
        bv1: &Aabb,
        tree2: &BvhModel<BV>,
        uncertain2: bool,
        root2: usize,
        tf1: &Transform3s,
        tf2: &Transform3s,
    ) -> Result<bool, Error> {
        let bvn2 = tree2.get_bv(root2);
        if tree1.is_node_free(root1) || tree1.is_node_uncertain(root1) || uncertain2 {
            return Ok(false);
        }
        let obb1: Obb = bv1.convert_bv(tf1);
        let obb2: Obb = bvn2.bv.convert_bv(tf2);
        let mut sqr = 0.0;
        if !obb1.overlap_with_request(&obb2, self.request, &mut sqr) {
            update_distance_lower_bound_from_bv(self.result, sqr);
            return Ok(false);
        }
        let t = tree1.tree();
        if !t.has_children(root1) && bvn2.base.is_leaf() {
            let (b, box_tf) = leaf_box(self.solver, bv1, tf1, None);
            let primitive_id = bvn2.base.primitive_id();
            let tri = mesh_triangle(tree2, primitive_id);
            let compute_penetration =
                self.request.enable_contact || self.request.security_margin < 0.0;
            let d = shape_shape_distance(
                AnyShapeRef::Box(&b),
                &box_tf,
                AnyShapeRef::Triangle(&tri),
                tf2,
                self.solver,
                compute_penetration,
            )?;
            let dist_to_collision = d.distance - self.request.security_margin;
            update_distance_lower_bound_from_leaf(
                self.result,
                dist_to_collision,
                d.p1,
                d.p2,
                d.normal,
            );
            if self.result.num_contacts() < self.request.num_max_contacts
                && dist_to_collision <= self.request.query.collision_distance_threshold
            {
                self.result.add_contact(Contact::from_points(
                    node_index(root1),
                    index(primitive_id),
                    d.p1,
                    d.p2,
                    d.normal,
                    d.distance,
                ));
            }
            return Ok(self.request.is_satisfied(self.result));
        }
        if bvn2.base.is_leaf() || (t.has_children(root1) && bv1.size() > bvn2.bv.size()) {
            for i in 0..8 {
                if let Some(child) = t.child(root1, i) {
                    let child_bv = compute_child_bv(bv1, i);
                    if self
                        .octree_mesh(tree1, child, &child_bv, tree2, uncertain2, root2, tf1, tf2)?
                    {
                        return Ok(true);
                    }
                }
            }
        } else {
            for child in [bvn2.base.left_child(), bvn2.base.right_child()] {
                if self.octree_mesh(tree1, root1, bv1, tree2, uncertain2, child, tf1, tf2)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Leaf test of an octree box against a height field cell: the distance, the distance
    /// to collision, the contact points box side first, the normal from the field to the
    /// box, and whether a contact is reported.
    fn hfield_leaf<BV: HeightFieldBv>(
        &mut self,
        hf: &HeightField<BV>,
        hf_node: usize,
        tf_hf: &Transform3s,
        bv: &Aabb,
        tf_box: &Transform3s,
    ) -> Result<HfLeaf, Error> {
        let (b, box_tf) = construct_box(bv, tf_box);
        let prisms = build_convex_triangles(hf.node(hf_node), hf)?;
        let (collision, c) = prisms_shape_distance(
            self.solver,
            self.request,
            &prisms,
            tf_hf,
            crate::narrowphase::support_functions::ShapeRef::Box(&b),
            Some(Vec3s::zeros()),
            &box_tf,
        )?;
        let dist_to_collision =
            c.distance - self.request.security_margin * c.face_normal.dot(&c.normal);
        let report = dist_to_collision <= self.request.query.collision_distance_threshold
            && self.request.num_max_contacts > self.result.num_contacts()
            && is_approx(&c.face_normal, &c.normal)
            && (collision || !c.on_bin_side);
        Ok(HfLeaf {
            distance: c.distance,
            dist_to_collision,
            c_box: c.c2,
            c_hf: c.c1,
            normal: c.normal,
            report,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "both trees with their current nodes, volumes and poses, and the bound"
    )]
    fn octree_hfield<BV: HeightFieldBv + ConvertBv<Obb>>(
        &mut self,
        tree1: &OcTree,
        root1: NodeId,
        bv1: &Aabb,
        tree2: &HeightField<BV>,
        root2: usize,
        tf1: &Transform3s,
        tf2: &Transform3s,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<bool, Error> {
        let bvn2 = tree2.node(root2);
        if tree1.is_node_free(root1) || tree1.is_node_uncertain(root1) || tree2.base.is_uncertain()
        {
            return Ok(false);
        }
        let obb1: Obb = bv1.convert_bv(tf1);
        let obb2: Obb = bvn2.bv.convert_bv(tf2);
        let mut sqr = 0.0;
        if !obb1.overlap_with_request(&obb2, self.request, &mut sqr) {
            if sqr < *sqr_dist_lower_bound {
                *sqr_dist_lower_bound = sqr;
            }
            update_distance_lower_bound_from_bv(self.result, *sqr_dist_lower_bound);
            return Ok(false);
        }
        let t = tree1.tree();
        if !t.has_children(root1) && bvn2.base.is_leaf() {
            let HfLeaf {
                distance,
                dist_to_collision,
                c_box: c1,
                c_hf: c2,
                normal,
                report,
            } = self.hfield_leaf(tree2, root2, tf2, bv1, tf1)?;
            if dist_to_collision <= self.request.query.collision_distance_threshold {
                *sqr_dist_lower_bound = 0.0;
                if report {
                    self.result.add_contact(Contact::from_points(
                        node_index(root1),
                        NONE,
                        c1,
                        c2,
                        -normal,
                        distance,
                    ));
                }
            } else {
                *sqr_dist_lower_bound = dist_to_collision * dist_to_collision;
            }
            update_distance_lower_bound_from_leaf(self.result, dist_to_collision, c1, c2, -normal);
            return Ok(self.request.is_satisfied(self.result));
        }
        if bvn2.base.is_leaf() || (t.has_children(root1) && bv1.size() > bvn2.bv.size()) {
            for i in 0..8 {
                if let Some(child) = t.child(root1, i) {
                    let child_bv = compute_child_bv(bv1, i);
                    if self.octree_hfield(
                        tree1,
                        child,
                        &child_bv,
                        tree2,
                        root2,
                        tf1,
                        tf2,
                        sqr_dist_lower_bound,
                    )? {
                        return Ok(true);
                    }
                }
            }
        } else {
            for child in [bvn2.base.left_child(), bvn2.base.right_child()] {
                if self.octree_hfield(
                    tree1,
                    root1,
                    bv1,
                    tree2,
                    child,
                    tf1,
                    tf2,
                    sqr_dist_lower_bound,
                )? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "both trees with their current nodes, volumes and poses, and the bound"
    )]
    fn hfield_octree<BV: HeightFieldBv + ConvertBv<Obb>>(
        &mut self,
        tree1: &HeightField<BV>,
        root1: usize,
        tree2: &OcTree,
        root2: NodeId,
        bv2: &Aabb,
        tf1: &Transform3s,
        tf2: &Transform3s,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<bool, Error> {
        let bvn1 = tree1.node(root1);
        if tree2.is_node_free(root2) || tree2.is_node_uncertain(root2) || tree1.base.is_uncertain()
        {
            return Ok(false);
        }
        let obb1: Obb = bvn1.bv.convert_bv(tf1);
        let obb2: Obb = bv2.convert_bv(tf2);
        let mut sqr = 0.0;
        if !obb2.overlap_with_request(&obb1, self.request, &mut sqr) {
            if sqr < *sqr_dist_lower_bound {
                *sqr_dist_lower_bound = sqr;
            }
            update_distance_lower_bound_from_bv(self.result, *sqr_dist_lower_bound);
            return Ok(false);
        }
        let t = tree2.tree();
        if !t.has_children(root2) && bvn1.base.is_leaf() {
            let HfLeaf {
                distance,
                dist_to_collision,
                c_box: c2,
                c_hf: c1,
                normal,
                report,
            } = self.hfield_leaf(tree1, root1, tf1, bv2, tf2)?;
            if dist_to_collision <= self.request.query.collision_distance_threshold {
                *sqr_dist_lower_bound = 0.0;
                if report {
                    self.result.add_contact(Contact::from_points(
                        NONE,
                        node_index(root2),
                        c1,
                        c2,
                        normal,
                        distance,
                    ));
                }
            } else {
                *sqr_dist_lower_bound = dist_to_collision * dist_to_collision;
            }
            update_distance_lower_bound_from_leaf(self.result, dist_to_collision, c1, c2, normal);
            return Ok(self.request.is_satisfied(self.result));
        }
        if bvn1.base.is_leaf() || (t.has_children(root2) && bv2.size() > bvn1.bv.size()) {
            for i in 0..8 {
                if let Some(child) = t.child(root2, i) {
                    let child_bv = compute_child_bv(bv2, i);
                    if self.hfield_octree(
                        tree1,
                        root1,
                        tree2,
                        child,
                        &child_bv,
                        tf1,
                        tf2,
                        sqr_dist_lower_bound,
                    )? {
                        return Ok(true);
                    }
                }
            }
        } else {
            for child in [bvn1.base.left_child(), bvn1.base.right_child()] {
                if self.hfield_octree(
                    tree1,
                    child,
                    tree2,
                    root2,
                    bv2,
                    tf1,
                    tf2,
                    sqr_dist_lower_bound,
                )? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "both trees with their current nodes, volumes and poses"
    )]
    fn octree_octree(
        &mut self,
        tree1: &OcTree,
        root1: NodeId,
        bv1: &Aabb,
        tree2: &OcTree,
        root2: NodeId,
        bv2: &Aabb,
        tf1: &Transform3s,
        tf2: &Transform3s,
    ) -> Result<bool, Error> {
        if tree1.is_node_free(root1)
            || tree2.is_node_free(root2)
            || tree1.is_node_uncertain(root1)
            || tree2.is_node_uncertain(root2)
        {
            return Ok(false);
        }
        let (t1, t2) = (tree1.tree(), tree2.tree());
        let both_leaves = !t1.has_children(root1) && !t2.has_children(root2);
        if !both_leaves || !self.request.enable_contact {
            let obb1: Obb = bv1.convert_bv(tf1);
            let obb2: Obb = bv2.convert_bv(tf2);
            let mut sqr = 0.0;
            if !obb1.overlap_with_request(&obb2, self.request, &mut sqr) {
                let dlb = self.result.distance_lower_bound;
                if dlb > 0.0 && sqr < dlb * dlb {
                    self.result.distance_lower_bound = sqr.sqrt() - self.request.security_margin;
                }
                return Ok(false);
            }
            if self.request.enable_contact {
                if self.result.num_contacts() < self.request.num_max_contacts {
                    self.result
                        .add_contact(Contact::with_indices(node_index(root1), node_index(root2)));
                }
                return Ok(self.request.is_satisfied(self.result));
            }
        }
        if both_leaves {
            let (b1, b1_tf) = construct_box(bv1, tf1);
            let (b2, b2_tf) = construct_box(bv2, tf2);
            self.solver.aabb_local_centers = Some([Vec3s::zeros(); 2]);
            let compute_penetration =
                self.request.enable_contact || self.request.security_margin < 0.0;
            let d = shape_shape_distance(
                AnyShapeRef::Box(&b1),
                &b1_tf,
                AnyShapeRef::Box(&b2),
                &b2_tf,
                self.solver,
                compute_penetration,
            )?;
            let dist_to_collision = d.distance - self.request.security_margin;
            update_distance_lower_bound_from_leaf(
                self.result,
                dist_to_collision,
                d.p1,
                d.p2,
                d.normal,
            );
            if self.result.num_contacts() < self.request.num_max_contacts
                && dist_to_collision <= self.request.query.collision_distance_threshold
            {
                self.result.add_contact(Contact::from_points(
                    node_index(root1),
                    node_index(root2),
                    d.p1,
                    d.p2,
                    d.normal,
                    d.distance,
                ));
            }
            return Ok(self.request.is_satisfied(self.result));
        }
        if !t2.has_children(root2) || (t1.has_children(root1) && bv1.size() > bv2.size()) {
            for i in 0..8 {
                if let Some(child) = t1.child(root1, i) {
                    let child_bv = compute_child_bv(bv1, i);
                    if self.octree_octree(tree1, child, &child_bv, tree2, root2, bv2, tf1, tf2)? {
                        return Ok(true);
                    }
                }
            }
        } else {
            for i in 0..8 {
                if let Some(child) = t2.child(root2, i) {
                    let child_bv = compute_child_bv(bv2, i);
                    if self.octree_octree(tree1, root1, bv1, tree2, child, &child_bv, tf1, tf2)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
}

/// Checks common to all octree collisions; `Some` with the contact count if `result`
/// already satisfies `request`.
fn collide_preamble(
    request: &CollisionRequest,
    result: &CollisionResult,
) -> Result<Option<usize>, Error> {
    if request.is_satisfied(result) {
        return Ok(Some(result.num_contacts()));
    }
    if request.security_margin < 0.0 {
        return Err(Error::InvalidArgument(
            "Negative security margin are not handled yet for Octree",
        ));
    }
    Ok(None)
}

/// Collision of `tree` at `tf1` and `shape` at `tf2`; returns the number of contacts.
///
/// # Errors
/// [`Error::InvalidArgument`] for a negative security margin; the narrow phase errors.
pub fn octree_shape_collide(
    tree: &OcTree,
    tf1: &Transform3s,
    shape: ShapeOperand<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if let Some(n) = collide_preamble(request, result)? {
        return Ok(n);
    }
    let obb2: Obb = shape
        .shape
        .compute_aabb(&Transform3s::identity())?
        .convert_bv(tf2);
    if let Some(root) = tree.tree().root() {
        Intersect {
            solver,
            request,
            result,
        }
        .octree_shape(tree, root, &tree.root_bv(), shape, &obb2, tf1, tf2)?;
    }
    Ok(result.num_contacts())
}

/// Collision of `tree1` at `tf1` and the mesh `tree2` at `tf2`, which is uncertain if
/// `uncertain2`; returns the number of contacts.
///
/// # Errors
/// [`Error::InvalidArgument`] for a negative security margin or a mesh without triangles
/// or hierarchy; the narrow phase errors.
#[expect(
    clippy::too_many_arguments,
    reason = "both geometries with their poses, the mesh occupancy and the query state"
)]
pub fn octree_mesh_collide<BV: TraversalBv + ConvertBv<Obb>>(
    tree1: &OcTree,
    tf1: &Transform3s,
    tree2: &BvhModel<BV>,
    uncertain2: bool,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if let Some(n) = collide_preamble(request, result)? {
        return Ok(n);
    }
    check_mesh(tree2)?;
    if let Some(root) = tree1.tree().root() {
        Intersect {
            solver,
            request,
            result,
        }
        .octree_mesh(
            tree1,
            root,
            &tree1.root_bv(),
            tree2,
            uncertain2,
            0,
            tf1,
            tf2,
        )?;
    }
    Ok(result.num_contacts())
}

/// Collision of `tree1` at `tf1` and the height field `tree2` at `tf2`; returns the
/// number of contacts.
///
/// # Errors
/// [`Error::InvalidArgument`] for a negative security margin; the narrow phase errors.
pub fn octree_hfield_collide<BV: HeightFieldBv + ConvertBv<Obb>>(
    tree1: &OcTree,
    tf1: &Transform3s,
    tree2: &HeightField<BV>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if let Some(n) = collide_preamble(request, result)? {
        return Ok(n);
    }
    if let Some(root) = tree1.tree().root() {
        let mut sqr = 0.0;
        Intersect {
            solver,
            request,
            result,
        }
        .octree_hfield(tree1, root, &tree1.root_bv(), tree2, 0, tf1, tf2, &mut sqr)?;
    }
    Ok(result.num_contacts())
}

/// Collision of the height field `tree1` at `tf1` and `tree2` at `tf2`; returns the
/// number of contacts.
///
/// # Errors
/// [`Error::InvalidArgument`] for a negative security margin; the narrow phase errors.
pub fn hfield_octree_collide<BV: HeightFieldBv + ConvertBv<Obb>>(
    tree1: &HeightField<BV>,
    tf1: &Transform3s,
    tree2: &OcTree,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if let Some(n) = collide_preamble(request, result)? {
        return Ok(n);
    }
    if let Some(root) = tree2.tree().root() {
        let mut sqr = 0.0;
        Intersect {
            solver,
            request,
            result,
        }
        .hfield_octree(tree1, 0, tree2, root, &tree2.root_bv(), tf1, tf2, &mut sqr)?;
    }
    Ok(result.num_contacts())
}

/// Collision of `tree1` at `tf1` and `tree2` at `tf2`; returns the number of contacts.
/// With contacts requested, overlapping inner nodes report a contact without geometry.
///
/// # Errors
/// [`Error::InvalidArgument`] for a negative security margin; the narrow phase errors.
pub fn octree_collide(
    tree1: &OcTree,
    tf1: &Transform3s,
    tree2: &OcTree,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if let Some(n) = collide_preamble(request, result)? {
        return Ok(n);
    }
    if let (Some(r1), Some(r2)) = (tree1.tree().root(), tree2.tree().root()) {
        Intersect {
            solver,
            request,
            result,
        }
        .octree_octree(
            tree1,
            r1,
            &tree1.root_bv(),
            tree2,
            r2,
            &tree2.root_bv(),
            tf1,
            tf2,
        )?;
    }
    Ok(result.num_contacts())
}

struct Distance<'a> {
    solver: &'a mut GjkSolver,
    request: &'a DistanceRequest,
    result: &'a mut DistanceResult,
}

impl Distance<'_> {
    #[expect(
        clippy::too_many_arguments,
        reason = "the tree with its current node, volume and pose, and the shape with its own"
    )]
    fn octree_shape(
        &mut self,
        tree: &OcTree,
        root: NodeId,
        bv1: &Aabb,
        s: ShapeOperand<'_>,
        aabb2: &Aabb,
        tf1: &Transform3s,
        tf2: &Transform3s,
    ) -> Result<bool, Error> {
        let t = tree.tree();
        if !t.has_children(root) {
            if !tree.is_node_occupied(root) {
                return Ok(false);
            }
            let (b, box_tf) = leaf_box(self.solver, bv1, tf1, s.aabb_center);
            let d = shape_shape_distance(
                AnyShapeRef::Box(&b),
                &box_tf,
                s.shape,
                tf2,
                self.solver,
                self.request.enable_signed_distance,
            )?;
            self.result.update_with_points(
                d.distance,
                node_index(root),
                NONE,
                d.p1,
                d.p2,
                d.normal,
            );
            return Ok(self.request.is_satisfied(self.result));
        }
        if !tree.is_node_occupied(root) {
            return Ok(false);
        }
        for i in 0..8 {
            if let Some(child) = t.child(root, i) {
                let child_bv = compute_child_bv(bv1, i);
                let aabb1: Aabb = child_bv.convert_bv(tf1);
                if aabb1.distance(aabb2, None) < self.result.min_distance
                    && self.octree_shape(tree, child, &child_bv, s, aabb2, tf1, tf2)?
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "both trees with their current nodes, volumes and poses"
    )]
    fn octree_mesh<BV: TraversalBv + ConvertBv<Aabb>>(
        &mut self,
        tree1: &OcTree,
        root1: NodeId,
        bv1: &Aabb,
        tree2: &BvhModel<BV>,
        root2: usize,
        tf1: &Transform3s,
        tf2: &Transform3s,
    ) -> Result<bool, Error> {
        let t = tree1.tree();
        let bvn2 = tree2.get_bv(root2);
        if !t.has_children(root1) && bvn2.base.is_leaf() {
            if !tree1.is_node_occupied(root1) {
                return Ok(false);
            }
            let (b, box_tf) = leaf_box(self.solver, bv1, tf1, None);
            let primitive_id = bvn2.base.primitive_id();
            let tri = mesh_triangle(tree2, primitive_id);
            let d = shape_shape_distance(
                AnyShapeRef::Box(&b),
                &box_tf,
                AnyShapeRef::Triangle(&tri),
                tf2,
                self.solver,
                self.request.enable_signed_distance,
            )?;
            self.result.update_with_points(
                d.distance,
                node_index(root1),
                index(primitive_id),
                d.p1,
                d.p2,
                d.normal,
            );
            return Ok(self.request.is_satisfied(self.result));
        }
        if !tree1.is_node_occupied(root1) {
            return Ok(false);
        }
        if bvn2.base.is_leaf() || (t.has_children(root1) && bv1.size() > bvn2.bv.size()) {
            for i in 0..8 {
                if let Some(child) = t.child(root1, i) {
                    let child_bv = compute_child_bv(bv1, i);
                    let aabb1: Aabb = child_bv.convert_bv(tf1);
                    let aabb2: Aabb = bvn2.bv.convert_bv(tf2);
                    if aabb1.distance(&aabb2, None) < self.result.min_distance
                        && self.octree_mesh(tree1, child, &child_bv, tree2, root2, tf1, tf2)?
                    {
                        return Ok(true);
                    }
                }
            }
        } else {
            let aabb1: Aabb = bv1.convert_bv(tf1);
            for child in [bvn2.base.left_child(), bvn2.base.right_child()] {
                let aabb2: Aabb = tree2.get_bv(child).bv.convert_bv(tf2);
                if aabb1.distance(&aabb2, None) < self.result.min_distance
                    && self.octree_mesh(tree1, root1, bv1, tree2, child, tf1, tf2)?
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "both trees with their current nodes, volumes and poses"
    )]
    fn octree_octree(
        &mut self,
        tree1: &OcTree,
        root1: NodeId,
        bv1: &Aabb,
        tree2: &OcTree,
        root2: NodeId,
        bv2: &Aabb,
        tf1: &Transform3s,
        tf2: &Transform3s,
    ) -> Result<bool, Error> {
        let (t1, t2) = (tree1.tree(), tree2.tree());
        if !t1.has_children(root1) && !t2.has_children(root2) {
            if !tree1.is_node_occupied(root1) || !tree2.is_node_occupied(root2) {
                return Ok(false);
            }
            let (b1, b1_tf) = construct_box(bv1, tf1);
            let (b2, b2_tf) = construct_box(bv2, tf2);
            self.solver.aabb_local_centers = Some([Vec3s::zeros(); 2]);
            let d = shape_shape_distance(
                AnyShapeRef::Box(&b1),
                &b1_tf,
                AnyShapeRef::Box(&b2),
                &b2_tf,
                self.solver,
                self.request.enable_signed_distance,
            )?;
            self.result.update_with_points(
                d.distance,
                node_index(root1),
                node_index(root2),
                d.p1,
                d.p2,
                d.normal,
            );
            return Ok(self.request.is_satisfied(self.result));
        }
        if !tree1.is_node_occupied(root1) || !tree2.is_node_occupied(root2) {
            return Ok(false);
        }
        // The pruning distance is that of the parents, not of the child being entered.
        let aabb1: Aabb = bv1.convert_bv(tf1);
        let aabb2: Aabb = bv2.convert_bv(tf2);
        let d = aabb1.distance(&aabb2, None);
        if !t2.has_children(root2) || (t1.has_children(root1) && bv1.size() > bv2.size()) {
            for i in 0..8 {
                if let Some(child) = t1.child(root1, i) {
                    let child_bv = compute_child_bv(bv1, i);
                    if d < self.result.min_distance
                        && self
                            .octree_octree(tree1, child, &child_bv, tree2, root2, bv2, tf1, tf2)?
                    {
                        return Ok(true);
                    }
                }
            }
        } else {
            for i in 0..8 {
                if let Some(child) = t2.child(root2, i) {
                    let child_bv = compute_child_bv(bv2, i);
                    if d < self.result.min_distance
                        && self
                            .octree_octree(tree1, root1, bv1, tree2, child, &child_bv, tf1, tf2)?
                    {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
}

/// Distance of `tree` at `tf1` and `shape` at `tf2`; returns the minimum distance. An empty
/// tree leaves `result` unchanged.
///
/// # Errors
/// The narrow phase errors.
pub fn octree_shape_distance(
    tree: &OcTree,
    tf1: &Transform3s,
    shape: ShapeOperand<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    let aabb2 = shape.shape.compute_aabb(tf2)?;
    if let Some(root) = tree.tree().root() {
        Distance {
            solver,
            request,
            result,
        }
        .octree_shape(tree, root, &tree.root_bv(), shape, &aabb2, tf1, tf2)?;
    }
    Ok(result.min_distance)
}

/// Distance of `tree1` at `tf1` and the mesh `tree2` at `tf2`; returns the minimum
/// distance. An empty tree leaves `result` unchanged.
///
/// # Errors
/// [`Error::InvalidArgument`] for a mesh without triangles or hierarchy; the narrow phase
/// errors.
pub fn octree_mesh_distance<BV: TraversalBv + ConvertBv<Aabb>>(
    tree1: &OcTree,
    tf1: &Transform3s,
    tree2: &BvhModel<BV>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    check_mesh(tree2)?;
    if let Some(root) = tree1.tree().root() {
        Distance {
            solver,
            request,
            result,
        }
        .octree_mesh(tree1, root, &tree1.root_bv(), tree2, 0, tf1, tf2)?;
    }
    Ok(result.min_distance)
}

/// Distance of `tree1` at `tf1` and `tree2` at `tf2`; returns the minimum distance. An
/// empty tree leaves `result` unchanged.
///
/// # Errors
/// The narrow phase errors.
pub fn octree_distance(
    tree1: &OcTree,
    tf1: &Transform3s,
    tree2: &OcTree,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    if let (Some(r1), Some(r2)) = (tree1.tree().root(), tree2.tree().root()) {
        Distance {
            solver,
            request,
            result,
        }
        .octree_octree(
            tree1,
            r1,
            &tree1.root_bv(),
            tree2,
            r2,
            &tree2.root_bv(),
            tf1,
            tf2,
        )?;
    }
    Ok(result.min_distance)
}
