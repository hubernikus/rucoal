//! Triangle meshes and point clouds with a bounding volume hierarchy.
//!
//! A model is built in steps: [`BvhModel::begin_model`], then vertices and triangles are
//! added to [`BvhModel::base`], then [`BvhModel::end_model`] builds the hierarchy.
//! Afterwards the vertices can be replaced or updated (keeping the previous frame), and the
//! hierarchy refitted or rebuilt.

use std::sync::Arc;

use super::bv_fitter::BvFitter;
use super::bv_node::{Bv, BvNode};
use super::bv_splitter::{BvSplitter, SplitMethodType};
use super::bvh_internal::{BvhBuildState, BvhError, BvhModelType, BvhResult};
use crate::Error;
use crate::bv::aabb::Aabb;
use crate::bv::kdop::Kdop;
use crate::bv::kios::Kios;
use crate::bv::obb::Obb;
use crate::bv::obbrss::Obbrss;
use crate::bv::rss::Rss;
use crate::collision::{NodeType, ObjectType};
use crate::math::{Matrix3s, Triangle, Vec3s};
use crate::shape::ConvexBase;
use crate::shape::convex::Convex;
use crate::shape::geometric_shapes_utility::MassProperties;

/// Mutable access to a shared vector, created empty if absent and copied if shared.
fn shared_mut<T: Clone>(v: &mut Option<Arc<Vec<T>>>) -> &mut Vec<T> {
    Arc::make_mut(v.get_or_insert_with(Default::default))
}

/// An empty vector with room for `n` elements, or an error if that room cannot be
/// allocated.
fn with_capacity<T>(n: usize) -> Result<Vec<T>, std::collections::TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)?;
    Ok(v)
}

/// Contents of a shared vector, empty if absent.
fn shared<T>(v: Option<&Arc<Vec<T>>>) -> &[T] {
    v.map_or(&[], |v| v.as_slice())
}

/// Mesh or point cloud data of a BVH model, without the hierarchy.
#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvhModelBase {
    /// Vertices.
    pub vertices: Option<Arc<Vec<Vec3s>>>,
    /// Triangles indexing the vertices; absent for point clouds.
    pub tri_indices: Option<Arc<Vec<Triangle>>>,
    /// Vertices of the previous frame, kept by an update.
    pub prev_vertices: Option<Arc<Vec<Vec3s>>>,
    /// Stage of building.
    pub build_state: BvhBuildState,
    /// Convex polytope of the vertices, once built by
    /// [`BvhModelBase::build_convex_representation`] or [`BvhModelBase::build_convex_hull`].
    /// Copies and serialized models do not carry it.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub convex: Option<Convex<Triangle>>,
    /// Box around the vertices in the model frame, set by
    /// [`BvhModelBase::compute_local_aabb`].
    pub aabb_local: Aabb,
    /// Centre of `aabb_local`.
    pub aabb_center: Vec3s,
    /// Largest distance of a vertex from `aabb_center`.
    pub aabb_radius: f64,
    num_vertex_updated: usize,
}

impl Clone for BvhModelBase {
    /// Copy of the data and the bounding box, without the convex polytope.
    fn clone(&self) -> Self {
        Self {
            vertices: self.vertices.clone(),
            tri_indices: self.tri_indices.clone(),
            prev_vertices: self.prev_vertices.clone(),
            build_state: self.build_state,
            convex: None,
            aabb_local: self.aabb_local,
            aabb_center: self.aabb_center,
            aabb_radius: self.aabb_radius,
            num_vertex_updated: self.num_vertex_updated,
        }
    }
}

impl PartialEq for BvhModelBase {
    /// Equal bounding box, vertices, triangles and previous vertices; the convex polytope
    /// and the build state are not compared.
    fn eq(&self, other: &Self) -> bool {
        self.aabb_center == other.aabb_center
            && self.aabb_radius == other.aabb_radius
            && self.aabb_local == other.aabb_local
            && self.tri_indices == other.tri_indices
            && self.vertices == other.vertices
            && self.prev_vertices == other.prev_vertices
    }
}

impl BvhModelBase {
    /// Number of triangles.
    #[must_use]
    pub fn num_tris(&self) -> usize {
        self.tri_indices.as_ref().map_or(0, |t| t.len())
    }

    /// Number of vertices.
    #[must_use]
    pub fn num_vertices(&self) -> usize {
        self.vertices.as_ref().map_or(0, |v| v.len())
    }

    /// Vertices, empty if absent.
    #[must_use]
    pub fn vertices(&self) -> &[Vec3s] {
        shared(self.vertices.as_ref())
    }

    /// Triangles, empty if absent.
    #[must_use]
    pub fn triangles(&self) -> &[Triangle] {
        shared(self.tri_indices.as_ref())
    }

    /// Kind of model: triangles if it has triangles and vertices, a point cloud if it has
    /// vertices only.
    #[must_use]
    pub fn model_type(&self) -> BvhModelType {
        match (self.num_tris(), self.num_vertices()) {
            (_, 0) => BvhModelType::Unknown,
            (0, _) => BvhModelType::PointCloud,
            _ => BvhModelType::Triangles,
        }
    }

    /// Object type: a BVH.
    #[must_use]
    pub const fn object_type(&self) -> ObjectType {
        ObjectType::Bvh
    }

    /// Adds a vertex.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless building began.
    pub fn add_vertex(&mut self, p: &Vec3s) -> BvhResult {
        if self.build_state != BvhBuildState::Begun {
            return Err(BvhError::BuildOutOfSequence);
        }
        shared_mut(&mut self.vertices).push(*p);
        Ok(())
    }

    /// Adds vertices.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless building began.
    pub fn add_vertices(&mut self, points: &[Vec3s]) -> BvhResult {
        if self.build_state != BvhBuildState::Begun {
            return Err(BvhError::BuildOutOfSequence);
        }
        shared_mut(&mut self.vertices).extend_from_slice(points);
        Ok(())
    }

    /// Adds triangles indexing vertices added before or after.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] if the hierarchy is built.
    pub fn add_triangles(&mut self, triangles: &[Triangle]) -> BvhResult {
        if self.build_state == BvhBuildState::Processed {
            return Err(BvhError::BuildOutOfSequence);
        }
        shared_mut(&mut self.tri_indices).extend_from_slice(triangles);
        Ok(())
    }

    /// Adds a triangle with three new vertices.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] if the hierarchy is built.
    pub fn add_triangle(&mut self, p1: &Vec3s, p2: &Vec3s, p3: &Vec3s) -> BvhResult {
        if self.build_state == BvhBuildState::Processed {
            return Err(BvhError::BuildOutOfSequence);
        }
        let vertices = shared_mut(&mut self.vertices);
        let offset = vertices.len();
        vertices.extend([*p1, *p2, *p3]);
        shared_mut(&mut self.tri_indices).push(Triangle::new(offset, offset + 1, offset + 2));
        Ok(())
    }

    /// Adds the points `ps` of a point cloud.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] if the hierarchy is built.
    pub fn add_sub_model_points(&mut self, ps: &[Vec3s]) -> BvhResult {
        if self.build_state == BvhBuildState::Processed {
            return Err(BvhError::BuildOutOfSequence);
        }
        shared_mut(&mut self.vertices).extend_from_slice(ps);
        Ok(())
    }

    /// Adds a mesh: vertices `ps` and triangles `ts` indexing them.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] if the hierarchy is built.
    pub fn add_sub_model(&mut self, ps: &[Vec3s], ts: &[Triangle]) -> BvhResult {
        if self.build_state == BvhBuildState::Processed {
            return Err(BvhError::BuildOutOfSequence);
        }
        let vertices = shared_mut(&mut self.vertices);
        let offset = vertices.len();
        vertices.extend_from_slice(ps);
        shared_mut(&mut self.tri_indices).extend(
            ts.iter()
                .map(|t| Triangle::new(t[0] + offset, t[1] + offset, t[2] + offset)),
        );
        Ok(())
    }

    /// Starts replacing the vertices of a built model, without keeping the previous frame.
    ///
    /// # Errors
    /// [`BvhError::BuildEmptyPreviousFrame`] unless the hierarchy is built.
    pub fn begin_replace_model(&mut self) -> BvhResult {
        if self.build_state != BvhBuildState::Processed {
            return Err(BvhError::BuildEmptyPreviousFrame);
        }
        self.prev_vertices = None;
        self.num_vertex_updated = 0;
        self.build_state = BvhBuildState::ReplaceBegun;
        Ok(())
    }

    /// Writes the next vertices; writes past the last vertex are dropped but counted, so
    /// ending fails. A convex polytope sharing the vertices sees the new ones.
    fn write_next(&mut self, ps: &[Vec3s]) {
        // Released while writing, so the write does not copy the vertices for it.
        let convex_shares = self.convex.as_mut().is_some_and(|c| {
            let shares = c
                .base
                .points
                .as_ref()
                .zip(self.vertices.as_ref())
                .is_some_and(|(p, v)| Arc::ptr_eq(p, v));
            if shares {
                c.base.points = None;
            }
            shares
        });
        let vertices = shared_mut(&mut self.vertices);
        for p in ps {
            if let Some(v) = vertices.get_mut(self.num_vertex_updated) {
                *v = *p;
            }
            self.num_vertex_updated += 1;
        }
        if let Some(c) = self.convex.as_mut().filter(|_| convex_shares) {
            c.base.points.clone_from(&self.vertices);
        }
    }

    fn replace(&mut self, ps: &[Vec3s]) -> BvhResult {
        if self.build_state != BvhBuildState::ReplaceBegun {
            return Err(BvhError::BuildOutOfSequence);
        }
        self.write_next(ps);
        Ok(())
    }

    /// Replaces the next vertex.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless replacing began.
    pub fn replace_vertex(&mut self, p: &Vec3s) -> BvhResult {
        self.replace(&[*p])
    }

    /// Replaces the next three vertices.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless replacing began.
    pub fn replace_triangle(&mut self, p1: &Vec3s, p2: &Vec3s, p3: &Vec3s) -> BvhResult {
        self.replace(&[*p1, *p2, *p3])
    }

    /// Replaces the next vertices by `ps`.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless replacing began.
    pub fn replace_sub_model(&mut self, ps: &[Vec3s]) -> BvhResult {
        self.replace(ps)
    }

    /// Starts updating the vertices of a built model; the current ones become the previous
    /// frame.
    ///
    /// # Errors
    /// [`BvhError::BuildEmptyPreviousFrame`] unless the hierarchy is built or updated.
    pub fn begin_update_model(&mut self) -> BvhResult {
        if !matches!(
            self.build_state,
            BvhBuildState::Processed | BvhBuildState::Updated
        ) {
            return Err(BvhError::BuildEmptyPreviousFrame);
        }
        if self.prev_vertices.is_some() {
            std::mem::swap(&mut self.prev_vertices, &mut self.vertices);
        } else {
            let n = self.num_vertices();
            self.prev_vertices = self.vertices.replace(Arc::new(vec![Vec3s::zeros(); n]));
        }
        self.num_vertex_updated = 0;
        self.build_state = BvhBuildState::UpdateBegun;
        Ok(())
    }

    fn update(&mut self, ps: &[Vec3s]) -> BvhResult {
        if self.build_state != BvhBuildState::UpdateBegun {
            return Err(BvhError::BuildOutOfSequence);
        }
        self.write_next(ps);
        Ok(())
    }

    /// Updates the next vertex.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless updating began.
    pub fn update_vertex(&mut self, p: &Vec3s) -> BvhResult {
        self.update(&[*p])
    }

    /// Updates the next three vertices.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless updating began.
    pub fn update_triangle(&mut self, p1: &Vec3s, p2: &Vec3s, p3: &Vec3s) -> BvhResult {
        self.update(&[*p1, *p2, *p3])
    }

    /// Updates the next vertices to `ps`.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless updating began.
    pub fn update_sub_model(&mut self, ps: &[Vec3s]) -> BvhResult {
        self.update(ps)
    }

    /// Sets `aabb_local`, `aabb_center` and `aabb_radius` from the vertices.
    pub fn compute_local_aabb(&mut self) {
        let mut aabb = Aabb::default();
        for v in self.vertices() {
            aabb += *v;
        }
        self.aabb_center = aabb.center();
        let mut radius: f64 = 0.0;
        for v in self.vertices() {
            let r = (self.aabb_center - v).norm_squared();
            if r > radius {
                radius = r;
            }
        }
        self.aabb_radius = radius.sqrt();
        self.aabb_local = aabb;
    }

    /// Sets `convex` to the polytope of the vertices and triangles, unless it is set.
    ///
    /// It does not check that the model is convex. With `share_memory` the polytope shares
    /// the vertex and triangle vectors, so it sees vertices replaced or updated later; its
    /// other data is not recomputed.
    /// Does nothing without vertices or triangles.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] for more than `u32::MAX` vertices or triangles.
    pub fn build_convex_representation(&mut self, share_memory: bool) -> Result<(), Error> {
        let (Some(vertices), Some(triangles)) = (&self.vertices, &self.tri_indices) else {
            return Ok(());
        };
        if self.convex.is_none() {
            let (points, polygons) = if share_memory {
                (Arc::clone(vertices), Arc::clone(triangles))
            } else {
                (Arc::new(vertices.to_vec()), Arc::new(triangles.to_vec()))
            };
            self.convex = Some(Convex::new(points, polygons)?);
        }
        Ok(())
    }

    /// Sets `convex` to the convex hull of the vertices, triangulated if `keep_triangle`;
    /// see [`ConvexBase::convex_hull`].
    ///
    /// Returns true if the hull has as many vertices as the model, which neither proves
    /// nor is needed for the model to be convex.
    ///
    /// # Errors
    /// The errors of [`ConvexBase::convex_hull`].
    pub fn build_convex_hull(
        &mut self,
        keep_triangle: bool,
        qhull_command: Option<&str>,
    ) -> Result<bool, Error> {
        let hull = ConvexBase::convex_hull(self.vertices(), keep_triangle, qhull_command)?;
        let same = self.num_vertices() == hull.base.num_points as usize;
        self.convex = Some(hull);
        Ok(same)
    }

    /// Whether every triangle indexes existing vertices.
    fn triangles_index_vertices(&self) -> bool {
        let n = self.num_vertices();
        self.triangles().iter().all(|t| (0..3).all(|j| t[j] < n))
    }

    /// Calls `f(v1, v2, v3)` with the vertices of each triangle; false without vertices or
    /// triangles, or if a triangle indexes a missing vertex.
    fn for_each_triangle(&self, mut f: impl FnMut(&Vec3s, &Vec3s, &Vec3s)) -> bool {
        let (Some(vertices), Some(triangles)) = (&self.vertices, &self.tri_indices) else {
            return false;
        };
        if !self.triangles_index_vertices() {
            return false;
        }
        for t in triangles.iter() {
            f(&vertices[t[0]], &vertices[t[1]], &vertices[t[2]]);
        }
        true
    }
}

/// Mass properties of the solid a closed, outward-oriented mesh bounds, with unit density;
/// zero without vertices or triangles, or if a triangle indexes a missing vertex.
impl MassProperties for BvhModelBase {
    fn compute_com(&self) -> Vec3s {
        let mut vol = 0.0;
        let mut com = Vec3s::zeros();
        if !self.for_each_triangle(|v1, v2, v3| {
            let d_six_vol = v1.cross(v2).dot(v3);
            vol += d_six_vol;
            com += (v1 + v2 + v3) * d_six_vol;
        }) {
            return com;
        }
        com / (vol * 4.0)
    }

    fn compute_volume(&self) -> f64 {
        let mut vol = 0.0;
        self.for_each_triangle(|v1, v2, v3| vol += v1.cross(v2).dot(v3));
        vol / 6.0
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let mut c = Matrix3s::zeros();
        let c_canonical = Matrix3s::new(
            1.0 / 60.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 60.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 60.0,
        );
        if !self.for_each_triangle(|v1, v2, v3| {
            let a = Matrix3s::from_rows(&[v1.transpose(), v2.transpose(), v3.transpose()]);
            c += a.transpose() * c_canonical * a * v1.cross(v2).dot(v3);
        }) {
            return c;
        }
        Matrix3s::identity() * c.trace() - c
    }
}

/// Mesh or point cloud with a hierarchy of `BV` bounding volumes.
///
/// Nodes are stored in depth-first order, each inner node's children next to each other.
/// Leaves hold one primitive (a triangle, or a vertex of a point cloud). The volumes are
/// in the model frame unless [`BvhModel::make_parent_relative`] made them relative.
#[derive(Clone, Debug, Default)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(remote = "Self")
)]
pub struct BvhModel<BV> {
    /// Mesh or point cloud data.
    pub base: BvhModelBase,
    /// Rule splitting a node's primitives between its children.
    pub split_method: SplitMethodType,
    bvs: Vec<BvNode<BV>>,
    primitive_indices: Vec<usize>,
    num_bvs: usize,
}

#[cfg(feature = "serde")]
serde_checked!(BvhModel<BV>, check);

impl<BV> BvhModel<BV> {
    /// Whether every index points into its array and the nodes form a tree: children
    /// follow their parent, no node has two parents, and a built model has a node per
    /// primitive and its root.
    fn check(&self) -> Result<(), &'static str> {
        let base = &self.base;
        let num_vertices = base.num_vertices();
        let num_primitives = match base.num_tris() {
            0 => num_vertices,
            n => n,
        };
        if !base.triangles_index_vertices()
            || base
                .prev_vertices
                .as_ref()
                .is_some_and(|p| p.len() != num_vertices)
        {
            return Err("a triangle indexes a missing vertex or the frames differ in size");
        }
        let built = !matches!(
            base.build_state,
            BvhBuildState::Empty | BvhBuildState::Begun
        );
        if self.num_bvs > self.bvs.len()
            || self.primitive_indices.iter().any(|&p| p >= num_primitives)
            || built
                && (num_primitives == 0
                    || self.num_bvs == 0
                    || self.bvs.len() < 2 * num_primitives - 1
                    || self.primitive_indices.len() != num_primitives)
        {
            return Err("the hierarchy does not fit the primitives");
        }
        // A node that is the child of two parents would make traversals exponential.
        let mut has_parent = vec![false; self.num_bvs];
        for (i, node) in self.bvs[..self.num_bvs].iter().enumerate() {
            let n = node.base;
            let fits = if n.is_leaf() {
                n.primitive_id() < num_primitives
            } else {
                n.left_child() > i
                    && n.left_child() < self.num_bvs - 1
                    && !std::mem::replace(&mut has_parent[n.left_child()], true)
                    && !std::mem::replace(&mut has_parent[n.right_child()], true)
            };
            let primitives_fit = n
                .first_primitive
                .checked_add(n.num_primitives)
                .is_some_and(|end| end <= self.primitive_indices.len());
            if !fits || !primitives_fit {
                return Err("a node indexes a missing node or primitive");
            }
        }
        Ok(())
    }
}

impl<BV: PartialEq> PartialEq for BvhModel<BV> {
    /// Equal data and equal nodes.
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base && self.bvs[..self.num_bvs] == other.bvs[..other.num_bvs]
    }
}

impl<BV: Bv> BvhModel<BV> {
    /// Empty model splitting at the mean.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Node `i`.
    ///
    /// # Panics
    /// If `i` is not below [`BvhModel::get_num_bvs`].
    #[must_use]
    pub fn get_bv(&self, i: usize) -> &BvNode<BV> {
        &self.bvs[..self.num_bvs][i]
    }

    /// Mutable node `i`.
    ///
    /// # Panics
    /// If `i` is not below [`BvhModel::get_num_bvs`].
    pub fn get_bv_mut(&mut self, i: usize) -> &mut BvNode<BV> {
        &mut self.bvs[..self.num_bvs][i]
    }

    /// Number of nodes.
    #[must_use]
    pub const fn get_num_bvs(&self) -> usize {
        self.num_bvs
    }

    /// All nodes.
    #[must_use]
    pub fn bvs(&self) -> &[BvNode<BV>] {
        &self.bvs[..self.num_bvs]
    }

    /// Primitives in hierarchy order: node `n` holds
    /// `primitive_indices[n.first_primitive..][..n.num_primitives]`.
    #[must_use]
    pub fn primitive_indices(&self) -> &[usize] {
        &self.primitive_indices
    }

    /// Node type of the volumes.
    #[must_use]
    pub const fn node_type(&self) -> NodeType {
        BV::NODE_TYPE
    }

    /// Approximate memory use in bytes of the nodes, triangles, vertices and the model.
    #[must_use]
    pub fn mem_usage(&self) -> usize {
        size_of::<BV>() * self.num_bvs
            + size_of::<Triangle>() * self.base.num_tris()
            + size_of::<Vec3s>() * self.base.num_vertices()
            + size_of::<Self>()
    }

    fn delete_bvs(&mut self) {
        self.bvs = Vec::new();
        self.primitive_indices = Vec::new();
        self.num_bvs = 0;
    }

    /// Starts building, room reserved for `num_tris` triangles and `num_vertices` vertices
    /// (at least 8 each).
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] if building began before; the model is then
    /// cleared and left empty, so building must begin again.
    /// [`BvhError::ModelOutOfMemory`] if the room cannot be allocated; the model is then
    /// left empty.
    pub fn begin_model(&mut self, num_tris: usize, num_vertices: usize) -> BvhResult {
        let restarted = self.base.build_state != BvhBuildState::Empty;
        if restarted {
            self.base.prev_vertices = None;
            self.delete_bvs();
        }
        let (Ok(tris), Ok(vertices)) = (
            with_capacity(num_tris.max(8)),
            with_capacity(num_vertices.max(8)),
        ) else {
            self.base.tri_indices = None;
            self.base.vertices = None;
            self.base.build_state = BvhBuildState::Empty;
            return Err(BvhError::ModelOutOfMemory);
        };
        self.base.tri_indices = Some(Arc::new(tris));
        self.base.vertices = Some(Arc::new(vertices));
        if restarted {
            self.base.build_state = BvhBuildState::Empty;
            return Err(BvhError::BuildOutOfSequence);
        }
        self.base.build_state = BvhBuildState::Begun;
        Ok(())
    }

    /// Ends building and builds the hierarchy.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless building began,
    /// [`BvhError::BuildEmptyModel`] without triangles and vertices,
    /// [`BvhError::IncorrectData`] if a triangle indexes a missing vertex; building then
    /// stays begun.
    pub fn end_model(&mut self) -> BvhResult {
        if self.base.build_state != BvhBuildState::Begun {
            return Err(BvhError::BuildOutOfSequence);
        }
        let (num_tris, num_vertices) = (self.base.num_tris(), self.base.num_vertices());
        if num_tris == 0 && num_vertices == 0 {
            return Err(BvhError::BuildEmptyModel);
        }
        if !self.base.triangles_index_vertices() {
            return Err(BvhError::IncorrectData);
        }
        if num_tris == 0 {
            self.base.tri_indices = None;
        }
        if num_vertices == 0 {
            self.base.vertices = None;
        }
        let num_primitives = if num_tris == 0 {
            num_vertices
        } else {
            num_tris
        };
        self.bvs = vec![BvNode::default(); 2 * num_primitives - 1];
        self.primitive_indices = vec![0; num_primitives];
        self.num_bvs = 0;
        // As in the reference, an unsupported model still counts as processed.
        let _ = self.build_tree();
        self.base.build_state = BvhBuildState::Processed;
        Ok(())
    }

    /// Ends replacing; refits the hierarchy (bottom-up or top-down) or rebuilds it.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless replacing began,
    /// [`BvhError::IncorrectData`] unless every vertex was replaced.
    pub fn end_replace_model(&mut self, refit: bool, bottomup: bool) -> BvhResult {
        if self.base.build_state != BvhBuildState::ReplaceBegun {
            return Err(BvhError::BuildOutOfSequence);
        }
        if self.base.num_vertex_updated != self.base.num_vertices() {
            return Err(BvhError::IncorrectData);
        }
        let _ = if refit {
            self.refit_tree(bottomup)
        } else {
            self.build_tree()
        };
        self.base.build_state = BvhBuildState::Processed;
        Ok(())
    }

    /// Ends updating; refits the hierarchy around both frames, rebuilding it first unless
    /// `refit`.
    ///
    /// # Errors
    /// [`BvhError::BuildOutOfSequence`] unless updating began,
    /// [`BvhError::IncorrectData`] unless every vertex was updated.
    pub fn end_update_model(&mut self, refit: bool, bottomup: bool) -> BvhResult {
        if self.base.build_state != BvhBuildState::UpdateBegun {
            return Err(BvhError::BuildOutOfSequence);
        }
        if self.base.num_vertex_updated != self.base.num_vertices() {
            return Err(BvhError::IncorrectData);
        }
        if !refit {
            let _ = self.build_tree();
        }
        let _ = self.refit_tree(bottomup);
        self.base.build_state = BvhBuildState::Updated;
        Ok(())
    }

    /// Builds the hierarchy from the current vertices.
    fn build_tree(&mut self) -> BvhResult {
        let base = &self.base;
        let model_type = base.model_type();
        let fitter = BvFitter {
            vertices: base.vertices(),
            prev_vertices: None,
            tri_indices: base.tri_indices.as_deref().map(Vec::as_slice),
            model_type,
        };
        let splitter = BvSplitter::new(
            self.split_method,
            fitter.vertices,
            fitter.tri_indices,
            model_type,
        );
        self.num_bvs = 1;
        let num_primitives = match model_type {
            BvhModelType::Triangles => base.num_tris(),
            BvhModelType::PointCloud => base.num_vertices(),
            BvhModelType::Unknown => return Err(BvhError::UnsupportedFunction),
        };
        for (i, id) in self.primitive_indices[..num_primitives]
            .iter_mut()
            .enumerate()
        {
            *id = i;
        }
        let mut builder = Builder {
            fitter,
            splitter,
            bvs: &mut self.bvs,
            primitive_indices: &mut self.primitive_indices,
            num_bvs: &mut self.num_bvs,
        };
        let bv = builder
            .fitter
            .fit(&builder.primitive_indices[..num_primitives]);
        builder.recurse(0, 0, num_primitives, bv);
        Ok(())
    }

    /// Refits every volume to the current (and previous) vertices, keeping the tree.
    fn refit_tree(&mut self, bottomup: bool) -> BvhResult {
        if bottomup {
            self.recursive_refit_tree_bottomup(0)
        } else {
            self.refit_tree_topdown();
            Ok(())
        }
    }

    /// Fits each leaf to its primitive and each inner node to the merge of its children.
    fn recursive_refit_tree_bottomup(&mut self, bv_id: usize) -> BvhResult {
        let node = self.bvs[bv_id].base;
        if node.is_leaf() {
            let base = &self.base;
            let primitive_id = node.primitive_id();
            let vertices = base.vertices();
            let prev = base.prev_vertices.as_deref();
            let bv = match base.model_type() {
                BvhModelType::PointCloud => match prev {
                    Some(prev) => BV::fit(&[prev[primitive_id], vertices[primitive_id]]),
                    None => BV::fit(&vertices[primitive_id..=primitive_id]),
                },
                BvhModelType::Triangles => {
                    let t = base.triangles()[primitive_id];
                    let current = [vertices[t[0]], vertices[t[1]], vertices[t[2]]];
                    match prev {
                        Some(prev) => BV::fit(&[
                            prev[t[0]], prev[t[1]], prev[t[2]], current[0], current[1], current[2],
                        ]),
                        None => BV::fit(&current),
                    }
                }
                BvhModelType::Unknown => return Err(BvhError::UnsupportedFunction),
            };
            self.bvs[bv_id].bv = bv;
        } else {
            let _ = self.recursive_refit_tree_bottomup(node.left_child());
            let _ = self.recursive_refit_tree_bottomup(node.right_child());
            self.bvs[bv_id].bv = self.bvs[node.left_child()].bv + self.bvs[node.right_child()].bv;
        }
        Ok(())
    }

    /// Fits every node to its primitives, in both frames if there is a previous one.
    fn refit_tree_topdown(&mut self) {
        let base = &self.base;
        let fitter = BvFitter {
            vertices: base.vertices(),
            prev_vertices: base.prev_vertices.as_deref().map(Vec::as_slice),
            tri_indices: base.tri_indices.as_deref().map(Vec::as_slice),
            model_type: base.model_type(),
        };
        for node in &mut self.bvs[..self.num_bvs] {
            let first = node.base.first_primitive;
            node.bv = fitter.fit(&self.primitive_indices[first..first + node.base.num_primitives]);
        }
    }

    /// Expresses every volume in the frame of its parent's volume (the root in the model
    /// frame), which saves a transformation per node when traversing.
    ///
    /// Oriented boxes and rectangles get relative axes and centres; other volumes are only
    /// moved by the parent centre.
    pub fn make_parent_relative(&mut self) {
        if self.num_bvs > 0 {
            self.make_parent_relative_recurse(0, &Matrix3s::identity(), &Vec3s::zeros());
        }
    }

    fn make_parent_relative_recurse(
        &mut self,
        bv_id: usize,
        parent_axes: &Matrix3s,
        parent_c: &Vec3s,
    ) {
        let node = self.bvs[bv_id];
        if !node.base.is_leaf() {
            let (axes, c) = node.bv.child_frame(parent_axes);
            self.make_parent_relative_recurse(node.base.left_child(), &axes, &c);
            self.make_parent_relative_recurse(node.base.right_child(), &axes, &c);
        }
        self.bvs[bv_id]
            .bv
            .make_parent_relative(parent_axes, parent_c);
    }
}

/// State of a hierarchy build.
struct Builder<'a, 'b, BV> {
    fitter: BvFitter<'a>,
    splitter: BvSplitter<'a>,
    bvs: &'b mut [BvNode<BV>],
    primitive_indices: &'b mut [usize],
    num_bvs: &'b mut usize,
}

impl<BV: Bv> Builder<'_, '_, BV> {
    /// Stores `bv`, fitted to the primitives of node `bv_id`, then splits them between two
    /// new children by the side of the split plane their centres lie on, or in halves if all
    /// lie on one side.
    ///
    /// Both children are fitted before descending, together, which gives the same volumes
    /// since a subtree only reorders its own primitives.
    fn recurse(&mut self, bv_id: usize, first_primitive: usize, num_primitives: usize, bv: BV) {
        let ids = &mut self.primitive_indices[first_primitive..first_primitive + num_primitives];
        self.splitter.compute_rule(&bv, ids);
        let node = &mut self.bvs[bv_id];
        node.bv = bv;
        node.base.first_primitive = first_primitive;
        node.base.num_primitives = num_primitives;
        if num_primitives == 1 {
            node.base.first_child = -(ids[0].cast_signed() + 1);
            return;
        }
        let first_child = *self.num_bvs;
        node.base.first_child = first_child.cast_signed();
        *self.num_bvs += 2;
        let vertices = self.fitter.vertices;
        let mut c1 = 0;
        for i in 0..num_primitives {
            let p = match (self.fitter.model_type, self.fitter.tri_indices) {
                (BvhModelType::Triangles, Some(ts)) => {
                    let t = ts[ids[i]];
                    (vertices[t[0]] + vertices[t[1]] + vertices[t[2]]) / 3.0
                }
                _ => vertices[ids[i]],
            };
            if !self.splitter.apply(&p) {
                ids.swap(i, c1);
                c1 += 1;
            }
        }
        if c1 == 0 || c1 == num_primitives {
            c1 = num_primitives / 2;
        }
        let (left, right) = ids.split_at(c1);
        let [bv1, bv2] = BV::fit_primitives_pair(&self.fitter, [left, right]);
        self.recurse(first_child, first_primitive, c1, bv1);
        self.recurse(
            first_child + 1,
            first_primitive + c1,
            num_primitives - c1,
            bv2,
        );
    }
}

/// A BVH model of any bounding volume type.
#[derive(Clone, Debug, PartialEq)]
pub enum AnyBvhModel {
    /// Axis-aligned boxes.
    Aabb(BvhModel<Aabb>),
    /// Oriented boxes.
    Obb(BvhModel<Obb>),
    /// Swept rectangles.
    Rss(BvhModel<Rss>),
    /// Sphere intersections.
    Kios(BvhModel<Kios>),
    /// Oriented boxes with swept rectangles.
    Obbrss(BvhModel<Obbrss>),
    /// 16-DOPs.
    Kdop16(BvhModel<Kdop<16>>),
    /// 18-DOPs.
    Kdop18(BvhModel<Kdop<18>>),
    /// 24-DOPs.
    Kdop24(BvhModel<Kdop<24>>),
}

/// Evaluates `$e` with `$m` bound to the model inside `$any`.
macro_rules! with_model {
    ($any:expr, $m:ident => $e:expr) => {
        match $any {
            AnyBvhModel::Aabb($m) => $e,
            AnyBvhModel::Obb($m) => $e,
            AnyBvhModel::Rss($m) => $e,
            AnyBvhModel::Kios($m) => $e,
            AnyBvhModel::Obbrss($m) => $e,
            AnyBvhModel::Kdop16($m) => $e,
            AnyBvhModel::Kdop18($m) => $e,
            AnyBvhModel::Kdop24($m) => $e,
        }
    };
}

impl AnyBvhModel {
    /// Empty model with volumes of `node_type`; `None` for a type that is no volume.
    #[must_use]
    pub fn new(node_type: NodeType) -> Option<Self> {
        Some(match node_type {
            NodeType::BvAabb => Self::Aabb(BvhModel::new()),
            NodeType::BvObb => Self::Obb(BvhModel::new()),
            NodeType::BvRss => Self::Rss(BvhModel::new()),
            NodeType::BvKios => Self::Kios(BvhModel::new()),
            NodeType::BvObbrss => Self::Obbrss(BvhModel::new()),
            NodeType::BvKdop16 => Self::Kdop16(BvhModel::new()),
            NodeType::BvKdop18 => Self::Kdop18(BvhModel::new()),
            NodeType::BvKdop24 => Self::Kdop24(BvhModel::new()),
            _ => return None,
        })
    }

    /// Mesh or point cloud data.
    #[must_use]
    pub const fn base(&self) -> &BvhModelBase {
        with_model!(self, m => &m.base)
    }

    /// Mutable mesh or point cloud data.
    pub const fn base_mut(&mut self) -> &mut BvhModelBase {
        with_model!(self, m => &mut m.base)
    }

    /// Node type of the volumes.
    #[must_use]
    pub const fn node_type(&self) -> NodeType {
        with_model!(self, m => m.node_type())
    }

    /// Number of nodes.
    #[must_use]
    pub const fn get_num_bvs(&self) -> usize {
        with_model!(self, m => m.get_num_bvs())
    }

    /// See [`BvhModel::mem_usage`].
    #[must_use]
    pub fn mem_usage(&self) -> usize {
        with_model!(self, m => m.mem_usage())
    }

    /// See [`BvhModel::begin_model`].
    ///
    /// # Errors
    /// As [`BvhModel::begin_model`].
    pub fn begin_model(&mut self, num_tris: usize, num_vertices: usize) -> BvhResult {
        with_model!(self, m => m.begin_model(num_tris, num_vertices))
    }

    /// See [`BvhModel::end_model`].
    ///
    /// # Errors
    /// As [`BvhModel::end_model`].
    pub fn end_model(&mut self) -> BvhResult {
        with_model!(self, m => m.end_model())
    }

    /// See [`BvhModel::end_replace_model`].
    ///
    /// # Errors
    /// As [`BvhModel::end_replace_model`].
    pub fn end_replace_model(&mut self, refit: bool, bottomup: bool) -> BvhResult {
        with_model!(self, m => m.end_replace_model(refit, bottomup))
    }

    /// See [`BvhModel::end_update_model`].
    ///
    /// # Errors
    /// As [`BvhModel::end_update_model`].
    pub fn end_update_model(&mut self, refit: bool, bottomup: bool) -> BvhResult {
        with_model!(self, m => m.end_update_model(refit, bottomup))
    }

    /// See [`BvhModel::make_parent_relative`].
    pub fn make_parent_relative(&mut self) {
        with_model!(self, m => m.make_parent_relative());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> (Vec<Vec3s>, Vec<Triangle>) {
        (
            vec![
                Vec3s::new(0.0, 0.0, 0.0),
                Vec3s::new(1.0, 0.0, 0.0),
                Vec3s::new(1.0, 1.0, 0.0),
                Vec3s::new(0.0, 1.0, 0.0),
            ],
            vec![Triangle::new(0, 1, 2), Triangle::new(0, 2, 3)],
        )
    }

    /// True if `p` is in `b`, up to rounding on its faces.
    fn inside(b: &Obb, p: &Vec3s) -> bool {
        let local = b.axes.transpose() * (p - b.to);
        (0..3).all(|i| local[i].abs() <= b.extent[i] + 1e-12)
    }

    fn built() -> BvhModel<Obbrss> {
        let (ps, ts) = square();
        let mut m = BvhModel::new();
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.base.add_sub_model(&ps, &ts), Ok(()));
        assert_eq!(m.end_model(), Ok(()));
        m
    }

    #[test]
    fn builds_one_leaf_per_triangle() {
        let m = built();
        assert_eq!(m.base.build_state, BvhBuildState::Processed);
        assert_eq!(m.base.model_type(), BvhModelType::Triangles);
        assert_eq!(m.get_num_bvs(), 3);
        let root = m.get_bv(0).base;
        assert_eq!((root.left_child(), root.right_child()), (1, 2));
        let mut leaves: Vec<usize> = m.bvs()[1..].iter().map(|n| n.base.primitive_id()).collect();
        leaves.sort_unstable();
        assert_eq!(leaves, [0, 1]);
        assert_eq!(m.primitive_indices().len(), 2);
    }

    #[test]
    fn steps_out_of_order_fail() {
        let mut m = BvhModel::<Obb>::new();
        assert_eq!(m.end_model(), Err(BvhError::BuildOutOfSequence));
        assert_eq!(
            m.base.add_vertex(&Vec3s::zeros()),
            Err(BvhError::BuildOutOfSequence)
        );
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.end_model(), Err(BvhError::BuildEmptyModel));
        assert_eq!(m.begin_model(0, 0), Err(BvhError::BuildOutOfSequence));
        assert_eq!(m.base.build_state, BvhBuildState::Empty);

        let mut m = built();
        assert_eq!(
            m.base.add_vertex(&Vec3s::zeros()),
            Err(BvhError::BuildOutOfSequence)
        );
        assert_eq!(
            m.end_replace_model(true, true),
            Err(BvhError::BuildOutOfSequence)
        );
        assert_eq!(m.base.begin_replace_model(), Ok(()));
        assert_eq!(m.base.replace_vertex(&Vec3s::zeros()), Ok(()));
        assert_eq!(
            m.end_replace_model(true, true),
            Err(BvhError::IncorrectData)
        );
    }

    #[test]
    fn begin_model_reports_failed_allocation() {
        let mut m = BvhModel::<Obbrss>::new();
        assert_eq!(
            m.begin_model(usize::MAX, 0),
            Err(BvhError::ModelOutOfMemory)
        );
        assert_eq!(m.base.build_state, BvhBuildState::Empty);
        assert_eq!(m.begin_model(0, 0), Ok(()));
    }

    #[test]
    fn end_model_rejects_triangles_indexing_missing_vertices() {
        let (ps, _) = square();
        let mut m = BvhModel::<Obbrss>::new();
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.base.add_vertices(&ps), Ok(()));
        assert_eq!(m.base.add_triangles(&[Triangle::new(0, 1, 4)]), Ok(()));
        assert_eq!(m.end_model(), Err(BvhError::IncorrectData));
        assert_eq!(m.base.build_state, BvhBuildState::Begun);
        assert_eq!(m.get_num_bvs(), 0);
        assert_eq!(m.base.compute_volume(), 0.0);

        let mut m = BvhModel::<Obb>::new();
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.base.add_triangles(&[Triangle::new(0, 1, 2)]), Ok(()));
        assert_eq!(m.end_model(), Err(BvhError::IncorrectData));
    }

    #[test]
    fn replace_refits_around_the_new_vertices() {
        let mut m = built();
        let (ps, _) = square();
        let moved: Vec<Vec3s> = ps.iter().map(|p| p * 2.0 + Vec3s::z()).collect();
        assert_eq!(m.base.begin_replace_model(), Ok(()));
        assert_eq!(m.base.replace_sub_model(&moved), Ok(()));
        assert_eq!(m.end_replace_model(true, true), Ok(()));
        assert_eq!(m.base.vertices(), moved.as_slice());
        for p in &moved {
            assert!(inside(&m.get_bv(0).bv.obb, p));
        }
    }

    #[test]
    fn update_keeps_the_previous_frame() {
        let mut m = built();
        let (ps, _) = square();
        let moved: Vec<Vec3s> = ps.iter().map(|p| p + Vec3s::new(0.0, 0.0, 3.0)).collect();
        assert_eq!(m.base.begin_update_model(), Ok(()));
        assert_eq!(m.base.update_sub_model(&moved), Ok(()));
        assert_eq!(m.end_update_model(true, false), Ok(()));
        assert_eq!(m.base.build_state, BvhBuildState::Updated);
        assert_eq!(m.base.prev_vertices.as_deref(), Some(&ps));
        for p in ps.iter().chain(&moved) {
            assert!(inside(&m.get_bv(0).bv.obb, p));
        }
    }

    #[test]
    fn copies_drop_the_convex_polytope_and_compare_the_local_aabb() {
        let mut m = built();
        assert_eq!(m.base.build_convex_representation(false), Ok(()));
        let copy = m.clone();
        assert!(copy.base.convex.is_none());
        assert_eq!(copy, m);
        m.base.compute_local_aabb();
        assert_ne!(copy, m);
    }

    #[test]
    fn shared_convex_sees_replaced_and_updated_vertices() {
        let (ps, _) = square();
        let points = |m: &BvhModel<Obbrss>| {
            m.base
                .convex
                .as_ref()
                .and_then(|c| c.base.points.as_deref().cloned())
        };
        for share in [false, true] {
            let mut m = built();
            assert_eq!(m.base.build_convex_representation(share), Ok(()));
            let moved: Vec<Vec3s> = ps.iter().map(|p| p * 2.0).collect();
            assert_eq!(m.base.begin_replace_model(), Ok(()));
            assert_eq!(m.base.replace_sub_model(&moved), Ok(()));
            assert_eq!(m.end_replace_model(true, true), Ok(()));
            assert_eq!(points(&m), Some(if share { &moved } else { &ps }).cloned());
            // The first update writes new vectors; the second writes the shared one again.
            for (k, writes_shared) in [(3.0, false), (4.0, true)] {
                let next: Vec<Vec3s> = ps.iter().map(|p| p * k).collect();
                assert_eq!(m.base.begin_update_model(), Ok(()));
                assert_eq!(m.base.update_sub_model(&next), Ok(()));
                assert_eq!(m.end_update_model(true, true), Ok(()));
                let want = match (share, writes_shared) {
                    (false, _) => &ps,
                    (true, false) => &moved,
                    (true, true) => &next,
                };
                assert_eq!(points(&m).as_ref(), Some(want));
            }
        }
    }

    #[test]
    fn local_aabb_and_mass_of_a_unit_cube() {
        let ps: Vec<Vec3s> = (0..8)
            .map(|i| Vec3s::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2)))
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let ts: Vec<Triangle> = quads
            .iter()
            .flat_map(|q| {
                [
                    Triangle::new(q[0], q[1], q[2]),
                    Triangle::new(q[0], q[2], q[3]),
                ]
            })
            .collect();
        let mut m = AnyBvhModel::new(NodeType::BvAabb).unwrap_or_else(|| unreachable!());
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.base_mut().add_sub_model(&ps, &ts), Ok(()));
        assert_eq!(m.end_model(), Ok(()));
        m.base_mut().compute_local_aabb();
        let base = m.base();
        assert_eq!(base.aabb_local.max, Vec3s::repeat(1.0));
        assert_eq!(base.aabb_center, Vec3s::repeat(0.5));
        assert!((base.compute_volume() - 1.0).abs() < 1e-12);
        assert!((base.compute_com() - Vec3s::repeat(0.5)).norm() < 1e-12);
        let inertia = base.compute_moment_of_inertia_related_to_com();
        assert!((inertia - Matrix3s::identity() / 6.0).norm() < 1e-12);
    }

    #[test]
    fn parent_relative_volumes_sit_in_their_parent_frame() {
        let mut m = BvhModel::<Obb>::new();
        let (ps, ts) = square();
        let shifted: Vec<Vec3s> = ps.iter().map(|p| p + Vec3s::new(5.0, 0.0, 0.0)).collect();
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.base.add_sub_model(&shifted, &ts), Ok(()));
        assert_eq!(m.end_model(), Ok(()));
        let world = m.clone();
        m.make_parent_relative();
        let root = world.get_bv(0).bv;
        for i in 1..3 {
            let (child, rel) = (world.get_bv(i).bv, m.get_bv(i).bv);
            let want = root.axes.transpose() * (child.to - root.to);
            assert!((rel.to - want).norm() < 1e-12);
        }
    }

    #[test]
    fn any_model_covers_every_bounding_volume() {
        for t in [
            NodeType::BvAabb,
            NodeType::BvObb,
            NodeType::BvRss,
            NodeType::BvKios,
            NodeType::BvObbrss,
            NodeType::BvKdop16,
            NodeType::BvKdop18,
            NodeType::BvKdop24,
        ] {
            assert_eq!(AnyBvhModel::new(t).map(|m| m.node_type()), Some(t));
        }
        assert!(AnyBvhModel::new(NodeType::GeomBox).is_none());
    }

    /// Whether `m` with `corrupt` applied fails to deserialize.
    #[cfg(feature = "serde")]
    fn rejected(corrupt: impl FnOnce(&mut BvhModel<Obbrss>)) -> bool {
        let mut m = built();
        corrupt(&mut m);
        let state = rmp_serde::to_vec(&m).unwrap();
        rmp_serde::from_slice::<BvhModel<Obbrss>>(&state).is_err()
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserialize_rejects_shared_children() {
        let (mut ps, mut ts) = square();
        ps.extend(square().0.iter().map(|p| p + Vec3s::new(2.0, 0.0, 0.0)));
        ts.extend(
            square()
                .1
                .iter()
                .map(|t| Triangle::new(t[0] + 4, t[1] + 4, t[2] + 4)),
        );
        let mut m = BvhModel::<Obbrss>::new();
        assert_eq!(m.begin_model(0, 0), Ok(()));
        assert_eq!(m.base.add_sub_model(&ps, &ts), Ok(()));
        assert_eq!(m.end_model(), Ok(()));
        let (a, b) = (m.bvs[0].base.left_child(), m.bvs[0].base.right_child());
        assert!(!m.bvs[a].base.is_leaf() && !m.bvs[b].base.is_leaf());
        let state = rmp_serde::to_vec(&m).unwrap();
        assert!(rmp_serde::from_slice::<BvhModel<Obbrss>>(&state).is_ok());
        // The second inner node takes the first one's children too.
        m.bvs[b].base.first_child = m.bvs[a].base.first_child;
        let state = rmp_serde::to_vec(&m).unwrap();
        assert!(rmp_serde::from_slice::<BvhModel<Obbrss>>(&state).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserialize_rejects_bad_indices() {
        assert!(!rejected(|_| {}));
        assert!(rejected(|m| m.bvs[0].base.first_child = 0));
        assert!(rejected(|m| m.bvs[0].base.first_child = 2));
        assert!(rejected(|m| m.bvs[1].base.first_child = -3));
        assert!(rejected(|m| m.bvs[1].base.first_primitive = usize::MAX));
        assert!(rejected(|m| m.primitive_indices[0] = 2));
        assert!(rejected(|m| m.primitive_indices.pop().map_or((), drop)));
        assert!(rejected(|m| m.num_bvs = 4));
        assert!(rejected(|m| m.num_bvs = 0));

        assert!(rejected(|m| {
            Arc::make_mut(m.base.tri_indices.as_mut().unwrap())[1] = Triangle::new(0, 2, 4);
        }));
        assert!(rejected(
            |m| m.base.prev_vertices = Some(Arc::new(vec![Vec3s::zeros()]))
        ));
    }
}
