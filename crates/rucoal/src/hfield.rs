//! Height fields: a regular grid of elevations over a rectangle, with a bounding volume
//! hierarchy over its cells.

use std::fmt::Debug;

use crate::Error;
use crate::bv::aabb::{Aabb, ConvertBv};
use crate::bv::obbrss::Obbrss;
use crate::collision::{CollisionGeometry, NodeType, ObjectType};
use crate::math::{Matrix3s, MatrixXs, Vec3s, VecXs};
use crate::traversal::OrientedBv;

/// Faces of a cell that can report contacts, as bits of
/// [`HfNodeBase::contact_active_faces`].
pub mod face_orientation {
    /// Top face.
    pub const TOP: i32 = 1;
    /// Bottom face; shares the bit of the top face.
    pub const BOTTOM: i32 = 1;
    /// Side at the first row.
    pub const NORTH: i32 = 2;
    /// Side at the last column.
    pub const EAST: i32 = 4;
    /// Side at the last row.
    pub const SOUTH: i32 = 8;
    /// Side at the first column.
    pub const WEST: i32 = 16;
}

/// Node of a height field hierarchy without its bounding volume: the block of cells it
/// covers and their highest elevation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HfNodeBase {
    /// Index of the first child; the second follows it.
    pub first_child: usize,
    /// First column of the block; `usize::MAX` until built.
    pub x_id: usize,
    /// Number of cells along the columns.
    pub x_size: usize,
    /// First row of the block; `usize::MAX` until built.
    pub y_id: usize,
    /// Number of cells along the rows.
    pub y_size: usize,
    /// Highest elevation in the block, in metres.
    pub max_height: f64,
    /// Bits of [`face_orientation`] for the faces of a leaf that can report contacts.
    pub contact_active_faces: i32,
}

impl Default for HfNodeBase {
    fn default() -> Self {
        Self {
            first_child: 0,
            x_id: usize::MAX,
            x_size: 0,
            y_id: usize::MAX,
            y_size: 0,
            max_height: f64::MIN,
            contact_active_faces: 0,
        }
    }
}

impl HfNodeBase {
    /// Whether the node covers a single cell.
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.x_size == 1 && self.y_size == 1
    }

    /// Index of the first child.
    #[must_use]
    pub const fn left_child(&self) -> usize {
        self.first_child
    }

    /// Index of the second child.
    #[must_use]
    pub const fn right_child(&self) -> usize {
        self.first_child + 1
    }

    /// Column and row of the first cell of the first child.
    #[must_use]
    pub const fn left_child_indexes(&self) -> (usize, usize) {
        (self.x_id, self.y_id)
    }

    /// Column and row of the first cell of the second child.
    #[must_use]
    pub const fn right_child_indexes(&self) -> (usize, usize) {
        (self.x_id + self.x_size / 2, self.y_id + self.y_size / 2)
    }
}

/// Node of a height field hierarchy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HfNode<BV> {
    /// Block of cells.
    pub base: HfNodeBase,
    /// Bounding volume of the block.
    pub bv: BV,
}

/// Bounding volume types of a height field.
pub trait HeightFieldBv: OrientedBv {
    /// Node type of a height field with this volume.
    const HF_NODE_TYPE: NodeType;

    /// Volume around `aabb`.
    fn from_aabb(aabb: &Aabb) -> Self;
}

impl HeightFieldBv for Aabb {
    const HF_NODE_TYPE: NodeType = NodeType::HfAabb;

    fn from_aabb(aabb: &Aabb) -> Self {
        aabb.convert_bv_local()
    }
}

impl HeightFieldBv for Obbrss {
    const HF_NODE_TYPE: NodeType = NodeType::HfObbrss;

    fn from_aabb(aabb: &Aabb) -> Self {
        aabb.convert_bv_local()
    }
}

/// Height field: elevations over a regular grid centred at the origin, spanning
/// `[-x_dim/2, x_dim/2]` along x and `[-y_dim/2, y_dim/2]` along y.
///
/// Row `i` of the heights lies at the `i`-th entry of the y grid, which runs from `+y_dim/2`
/// down; column `j` at the `j`-th entry of the x grid, which runs from `-x_dim/2` up. Each
/// cell is a solid from `min_height` up to the elevations of its four corners.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(remote = "Self")
)]
pub struct HeightField<BV> {
    /// Local bounding box and occupancy.
    pub base: CollisionGeometry,
    x_dim: f64,
    y_dim: f64,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "heights"))]
    heights: MatrixXs,
    min_height: f64,
    max_height: f64,
    x_grid: VecXs,
    y_grid: VecXs,
    bvs: Vec<HfNode<BV>>,
    num_bvs: u32,
}

impl<BV: HeightFieldBv> Default for HeightField<BV> {
    /// Empty height field: no grid, minimal height the smallest positive normal number,
    /// maximal height `f64::MAX`.
    fn default() -> Self {
        Self {
            base: CollisionGeometry::default(),
            x_dim: 0.0,
            y_dim: 0.0,
            heights: MatrixXs::zeros(0, 0),
            min_height: f64::MIN_POSITIVE,
            max_height: f64::MAX,
            x_grid: VecXs::zeros(0),
            y_grid: VecXs::zeros(0),
            bvs: Vec::new(),
            num_bvs: 0,
        }
    }
}

#[cfg(feature = "serde")]
serde_checked!(HeightField<BV>, check);

/// Loads the heights, rejecting a size whose number of elements overflows or differs
/// from the data's, before the matrix is built.
#[cfg(feature = "serde")]
fn heights<'de, D: serde::Deserializer<'de>>(d: D) -> Result<MatrixXs, D::Error> {
    let (data, nrows, ncols): (Vec<f64>, usize, usize) = serde::Deserialize::deserialize(d)?;
    if nrows.checked_mul(ncols) != Some(data.len()) {
        return Err(serde::de::Error::custom(
            "the heights differ from their size",
        ));
    }
    Ok(MatrixXs::from_vec(nrows, ncols, data))
}

impl<BV> HeightField<BV> {
    /// Whether the grids match the heights and the nodes form a tree of blocks of cells:
    /// the node count is the number of nodes, children follow their parent, no node has
    /// two parents, and every block lies inside the grid.
    fn check(&self) -> Result<(), &'static str> {
        let (ny, nx) = self.heights.shape();
        let num_bvs = self.num_bvs as usize;
        if self.x_grid.len() != nx || self.y_grid.len() != ny || num_bvs != self.bvs.len() {
            return Err("the grids or nodes do not fit the heights");
        }
        let inside = |id: usize, size: usize, n: usize| {
            size > 0 && id.checked_add(size).is_some_and(|end| end < n)
        };
        // A node that is the child of two parents would make traversals exponential.
        let mut has_parent = vec![false; num_bvs];
        for (i, node) in self.bvs[..num_bvs].iter().enumerate() {
            let n = node.base;
            let children_fit = n.is_leaf()
                || n.left_child() > i
                    && n.left_child() < num_bvs - 1
                    && !std::mem::replace(&mut has_parent[n.left_child()], true)
                    && !std::mem::replace(&mut has_parent[n.right_child()], true);
            if !children_fit || !inside(n.x_id, n.x_size, nx) || !inside(n.y_id, n.y_size, ny) {
                return Err("a node indexes a missing node or cell");
            }
        }
        Ok(())
    }
}

/// `n >= 2` values from `low` to `high` with a constant step, each computed from the end
/// of larger magnitude, the other end exact.
fn lin_spaced(n: usize, low: f64, high: f64) -> VecXs {
    let size1 = n - 1;
    #[expect(clippy::cast_precision_loss, reason = "grid sizes are far below 2^53")]
    let step = (high - low) / size1 as f64;
    let flip = high.abs() < low.abs();
    #[expect(clippy::cast_precision_loss, reason = "grid sizes are far below 2^53")]
    VecXs::from_fn(n, |i, _| {
        if flip {
            if i == 0 {
                low
            } else {
                high - (size1 - i) as f64 * step
            }
        } else if i == size1 {
            high
        } else {
            low + i as f64 * step
        }
    })
}

/// The larger of `a` and `b`, `a` unless `a < b`.
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// Largest coefficient of `m`, scanning column by column.
fn max_coeff(m: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = m.into_iter();
    let first = it.next().unwrap_or(f64::NAN);
    it.fold(first, max)
}

/// `m` with every coefficient raised to at least `floor`.
fn cwise_max(m: &MatrixXs, floor: f64) -> MatrixXs {
    m.map(|h| max(h, floor))
}

impl<BV: HeightFieldBv> HeightField<BV> {
    /// Height field of size `x_dim` by `y_dim` over the elevations `heights` (one row per y
    /// grid value, one column per x grid value), raised to at least `min_height`.
    ///
    /// The maximal height is the largest of the given elevations, before raising.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] for fewer than two rows or columns.
    pub fn new(x_dim: f64, y_dim: f64, heights: &MatrixXs, min_height: f64) -> Result<Self, Error> {
        let (ny, nx) = heights.shape();
        if nx < 2 {
            return Err(Error::InvalidArgument(
                "The number of columns is too small.",
            ));
        }
        if ny < 2 {
            return Err(Error::InvalidArgument("The number of rows is too small."));
        }
        let mut hf = Self {
            base: CollisionGeometry::default(),
            x_dim,
            y_dim,
            heights: cwise_max(heights, min_height),
            min_height,
            max_height: max_coeff(heights.iter().copied()),
            x_grid: lin_spaced(nx, -0.5 * x_dim, 0.5 * x_dim),
            y_grid: lin_spaced(ny, 0.5 * y_dim, -0.5 * y_dim),
            bvs: vec![HfNode::default(); nx * ny - 1 + (nx - 1) * (ny - 1)],
            num_bvs: 0,
        };
        hf.build_tree();
        Ok(hf)
    }

    /// Grid along x.
    #[must_use]
    pub const fn x_grid(&self) -> &VecXs {
        &self.x_grid
    }

    /// Grid along y.
    #[must_use]
    pub const fn y_grid(&self) -> &VecXs {
        &self.y_grid
    }

    /// Elevations, raised to at least the minimal height.
    #[must_use]
    pub const fn heights(&self) -> &MatrixXs {
        &self.heights
    }

    /// Size along x in metres.
    #[must_use]
    pub const fn x_dim(&self) -> f64 {
        self.x_dim
    }

    /// Size along y in metres.
    #[must_use]
    pub const fn y_dim(&self) -> f64 {
        self.y_dim
    }

    /// Minimal height in metres: the bottom of every cell.
    #[must_use]
    pub const fn min_height(&self) -> f64 {
        self.min_height
    }

    /// Maximal height in metres.
    #[must_use]
    pub const fn max_height(&self) -> f64 {
        self.max_height
    }

    /// Nodes of the hierarchy; the root is node 0.
    #[must_use]
    pub fn nodes(&self) -> &[HfNode<BV>] {
        &self.bvs
    }

    /// Object type: height field.
    #[must_use]
    pub const fn object_type(&self) -> ObjectType {
        ObjectType::HField
    }

    /// Node type of the volume type.
    #[must_use]
    pub const fn node_type(&self) -> NodeType {
        BV::HF_NODE_TYPE
    }

    /// Centre of mass: the origin.
    #[must_use]
    pub fn compute_com(&self) -> Vec3s {
        Vec3s::zeros()
    }

    /// Volume: 0.
    #[must_use]
    pub const fn compute_volume(&self) -> f64 {
        0.0
    }

    /// Inertia: zero.
    #[must_use]
    pub fn compute_moment_of_inertia(&self) -> Matrix3s {
        Matrix3s::zeros()
    }

    /// Sets the local box from the grid corners and the height range, its centre and the
    /// radius half its diagonal. An empty height field is left unchanged.
    pub fn compute_local_aabb(&mut self) {
        let (Some(&x_last), Some(&y_last)) =
            (self.x_grid.as_slice().last(), self.y_grid.as_slice().last())
        else {
            return;
        };
        let a = Vec3s::new(self.x_grid[0], self.y_grid[0], self.min_height);
        let b = Vec3s::new(x_last, y_last, self.max_height);
        let aabb = Aabb::from_points(&a, &b);
        self.base.aabb_radius = (a - b).norm() / 2.0;
        self.base.aabb_local = aabb;
        self.base.aabb_center = aabb.center();
    }

    /// Replaces the elevations with `new_heights` raised to at least the minimal height,
    /// and updates the maximal height and the volumes.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `new_heights` is not of the size of the elevations.
    pub fn update_heights(&mut self, new_heights: &MatrixXs) -> Result<(), Error> {
        if new_heights.shape() != self.heights.shape() {
            return Err(Error::InvalidArgument(
                "The matrix containing the new heights values does not have the same matrix \
                 size as the original one.",
            ));
        }
        self.heights = cwise_max(new_heights, self.min_height);
        // A default height field has no cells, so no hierarchy to update.
        if !self.bvs.is_empty() {
            self.max_height = self.recursive_update_height(0);
        }
        Ok(())
    }

    /// Node `i`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `i` is not a node.
    pub fn get_bv(&self, i: usize) -> Result<&HfNode<BV>, Error> {
        if i >= self.num_bvs as usize {
            return Err(Error::InvalidArgument("Index out of bounds"));
        }
        Ok(&self.bvs[i])
    }

    /// Node `i` of a hierarchy the traversal walks; `i` comes from the hierarchy.
    pub(crate) fn node(&self, i: usize) -> &HfNode<BV> {
        &self.bvs[i]
    }

    /// Highest elevation of the cell at column `x_id`, row `y_id`.
    fn cell_max(&self, x_id: usize, y_id: usize) -> f64 {
        let h = &self.heights;
        max_coeff([
            h[(y_id, x_id)],
            h[(y_id + 1, x_id)],
            h[(y_id, x_id + 1)],
            h[(y_id + 1, x_id + 1)],
        ])
    }

    /// Volume of the block from column `x_id` and row `y_id` over `x_size` by `y_size`
    /// cells, from the minimal height up to `max_height`.
    fn block_bv(
        &self,
        x_id: usize,
        x_size: usize,
        y_id: usize,
        y_size: usize,
        max_height: f64,
    ) -> BV {
        let a = Vec3s::new(self.x_grid[x_id], self.y_grid[y_id], self.min_height);
        let b = Vec3s::new(
            self.x_grid[x_id + x_size],
            self.y_grid[y_id + y_size],
            max_height,
        );
        BV::from_aabb(&Aabb::from_points(&a, &b))
    }

    fn build_tree(&mut self) {
        self.num_bvs = 1;
        let (ny, nx) = self.heights.shape();
        self.recursive_build_tree(0, 0, nx - 1, 0, ny - 1);
        self.bvs.truncate(self.num_bvs as usize);
    }

    fn recursive_update_height(&mut self, bv_id: usize) -> f64 {
        let node = self.bvs[bv_id].base;
        let max_height = if node.is_leaf() {
            self.cell_max(node.x_id, node.y_id)
        } else {
            let left = self.recursive_update_height(node.left_child());
            let right = self.recursive_update_height(node.right_child());
            max(left, right)
        };
        let bv = self.block_bv(node.x_id, node.x_size, node.y_id, node.y_size, max_height);
        let n = &mut self.bvs[bv_id];
        n.base.max_height = max_height;
        n.bv = bv;
        max_height
    }

    fn recursive_build_tree(
        &mut self,
        bv_id: usize,
        x_id: usize,
        x_size: usize,
        y_id: usize,
        y_size: usize,
    ) -> f64 {
        let max_height = if x_size == 1 && y_size == 1 {
            self.cell_max(x_id, y_id)
        } else {
            let first_child = self.num_bvs as usize;
            self.bvs[bv_id].base.first_child = first_child;
            self.num_bvs += 2;
            let (left, right) = if x_size >= y_size {
                let half = if x_size == 1 { 1 } else { x_size / 2 };
                (
                    self.recursive_build_tree(first_child, x_id, half, y_id, y_size),
                    self.recursive_build_tree(
                        first_child + 1,
                        x_id + half,
                        x_size - half,
                        y_id,
                        y_size,
                    ),
                )
            } else {
                let half = if y_size == 1 { 1 } else { y_size / 2 };
                (
                    self.recursive_build_tree(first_child, x_id, x_size, y_id, half),
                    self.recursive_build_tree(
                        first_child + 1,
                        x_id,
                        x_size,
                        y_id + half,
                        y_size - half,
                    ),
                )
            };
            max(left, right)
        };
        let bv = self.block_bv(x_id, x_size, y_id, y_size, max_height);
        let (ny, nx) = self.heights.shape();
        let node = &mut self.bvs[bv_id];
        node.base.max_height = max_height;
        node.bv = bv;
        node.base.x_id = x_id;
        node.base.y_id = y_id;
        node.base.x_size = x_size;
        node.base.y_size = y_size;
        if node.base.is_leaf() {
            use face_orientation::{BOTTOM, EAST, NORTH, SOUTH, TOP, WEST};
            let faces = &mut node.base.contact_active_faces;
            *faces |= TOP | BOTTOM;
            if x_id == 0 {
                *faces |= WEST;
            }
            if y_id == 0 {
                *faces |= NORTH;
            }
            if x_id + 1 == nx - 1 {
                *faces |= EAST;
            }
            if y_id + 1 == ny - 1 {
                *faces |= SOUTH;
            }
        }
        max_height
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> MatrixXs {
        MatrixXs::from_row_slice(
            3,
            4,
            &[
                0.1, 0.2, 0.3, 0.0, //
                0.5, -0.4, 0.2, 0.1, //
                0.0, 0.3, 0.9, 0.2,
            ],
        )
    }

    #[test]
    fn default_updates_its_empty_heights() {
        let mut hf = HeightField::<Obbrss>::default();
        let max_height = hf.max_height();
        assert_eq!(hf.update_heights(&MatrixXs::zeros(0, 0)), Ok(()));
        assert_eq!(hf.max_height(), max_height);
    }

    #[test]
    fn grids_heights_and_bounds() {
        let hf = HeightField::<Aabb>::new(3.0, 1.0, &grid(), -0.1).unwrap();
        assert_eq!(hf.x_grid().as_slice(), &[-1.5, -0.5, 0.5, 1.5]);
        assert_eq!(hf.y_grid().as_slice(), &[0.5, 0.0, -0.5]);
        assert_eq!(hf.heights()[(1, 1)], -0.1);
        assert_eq!(hf.max_height(), 0.9);
        assert_eq!(hf.node_type(), NodeType::HfAabb);
        assert_eq!(hf.object_type(), ObjectType::HField);
        let mut hf = hf;
        hf.compute_local_aabb();
        assert_eq!(hf.base.aabb_local.min, Vec3s::new(-1.5, -0.5, -0.1));
        assert_eq!(hf.base.aabb_local.max, Vec3s::new(1.5, 0.5, 0.9));
    }

    #[test]
    fn hierarchy_covers_every_cell_once() {
        let hf = HeightField::<Obbrss>::new(2.0, 1.0, &grid(), -0.1).unwrap();
        // 3 x 2 cells: 6 leaves and 5 inner nodes.
        assert_eq!(hf.nodes().len(), 11);
        let leaves: Vec<_> = hf.nodes().iter().filter(|n| n.base.is_leaf()).collect();
        assert_eq!(leaves.len(), 6);
        let mut cells: Vec<_> = leaves.iter().map(|n| (n.base.y_id, n.base.x_id)).collect();
        cells.sort_unstable();
        assert_eq!(cells, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
        let root = hf.get_bv(0).unwrap();
        assert_eq!(root.base.max_height, 0.9);
        assert!(hf.get_bv(11).is_err());
        let corner = leaves
            .iter()
            .find(|n| (n.base.x_id, n.base.y_id) == (0, 0))
            .unwrap();
        assert_eq!(
            corner.base.contact_active_faces,
            face_orientation::TOP | face_orientation::NORTH | face_orientation::WEST
        );
    }

    #[test]
    fn update_heights_refits() {
        let mut hf = HeightField::<Aabb>::new(2.0, 1.0, &grid(), -0.1).unwrap();
        let fresh = hf.clone();
        let mut lower = grid();
        lower[(2, 2)] = 0.4;
        hf.update_heights(&lower).unwrap();
        assert_eq!(hf.max_height(), 0.5);
        assert_eq!(hf.get_bv(0).unwrap().bv.max.z, 0.5);
        hf.update_heights(&grid()).unwrap();
        assert_eq!(hf, fresh);
        assert!(hf.update_heights(&MatrixXs::zeros(2, 2)).is_err());
    }

    #[test]
    fn rejects_degenerate_grids() {
        assert!(HeightField::<Aabb>::new(1.0, 1.0, &MatrixXs::zeros(1, 3), 0.0).is_err());
        assert!(HeightField::<Aabb>::new(1.0, 1.0, &MatrixXs::zeros(3, 1), 0.0).is_err());
    }

    #[test]
    fn lin_spaced_matches_end_points() {
        assert_eq!(lin_spaced(3, 1.0, -0.5).as_slice(), &[1.0, 0.25, -0.5]);
        assert_eq!(lin_spaced(3, -0.5, 1.0).as_slice(), &[-0.5, 0.25, 1.0]);
    }

    /// Whether a height field with `corrupt` applied fails to deserialize.
    #[cfg(feature = "serde")]
    fn rejected(corrupt: impl FnOnce(&mut HeightField<Aabb>)) -> bool {
        let mut hf = HeightField::<Aabb>::new(2.0, 1.0, &grid(), -0.1).unwrap();
        corrupt(&mut hf);
        let state = rmp_serde::to_vec(&hf).unwrap();
        rmp_serde::from_slice::<HeightField<Aabb>>(&state).is_err()
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserialize_rejects_bad_indices() {
        assert!(!rejected(|_| {}));
        assert!(rejected(|hf| hf.bvs[0].base.first_child = 0));
        assert!(rejected(
            |hf| hf.bvs[0].base.first_child = hf.num_bvs as usize - 1
        ));
        assert!(rejected(|hf| hf.bvs[0].base.x_size = 4));
        assert!(rejected(|hf| hf.bvs[0].base.y_id = usize::MAX));
        assert!(rejected(|hf| hf.num_bvs += 1));
        // Every stored node is walked, so a count below the nodes leaves some unchecked.
        assert!(rejected(|hf| hf.num_bvs = 0));
        assert!(rejected(|hf| hf.x_grid = VecXs::zeros(3)));
        // The root's right child takes its left child's children too.
        assert!(rejected(|hf| {
            let (a, b) = (hf.bvs[0].base.left_child(), hf.bvs[0].base.right_child());
            assert!(!hf.bvs[a].base.is_leaf() && !hf.bvs[b].base.is_leaf());
            hf.bvs[b].base.first_child = hf.bvs[a].base.first_child;
        }));
        // Rows and columns whose product overflows to the number of heights.
        let state = rmp_serde::to_vec(&(Vec::<f64>::new(), 1_usize << 32, 1_usize << 32)).unwrap();
        let mut d = rmp_serde::Deserializer::from_read_ref(&state);
        assert!(heights(&mut d).is_err());
    }
}
