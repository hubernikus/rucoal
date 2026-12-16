//! Nodes of a bounding volume hierarchy and the bounding volume types it can use.

use std::fmt::Debug;
use std::ops::Add;

use super::bv_fitter::Fit;
use crate::bv::aabb::{self, Aabb};
use crate::bv::kdop::{self, Kdop};
use crate::bv::kios::{self, Kios};
use crate::bv::obb::{self, Obb};
use crate::bv::obbrss::{self, Obbrss};
use crate::bv::rss::{self, Rss};
use crate::collision::NodeType;
use crate::math::{Matrix3s, Vec3s};

/// Bounding volume type of a BVH model.
pub trait Bv: Copy + Debug + Default + PartialEq + Add<Output = Self> + Fit {
    /// Node type of a model with this volume.
    const NODE_TYPE: NodeType;

    /// Centre.
    fn center(&self) -> Vec3s;

    /// Extent along the first axis.
    fn width(&self) -> f64;

    /// Extent along the second axis.
    fn height(&self) -> f64;

    /// Extent along the third axis.
    fn depth(&self) -> f64;

    /// Normal of the plane splitting a node, for oriented volumes: their first axis.
    /// `None` splits across the world axis along which the volume is widest.
    fn split_vector(&self) -> Option<Vec3s> {
        None
    }

    /// Orientation; the identity for axis-aligned volumes.
    fn orientation(&self) -> Matrix3s {
        Matrix3s::identity()
    }

    /// The volume moved by `t`.
    #[must_use]
    fn translated(&self, t: &Vec3s) -> Self;

    /// Frame the children of a node with this volume are made relative to, given the frame
    /// axes of its own parent.
    fn child_frame(&self, parent_axes: &Matrix3s) -> (Matrix3s, Vec3s) {
        (*parent_axes, self.center())
    }

    /// Expresses the volume in the frame `(parent_axes, parent_c)`; axis-aligned volumes
    /// only move by `-parent_c`.
    fn make_parent_relative(&mut self, parent_axes: &Matrix3s, parent_c: &Vec3s) {
        let _ = parent_axes;
        *self = self.translated(&-parent_c);
    }
}

impl Bv for Aabb {
    const NODE_TYPE: NodeType = NodeType::BvAabb;

    fn center(&self) -> Vec3s {
        Self::center(self)
    }

    fn width(&self) -> f64 {
        Self::width(self)
    }

    fn height(&self) -> f64 {
        Self::height(self)
    }

    fn depth(&self) -> f64 {
        Self::depth(self)
    }

    fn translated(&self, t: &Vec3s) -> Self {
        aabb::translate(self, t)
    }
}

impl<const N: usize> Bv for Kdop<N> {
    const NODE_TYPE: NodeType = match N {
        16 => NodeType::BvKdop16,
        18 => NodeType::BvKdop18,
        _ => NodeType::BvKdop24,
    };

    fn center(&self) -> Vec3s {
        Self::center(self)
    }

    fn width(&self) -> f64 {
        Self::width(self)
    }

    fn height(&self) -> f64 {
        Self::height(self)
    }

    fn depth(&self) -> f64 {
        Self::depth(self)
    }

    fn translated(&self, t: &Vec3s) -> Self {
        kdop::translate(self, t)
    }
}

impl Bv for Kios {
    const NODE_TYPE: NodeType = NodeType::BvKios;

    fn center(&self) -> Vec3s {
        *Self::center(self)
    }

    fn width(&self) -> f64 {
        Self::width(self)
    }

    fn height(&self) -> f64 {
        Self::height(self)
    }

    fn depth(&self) -> f64 {
        Self::depth(self)
    }

    fn split_vector(&self) -> Option<Vec3s> {
        Some(self.obb.axes.column(0).into_owned())
    }

    fn translated(&self, t: &Vec3s) -> Self {
        kios::translate(self, t)
    }
}

/// `parent_axes^T * axes` and `parent_axes^T * (center - parent_c)`.
fn relative_frame(
    axes: &Matrix3s,
    center: &Vec3s,
    parent_axes: &Matrix3s,
    parent_c: &Vec3s,
) -> (Matrix3s, Vec3s) {
    (
        parent_axes.transpose() * axes,
        parent_axes.transpose() * (center - parent_c),
    )
}

impl Bv for Obb {
    const NODE_TYPE: NodeType = NodeType::BvObb;

    fn center(&self) -> Vec3s {
        self.to
    }

    fn width(&self) -> f64 {
        Self::width(self)
    }

    fn height(&self) -> f64 {
        Self::height(self)
    }

    fn depth(&self) -> f64 {
        Self::depth(self)
    }

    fn split_vector(&self) -> Option<Vec3s> {
        Some(self.axes.column(0).into_owned())
    }

    fn orientation(&self) -> Matrix3s {
        self.axes
    }

    fn translated(&self, t: &Vec3s) -> Self {
        obb::translate(self, t)
    }

    fn child_frame(&self, _parent_axes: &Matrix3s) -> (Matrix3s, Vec3s) {
        (self.axes, self.to)
    }

    fn make_parent_relative(&mut self, parent_axes: &Matrix3s, parent_c: &Vec3s) {
        (self.axes, self.to) = relative_frame(&self.axes, &self.to, parent_axes, parent_c);
    }
}

impl Bv for Rss {
    const NODE_TYPE: NodeType = NodeType::BvRss;

    fn center(&self) -> Vec3s {
        *Self::center(self)
    }

    fn width(&self) -> f64 {
        Self::width(self)
    }

    fn height(&self) -> f64 {
        Self::height(self)
    }

    fn depth(&self) -> f64 {
        Self::depth(self)
    }

    fn split_vector(&self) -> Option<Vec3s> {
        Some(self.axes.column(0).into_owned())
    }

    fn orientation(&self) -> Matrix3s {
        self.axes
    }

    fn translated(&self, t: &Vec3s) -> Self {
        rss::translate(self, t)
    }

    fn child_frame(&self, _parent_axes: &Matrix3s) -> (Matrix3s, Vec3s) {
        (self.axes, self.tr)
    }

    fn make_parent_relative(&mut self, parent_axes: &Matrix3s, parent_c: &Vec3s) {
        (self.axes, self.tr) = relative_frame(&self.axes, &self.tr, parent_axes, parent_c);
    }
}

impl Bv for Obbrss {
    const NODE_TYPE: NodeType = NodeType::BvObbrss;

    fn center(&self) -> Vec3s {
        *Self::center(self)
    }

    fn width(&self) -> f64 {
        Self::width(self)
    }

    fn height(&self) -> f64 {
        Self::height(self)
    }

    fn depth(&self) -> f64 {
        Self::depth(self)
    }

    fn split_vector(&self) -> Option<Vec3s> {
        Some(self.obb.axes.column(0).into_owned())
    }

    fn orientation(&self) -> Matrix3s {
        self.obb.axes
    }

    fn translated(&self, t: &Vec3s) -> Self {
        obbrss::translate(self, t)
    }

    fn child_frame(&self, _parent_axes: &Matrix3s) -> (Matrix3s, Vec3s) {
        (self.obb.axes, self.obb.to)
    }

    /// Both parts take the box's relative frame; the rectangle origin becomes the box
    /// centre, as in the reference.
    fn make_parent_relative(&mut self, parent_axes: &Matrix3s, parent_c: &Vec3s) {
        let (axes, to) = relative_frame(&self.obb.axes, &self.obb.to, parent_axes, parent_c);
        self.rss.axes = axes;
        self.obb.axes = axes;
        self.obb.to = to;
        self.rss.tr = to;
    }
}

/// Tree links of a BVH node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvNodeBase {
    /// Index of the first child (the second follows it), or `-(primitive + 1)` for a leaf.
    pub first_child: isize,
    /// Index of the node's first primitive in the model's primitive index list.
    pub first_primitive: usize,
    /// Number of primitives below the node.
    pub num_primitives: usize,
}

impl Default for BvNodeBase {
    /// No children, no primitives, and an invalid first primitive.
    fn default() -> Self {
        Self {
            first_child: 0,
            first_primitive: usize::MAX,
            num_primitives: 0,
        }
    }
}

impl BvNodeBase {
    /// True if the node holds one primitive and no children.
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.first_child < 0
    }

    /// The primitive of a leaf.
    #[must_use]
    pub const fn primitive_id(&self) -> usize {
        (-(self.first_child + 1)).cast_unsigned()
    }

    /// Index of the first child of an inner node.
    #[must_use]
    pub const fn left_child(&self) -> usize {
        self.first_child.cast_unsigned()
    }

    /// Index of the second child of an inner node.
    #[must_use]
    pub const fn right_child(&self) -> usize {
        self.first_child.cast_unsigned() + 1
    }
}

/// Node of a bounding volume hierarchy: tree links and the volume.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvNode<BV> {
    /// Tree links.
    pub base: BvNodeBase,
    /// Volume around the node's primitives.
    pub bv: BV,
}

impl<BV: Bv> BvNode<BV> {
    /// Centre of the volume.
    #[must_use]
    pub fn get_center(&self) -> Vec3s {
        self.bv.center()
    }

    /// Orientation of the volume.
    #[must_use]
    pub fn get_orientation(&self) -> Matrix3s {
        self.bv.orientation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links() {
        let leaf = BvNodeBase {
            first_child: -4,
            ..BvNodeBase::default()
        };
        assert!(leaf.is_leaf());
        assert_eq!(leaf.primitive_id(), 3);
        let inner = BvNodeBase {
            first_child: 5,
            ..BvNodeBase::default()
        };
        assert!(!inner.is_leaf());
        assert_eq!((inner.left_child(), inner.right_child()), (5, 6));
        assert_eq!(BvNodeBase::default().first_primitive, usize::MAX);
    }

    #[test]
    fn node_types_and_orientation() {
        assert_eq!(<Kdop<16>>::NODE_TYPE, NodeType::BvKdop16);
        assert_eq!(<Kdop<18>>::NODE_TYPE, NodeType::BvKdop18);
        assert_eq!(<Kdop<24>>::NODE_TYPE, NodeType::BvKdop24);
        assert_eq!(Obbrss::NODE_TYPE, NodeType::BvObbrss);
        let node = BvNode::<Obb> {
            bv: Obb {
                axes: Matrix3s::identity() * 2.0,
                to: Vec3s::new(1.0, 2.0, 3.0),
                extent: Vec3s::zeros(),
            },
            ..BvNode::default()
        };
        assert_eq!(node.get_orientation(), Matrix3s::identity() * 2.0);
        assert_eq!(node.get_center(), Vec3s::new(1.0, 2.0, 3.0));
        assert_eq!(
            BvNode::<Aabb>::default().get_orientation(),
            Matrix3s::identity()
        );
    }
}
