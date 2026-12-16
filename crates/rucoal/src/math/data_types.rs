//! Scalar, vector and matrix types, GJK options and mesh index types.

use std::ops::{Index, IndexMut};

use nalgebra::{DMatrix, DVector, Dyn, Matrix3, OMatrix, U2, U3, Vector2, Vector3, Vector6};

/// 3D vector.
pub type Vec3s = Vector3<f64>;
/// 2D vector.
pub type Vec2s = Vector2<f64>;
/// 6D vector.
pub type Vec6s = Vector6<f64>;
/// Dynamic-size vector.
pub type VecXs = DVector<f64>;
/// 3x3 matrix.
pub type Matrix3s = Matrix3<f64>;
/// N x 3 matrix.
pub type MatrixX3s = OMatrix<f64, Dyn, U3>;
/// N x 2 matrix.
pub type MatrixX2s = OMatrix<f64, Dyn, U2>;
/// Dynamic-size matrix.
pub type MatrixXs = DMatrix<f64>;
/// N x 3 index matrix.
pub type Matrixx3i = OMatrix<isize, Dyn, U3>;
/// Support function warm-start indices of both shapes.
pub type SupportFuncGuess = Vector2<i32>;

/// Eigen's `NumTraits<double>::dummy_precision()`, the default fuzzy tolerance.
pub const DUMMY_PRECISION: f64 = 1e-12;

/// `m * v` rounded as the reference's fixed-size product: rows 0 and 1 add their terms
/// in order, row 2 adds its last two terms first.
///
/// This holds for a stored `m`. A transposed factor, as in `m.transpose() * v`, adds every
/// row in order, as plain `*` does, so it must not go through this function.
#[must_use]
pub fn mat3_mul_vec(m: &Matrix3s, v: &Vec3s) -> Vec3s {
    let term = |i: usize, k: usize| m[(i, k)] * v[k];
    Vec3s::new(
        term(0, 0) + term(0, 1) + term(0, 2),
        term(1, 0) + term(1, 1) + term(1, 2),
        term(2, 0) + (term(2, 1) + term(2, 2)),
    )
}

/// `a * b` rounded as [`mat3_mul_vec`], column by column.
#[must_use]
pub fn mat3_mul(a: &Matrix3s, b: &Matrix3s) -> Matrix3s {
    let mut out = Matrix3s::zeros();
    for j in 0..3 {
        out.set_column(j, &mat3_mul_vec(a, &b.column(j).into_owned()));
    }
    out
}

/// Initial guess of GJK.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GjkInitialGuess {
    /// Start from the difference of the shape centres.
    #[default]
    DefaultGuess,
    /// Start from the guess cached in the request.
    CachedGuess,
    /// Start from the bounding volumes.
    BoundingVolumeGuess,
}

/// GJK variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GjkVariant {
    /// Plain GJK.
    #[default]
    DefaultGJK,
    /// Polyak acceleration.
    PolyakAcceleration,
    /// Nesterov acceleration.
    NesterovAcceleration,
}

/// GJK convergence criterion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GjkConvergenceCriterion {
    /// Van den Bergen's criterion.
    #[default]
    Default,
    /// Duality gap.
    DualityGap,
    /// Hybrid of both.
    Hybrid,
}

/// Whether the GJK convergence criterion is relative or absolute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GjkConvergenceCriterionType {
    /// Relative to the current distance.
    #[default]
    Relative,
    /// Absolute.
    Absolute,
}

/// Vertex indices of a mesh triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Triangle {
    vids: [usize; 3],
}

impl Default for Triangle {
    /// All indices invalid (`usize::MAX`).
    fn default() -> Self {
        Self {
            vids: [usize::MAX; 3],
        }
    }
}

impl Triangle {
    /// Triangle with vertex indices `p1`, `p2`, `p3`.
    #[must_use]
    pub const fn new(p1: usize, p2: usize, p3: usize) -> Self {
        Self { vids: [p1, p2, p3] }
    }

    /// Sets the vertex indices.
    pub const fn set(&mut self, p1: usize, p2: usize, p3: usize) {
        self.vids = [p1, p2, p3];
    }

    /// Number of vertices.
    #[must_use]
    pub const fn size() -> usize {
        3
    }

    /// True if no index is `usize::MAX`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.vids.iter().all(|&v| v != usize::MAX)
    }
}

impl Index<usize> for Triangle {
    type Output = usize;
    fn index(&self, i: usize) -> &usize {
        &self.vids[i]
    }
}

impl IndexMut<usize> for Triangle {
    fn index_mut(&mut self, i: usize) -> &mut usize {
        &mut self.vids[i]
    }
}

/// Vertex indices of a quadrilateral.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quadrilateral {
    vids: [usize; 4],
}

impl Quadrilateral {
    /// Quadrilateral with vertex indices `p0` to `p3`.
    #[must_use]
    pub const fn new(p0: usize, p1: usize, p2: usize, p3: usize) -> Self {
        Self {
            vids: [p0, p1, p2, p3],
        }
    }

    /// Sets the vertex indices.
    pub const fn set(&mut self, p0: usize, p1: usize, p2: usize, p3: usize) {
        self.vids = [p0, p1, p2, p3];
    }

    /// Number of vertices.
    #[must_use]
    pub const fn size() -> usize {
        4
    }
}

impl Index<usize> for Quadrilateral {
    type Output = usize;
    fn index(&self, i: usize) -> &usize {
        &self.vids[i]
    }
}

impl IndexMut<usize> for Quadrilateral {
    fn index_mut(&mut self, i: usize) -> &mut usize {
        &mut self.vids[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_two_adds_its_last_terms_first() {
        // (1 + 1e16) - 1e16 rounds to 0; 1 + (1e16 - 1e16) is 1.
        let m = Matrix3s::repeat(1.0);
        let v = Vec3s::new(1.0, 1e16, -1e16);
        assert_eq!(mat3_mul_vec(&m, &v), Vec3s::new(0.0, 0.0, 1.0));
        let b = Matrix3s::from_columns(&[v, v, v]);
        let want = Matrix3s::from_fn(|i, _| if i == 2 { 1.0 } else { 0.0 });
        assert_eq!(mat3_mul(&m, &b), want);
    }

    #[test]
    fn default_triangle_is_invalid() {
        let mut t = Triangle::default();
        assert!(!t.is_valid());
        t.set(0, 1, 2);
        assert!(t.is_valid());
        assert_eq!(t, Triangle::new(0, 1, 2));
        t[2] = 5;
        assert_eq!((t[0], t[1], t[2], Triangle::size()), (0, 1, 5, 3));
    }

    #[test]
    fn quadrilateral_indices() {
        let mut q = Quadrilateral::new(0, 1, 2, 3);
        q[3] = 7;
        assert_eq!((q[0], q[3], Quadrilateral::size()), (0, 7, 4));
        q.set(4, 5, 6, 7);
        assert_eq!(q, Quadrilateral::new(4, 5, 6, 7));
    }

    #[test]
    fn gjk_enum_defaults_match_coal() {
        assert_eq!(GjkInitialGuess::default(), GjkInitialGuess::DefaultGuess);
        assert_eq!(GjkVariant::default(), GjkVariant::DefaultGJK);
        assert_eq!(
            GjkConvergenceCriterion::default(),
            GjkConvergenceCriterion::Default
        );
        assert_eq!(
            GjkConvergenceCriterionType::default(),
            GjkConvergenceCriterionType::Relative
        );
    }
}
