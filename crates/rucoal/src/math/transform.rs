//! Rigid transform stored as rotation matrix plus translation.
//!
//! Port of coal `include/coal/math/transform.h` and `src/math/transform.cpp`.

use std::ops::{Mul, MulAssign};

use nalgebra::{Rotation3, UnitQuaternion};

use super::{DUMMY_PRECISION, Matrix3s, Vec3s};

/// Rigid transform `x -> R x + T` (coal `Transform3s`).
///
/// The rotation is kept as a matrix, like coal, so products round the same way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform3s {
    r: Matrix3s,
    t: Vec3s,
}

impl Default for Transform3s {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform3s {
    /// Identity transform.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            r: Matrix3s::identity(),
            t: Vec3s::zeros(),
        }
    }

    /// Transform from rotation matrix `r` and translation `t`.
    #[must_use]
    pub const fn new(r: Matrix3s, t: Vec3s) -> Self {
        Self { r, t }
    }

    /// Pure rotation.
    #[must_use]
    pub fn from_rotation(r: Matrix3s) -> Self {
        Self::new(r, Vec3s::zeros())
    }

    /// Pure translation.
    #[must_use]
    pub fn from_translation(t: Vec3s) -> Self {
        Self::new(Matrix3s::identity(), t)
    }

    /// Transform from unit quaternion `q` and translation `t`.
    #[must_use]
    pub fn from_quat(q: &UnitQuaternion<f64>, t: Vec3s) -> Self {
        Self::new(q.to_rotation_matrix().into_inner(), t)
    }

    /// Translation part.
    #[must_use]
    pub const fn translation(&self) -> &Vec3s {
        &self.t
    }

    /// Mutable translation part.
    pub const fn translation_mut(&mut self) -> &mut Vec3s {
        &mut self.t
    }

    /// Rotation part.
    #[must_use]
    pub const fn rotation(&self) -> &Matrix3s {
        &self.r
    }

    /// Mutable rotation part.
    pub const fn rotation_mut(&mut self) -> &mut Matrix3s {
        &mut self.r
    }

    /// Rotation as unit quaternion (coal `getQuatRotation`).
    #[must_use]
    pub fn quat_rotation(&self) -> UnitQuaternion<f64> {
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(self.r))
    }

    /// Sets rotation and translation.
    pub const fn set_transform(&mut self, r: Matrix3s, t: Vec3s) {
        self.r = r;
        self.t = t;
    }

    /// Sets rotation from a unit quaternion and the translation.
    pub fn set_quat_transform(&mut self, q: &UnitQuaternion<f64>, t: Vec3s) {
        *self = Self::from_quat(q, t);
    }

    /// Sets the rotation.
    pub const fn set_rotation(&mut self, r: Matrix3s) {
        self.r = r;
    }

    /// Sets the translation.
    pub const fn set_translation(&mut self, t: Vec3s) {
        self.t = t;
    }

    /// Sets the rotation from a unit quaternion.
    pub fn set_quat_rotation(&mut self, q: &UnitQuaternion<f64>) {
        self.r = q.to_rotation_matrix().into_inner();
    }

    /// Applies the transform to point `v`.
    #[must_use]
    pub fn transform(&self, v: &Vec3s) -> Vec3s {
        self.r * v + self.t
    }

    /// Applies the inverse transform to point `v`.
    #[must_use]
    pub fn inverse_transform(&self, v: &Vec3s) -> Vec3s {
        self.r.transpose() * (v - self.t)
    }

    /// Inverts in place.
    pub fn inverse_in_place(&mut self) -> &mut Self {
        self.r.transpose_mut();
        self.t = -(self.r * self.t);
        self
    }

    /// Inverse transform.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let rt = self.r.transpose();
        Self::new(rt, -(rt * self.t))
    }

    /// `self.inverse() * other`, without forming the inverse.
    #[must_use]
    pub fn inverse_times(&self, other: &Self) -> Self {
        let rt = self.r.transpose();
        Self::new(rt * other.r, rt * (other.t - self.t))
    }

    /// True if within `prec` of the identity, with Eigen's fuzzy comparisons
    /// (coal `isIdentity`; pass [`DUMMY_PRECISION`] for coal's default).
    #[must_use]
    pub fn is_identity(&self, prec: f64) -> bool {
        let rotation_is_identity = (0..3).all(|j| {
            (0..3).all(|i| {
                let x = self.r[(i, j)];
                if i == j {
                    (x - 1.0).abs() <= x.abs().min(1.0) * prec
                } else {
                    x.abs() <= prec
                }
            })
        });
        rotation_is_identity && self.t.iter().all(|x| x.abs() <= prec)
    }

    /// Resets to the identity.
    pub fn set_identity(&mut self) {
        *self = Self::identity();
    }
}

impl Mul for Transform3s {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::new(self.r * other.r, self.r * other.t + self.t)
    }
}

impl MulAssign for Transform3s {
    fn mul_assign(&mut self, other: Self) {
        self.t += self.r * other.t;
        self.r *= other.r;
    }
}

/// Relative transform `tf1^-1 * tf2` (coal `relativeTransform`, `src/math/transform.cpp`).
#[must_use]
pub fn relative_transform(tf1: &Transform3s, tf2: &Transform3s) -> Transform3s {
    tf1.inverse_times(tf2)
}

/// Transform `tf` with `tf * tf1 = tf2` (coal `relativeTransform2`, `src/math/transform.cpp`).
#[must_use]
pub fn relative_transform2(tf1: &Transform3s, tf2: &Transform3s) -> Transform3s {
    let r = tf2.r * tf1.r.transpose();
    Transform3s::new(r, tf2.t - r * tf1.t)
}

/// Orthonormal basis whose third column is `vec` normalised
/// (coal `constructOrthonormalBasisFromVector`).
#[must_use]
pub fn construct_orthonormal_basis_from_vector(vec: &Vec3s) -> Matrix3s {
    let mut basis = Matrix3s::zeros();
    basis.set_column(2, &(vec / vec.norm()));
    let col1 = -unit_orthogonal(vec);
    basis.set_column(1, &col1);
    basis.set_column(0, &col1.cross(vec));
    basis
}

/// Port of Eigen's `unitOrthogonal` for 3D vectors, which coal relies on.
fn unit_orthogonal(src: &Vec3s) -> Vec3s {
    let much_smaller = |x: f64| x.abs() <= src.z.abs() * DUMMY_PRECISION;
    if !much_smaller(src.x) || !much_smaller(src.y) {
        let invnm = 1.0 / (src.x * src.x + src.y * src.y).sqrt();
        Vec3s::new(-src.y * invnm, src.x * invnm, 0.0)
    } else {
        let invnm = 1.0 / (src.y * src.y + src.z * src.z).sqrt();
        Vec3s::new(0.0, -src.z * invnm, src.y * invnm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-12;

    fn sample() -> Transform3s {
        let q = UnitQuaternion::from_euler_angles(0.3, -1.1, 2.0);
        Transform3s::from_quat(&q, Vec3s::new(1.0, -2.0, 0.5))
    }

    #[test]
    fn default_is_identity() {
        let tf = Transform3s::default();
        assert!(tf.is_identity(DUMMY_PRECISION));
        assert_eq!(tf, Transform3s::identity());
        assert!(!sample().is_identity(DUMMY_PRECISION));
    }

    #[test]
    fn inverse_undoes_transform() {
        let tf = sample();
        let p = Vec3s::new(0.2, 0.4, -0.7);
        assert!((tf.inverse_transform(&tf.transform(&p)) - p).norm() < TOL);
        assert!((tf * tf.inverse()).is_identity(TOL));
        let mut inv = tf;
        inv.inverse_in_place();
        assert_eq!(inv, tf.inverse());
    }

    #[test]
    fn inverse_times_matches_product() {
        let a = sample();
        let b = Transform3s::new(*a.rotation() * *a.rotation(), Vec3s::new(0.1, 0.2, 0.3));
        let expected = a.inverse() * b;
        let actual = a.inverse_times(&b);
        assert!((actual.rotation() - expected.rotation()).norm() < TOL);
        assert!((actual.translation() - expected.translation()).norm() < TOL);
        assert_eq!(relative_transform(&a, &b), actual);
        let tf = relative_transform2(&a, &b);
        assert!(((tf * a).translation() - b.translation()).norm() < TOL);
    }

    #[test]
    fn mul_assign_matches_mul() {
        let a = sample();
        let mut b = a;
        b *= a;
        assert_eq!(b, a * a);
    }

    #[test]
    fn setters_and_quaternion_round_trip() {
        let q = UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3);
        let mut tf = Transform3s::identity();
        tf.set_quat_rotation(&q);
        assert!(tf.quat_rotation().angle_to(&q) < TOL);
        tf.set_translation(Vec3s::x());
        *tf.translation_mut() *= 2.0;
        assert_eq!(*tf.translation(), Vec3s::new(2.0, 0.0, 0.0));
        tf.set_identity();
        tf.set_quat_transform(&q, Vec3s::y());
        assert_eq!(tf, Transform3s::from_quat(&q, Vec3s::y()));
        tf.set_transform(Matrix3s::identity(), Vec3s::zeros());
        tf.set_rotation(*sample().rotation());
        *tf.rotation_mut() = Matrix3s::identity();
        assert_eq!(tf, Transform3s::from_rotation(Matrix3s::identity()));
        assert_eq!(
            Transform3s::from_translation(Vec3s::z()).translation(),
            &Vec3s::z()
        );
    }

    #[test]
    fn orthonormal_basis_from_vector() {
        for v in [Vec3s::new(0.3, -2.0, 1.0), Vec3s::new(0.0, 0.0, -3.0)] {
            let b = construct_orthonormal_basis_from_vector(&v);
            assert!((b.column(2) - v.normalize()).norm() < TOL);
            assert!((b.column(1).norm() - 1.0).abs() < TOL);
            assert!(b.column(1).dot(&v).abs() < TOL);
            assert!(b.column(0).dot(&b.column(1)).abs() < TOL);
        }
    }
}
