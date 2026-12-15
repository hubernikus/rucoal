//! Volume, inertia, centre of mass, inflation, signed distance and bounding vertices of shapes,
//! as `impl` blocks on the structs of [`super::geometric_shapes`].

use std::f64::consts::PI;

use super::geometric_shapes::{
    Box, Capsule, Cone, Cylinder, Ellipsoid, Halfspace, Plane, Sphere, TriangleP,
};
use crate::Error;
use crate::math::{Matrix3s, Transform3s, Vec3s};

const TOO_SMALL: Error =
    Error::InvalidArgument("value is two small. It should be at least: minInflationValue()");

/// Volume, centre of mass and inertia for unit density.
///
/// The defaults hold for shapes without a finite volume: zero volume and centre of mass,
/// NaN inertia.
pub trait MassProperties {
    /// Centre of mass.
    fn compute_com(&self) -> Vec3s {
        Vec3s::zeros()
    }

    /// Inertia matrix about the origin.
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        Matrix3s::repeat(f64::NAN)
    }

    /// Volume in cubic metres.
    fn compute_volume(&self) -> f64 {
        0.0
    }

    /// Inertia matrix about the centre of mass (parallel axis theorem).
    fn compute_moment_of_inertia_related_to_com(&self) -> Matrix3s {
        let c = self.compute_moment_of_inertia();
        let com = self.compute_com();
        let v = self.compute_volume();
        Matrix3s::new(
            c[(0, 0)] - v * (com[1] * com[1] + com[2] * com[2]),
            c[(0, 1)] + v * com[0] * com[1],
            c[(0, 2)] + v * com[0] * com[2],
            c[(1, 0)] + v * com[1] * com[0],
            c[(1, 1)] - v * (com[0] * com[0] + com[2] * com[2]),
            c[(1, 2)] + v * com[1] * com[2],
            c[(2, 0)] + v * com[2] * com[0],
            c[(2, 1)] + v * com[2] * com[1],
            c[(2, 2)] - v * (com[0] * com[0] + com[1] * com[1]),
        )
    }
}

/// A triangle has no volume: the defaults apply.
impl MassProperties for TriangleP {}
/// A half-space is unbounded: the defaults apply.
impl MassProperties for Halfspace {}
/// A plane has no volume: the defaults apply.
impl MassProperties for Plane {}

impl MassProperties for Box {
    fn compute_volume(&self) -> f64 {
        8.0 * self.half_side.product()
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let v = self.compute_volume();
        let s = self.half_side.component_mul(&self.half_side) * v;
        Matrix3s::from_diagonal(&(Vec3s::new(s[1] + s[2], s[0] + s[2], s[0] + s[1]) / 3.0))
    }
}

impl MassProperties for Sphere {
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let i = 0.4 * self.radius * self.radius * self.compute_volume();
        Matrix3s::identity() * i
    }

    fn compute_volume(&self) -> f64 {
        4.0 * PI * self.radius * self.radius * self.radius / 3.0
    }
}

impl MassProperties for Ellipsoid {
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let v = self.compute_volume();
        let a2 = v * self.radii[0] * self.radii[0];
        let b2 = v * self.radii[1] * self.radii[1];
        let c2 = v * self.radii[2] * self.radii[2];
        Matrix3s::from_diagonal(&Vec3s::new(
            0.2 * (b2 + c2),
            0.2 * (a2 + c2),
            0.2 * (a2 + b2),
        ))
    }

    fn compute_volume(&self) -> f64 {
        4.0 * PI * self.radii[0] * self.radii[1] * self.radii[2] / 3.0
    }
}

impl MassProperties for Capsule {
    fn compute_volume(&self) -> f64 {
        PI * self.radius * self.radius * ((self.half_length * 2.0) + self.radius * 4.0 / 3.0)
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let (r, hl) = (self.radius, self.half_length);
        let v_cyl = r * r * (hl * 2.0) * PI;
        let v_sph = r * r * r * PI * 4.0 / 3.0;
        let h2 = hl * hl;
        let r2 = r * r;
        let ix = v_cyl * (h2 / 3. + r2 / 4.) + v_sph * (0.4 * r2 + h2 + 0.75 * r * hl);
        let iz = (0.5 * v_cyl + 0.4 * v_sph) * r * r;
        Matrix3s::from_diagonal(&Vec3s::new(ix, ix, iz))
    }
}

impl MassProperties for Cone {
    fn compute_volume(&self) -> f64 {
        PI * self.radius * self.radius * (self.half_length * 2.0) / 3.0
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let (r, hl) = (self.radius, self.half_length);
        let v = self.compute_volume();
        let ix = v * (0.4 * hl * hl + 3.0 * r * r / 20.0);
        let iz = 0.3 * v * r * r;
        Matrix3s::from_diagonal(&Vec3s::new(ix, ix, iz))
    }

    fn compute_com(&self) -> Vec3s {
        Vec3s::new(0.0, 0.0, -0.5 * self.half_length)
    }
}

impl MassProperties for Cylinder {
    fn compute_volume(&self) -> f64 {
        PI * self.radius * self.radius * (self.half_length * 2.0)
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let (r, hl) = (self.radius, self.half_length);
        let v = self.compute_volume();
        let ix = v * (r * r / 4.0 + hl * hl / 3.0);
        let iz = v * r * r / 2.0;
        Matrix3s::from_diagonal(&Vec3s::new(ix, ix, iz))
    }
}

/// Icosahedron vertices from edge `a` and `b = golden ratio * a`, scaled by `s` per axis and
/// shifted by `z` along z; bounds spheres, ellipsoids and capsule caps.
fn icosahedron(a: f64, b: f64, s: Vec3s, z: f64, tf: &Transform3s) -> [Vec3s; 12] {
    let (sa, sb) = (s * a, s * b);
    [
        (0.0, sa[1], sb[2]),
        (0.0, -sa[1], sb[2]),
        (0.0, sa[1], -sb[2]),
        (0.0, -sa[1], -sb[2]),
        (sa[0], sb[1], 0.0),
        (-sa[0], sb[1], 0.0),
        (sa[0], -sb[1], 0.0),
        (-sa[0], -sb[1], 0.0),
        (sb[0], 0.0, sa[2]),
        (sb[0], 0.0, -sa[2]),
        (-sb[0], 0.0, sa[2]),
        (-sb[0], 0.0, -sa[2]),
    ]
    .map(|(x, y, w)| tf.transform(&Vec3s::new(x, y, w + z)))
}

/// Edges `(a, golden ratio * a)` of the icosahedron that bounds a sphere of `radius`.
fn icosahedron_edges(radius: f64) -> (f64, f64) {
    let m = f64::midpoint(1.0, 5.0_f64.sqrt());
    let edge_size = radius * 6.0 / (27.0_f64.sqrt() + 15.0_f64.sqrt());
    (edge_size, m * edge_size)
}

/// Hexagon at height `z` around a circle of radius `r`; bounds cone, cylinder and capsule rims.
fn hexagon(r: f64, z: f64, tf: &Transform3s) -> [Vec3s; 6] {
    let r2 = r * 2.0 / 3.0_f64.sqrt();
    let a = 0.5 * r2;
    [(r2, 0.0), (a, r), (-a, r), (-r2, 0.0), (-a, -r), (a, -r)]
        .map(|(x, y)| tf.transform(&Vec3s::new(x, y, z)))
}

impl Box {
    /// Smallest inflation `value` that still leaves a box.
    #[must_use]
    pub fn min_inflation_value(&self) -> f64 {
        -self.half_side.min()
    }

    /// Box grown by `value` on every side, and the pose of the new box in this box's frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        Ok((
            Self::from_side(&(2.0 * (self.half_side + Vec3s::repeat(value)))),
            Transform3s::identity(),
        ))
    }

    /// The eight corners in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        let [a, b, c]: [f64; 3] = self.half_side.into();
        [
            (a, b, c),
            (a, b, -c),
            (a, -b, c),
            (a, -b, -c),
            (-a, b, c),
            (-a, b, -c),
            (-a, -b, c),
            (-a, -b, -c),
        ]
        .map(|(x, y, z)| tf.transform(&Vec3s::new(x, y, z)))
        .to_vec()
    }
}

impl Sphere {
    /// Smallest inflation `value` that still leaves a sphere.
    #[must_use]
    pub fn min_inflation_value(&self) -> f64 {
        -self.radius
    }

    /// Sphere with radius grown by `value`, and its pose in this sphere's frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        Ok((Self::new(self.radius + value), Transform3s::identity()))
    }

    /// Vertices of an icosahedron that bounds the sphere, in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        let (a, b) = icosahedron_edges(self.radius);
        icosahedron(a, b, Vec3s::repeat(1.0), 0.0, tf).to_vec()
    }
}

impl Ellipsoid {
    /// Smallest inflation `value` that still leaves an ellipsoid.
    #[must_use]
    pub fn min_inflation_value(&self) -> f64 {
        -self.radii.min()
    }

    /// Ellipsoid with every radius grown by `value`, and its pose in this ellipsoid's frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        Ok((
            Self::from_radii(self.radii + Vec3s::repeat(value)),
            Transform3s::identity(),
        ))
    }

    /// Vertices of an icosahedron scaled by the radii, in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        let phi = f64::midpoint(1.0, 5.0_f64.sqrt());
        let a = 3.0_f64.sqrt() / (phi * phi);
        icosahedron(a, phi * a, self.radii, 0.0, tf).to_vec()
    }
}

impl Capsule {
    /// Smallest inflation `value` that still leaves a capsule.
    #[must_use]
    pub fn min_inflation_value(&self) -> f64 {
        -self.radius
    }

    /// Capsule with radius grown by `value`, and its pose in this capsule's frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        Ok((
            Self::new(self.radius + value, 2.0 * self.half_length),
            Transform3s::identity(),
        ))
    }

    /// Vertices of an icosahedron around each cap and a hexagon around each rim, in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        let (a, b) = icosahedron_edges(self.radius);
        let hl = self.half_length;
        let ones = Vec3s::repeat(1.0);
        let mut result = icosahedron(a, b, ones, hl, tf).to_vec();
        result.extend(icosahedron(a, b, ones, -hl, tf));
        result.extend(hexagon(self.radius, hl, tf));
        result.extend(hexagon(self.radius, -hl, tf));
        result
    }
}

impl Cone {
    /// Smallest inflation `value` that still leaves a cone.
    #[must_use]
    pub fn min_inflation_value(&self) -> f64 {
        -self.radius.min(self.half_length)
    }

    /// Cone whose surface moved outwards by `value`, and its pose in this cone's frame
    /// (the centre shifts along z because the apex moves further than the base).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        let tan_alpha = 2.0 * self.half_length / self.radius;
        let sin_alpha = tan_alpha / (1.0 + tan_alpha * tan_alpha).sqrt();
        let top_inflation = value / sin_alpha;
        let bottom_inflation = value;

        let new_lz = 2.0 * self.half_length + top_inflation + bottom_inflation;
        let new_center_z = f64::midpoint(top_inflation, bottom_inflation);
        let new_radius = new_lz / tan_alpha;

        Ok((
            Self::new(new_radius, new_lz),
            Transform3s::from_translation(Vec3s::new(0., 0., new_center_z)),
        ))
    }

    /// Vertices of a hexagonal pyramid that bounds the cone, in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        let mut result = hexagon(self.radius, -self.half_length, tf).to_vec();
        result.push(tf.transform(&Vec3s::new(0.0, 0.0, self.half_length)));
        result
    }
}

impl Cylinder {
    /// Smallest inflation `value` that still leaves a cylinder.
    #[must_use]
    pub fn min_inflation_value(&self) -> f64 {
        -self.radius.min(self.half_length)
    }

    /// Cylinder grown by `value` radially and at both ends, and its pose in this cylinder's frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        Ok((
            Self::new(self.radius + value, 2.0 * (self.half_length + value)),
            Transform3s::identity(),
        ))
    }

    /// Vertices of a hexagonal prism that bounds the cylinder, in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        let mut result = hexagon(self.radius, -self.half_length, tf).to_vec();
        result.extend(hexagon(self.radius, self.half_length, tf));
        result
    }
}

impl TriangleP {
    /// The three vertices in pose `tf`.
    #[must_use]
    pub fn bound_vertices(&self, tf: &Transform3s) -> Vec<Vec3s> {
        vec![
            tf.transform(&self.a),
            tf.transform(&self.b),
            tf.transform(&self.c),
        ]
    }
}

/// Normal and offset of the plane `n . x = d` moved by `tf`: `n' = R n`, `d' = d + n' . T`.
fn transform_plane(n: &Vec3s, d: f64, tf: &Transform3s) -> (Vec3s, f64) {
    let n = tf.rotation() * n;
    let d = d + n.dot(tf.translation());
    (n, d)
}

impl Halfspace {
    /// Signed distance of `p` to the boundary moved out by the swept-sphere radius;
    /// negative inside.
    #[must_use]
    pub fn signed_distance(&self, p: &Vec3s) -> f64 {
        self.n.dot(p) - (self.d + self.base.swept_sphere_radius())
    }

    /// Absolute value of [`Self::signed_distance`].
    #[must_use]
    pub fn distance(&self, p: &Vec3s) -> f64 {
        self.signed_distance(p).abs()
    }

    /// Smallest inflation `value`: any finite value works.
    #[must_use]
    pub const fn min_inflation_value(&self) -> f64 {
        f64::MIN
    }

    /// Half-space with its boundary moved outwards by `value`, and its pose in this frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if `value <= self.min_inflation_value()`.
    pub fn inflated(&self, value: f64) -> Result<(Self, Transform3s), Error> {
        if value <= self.min_inflation_value() {
            return Err(TOO_SMALL);
        }
        Ok((Self::new(self.n, self.d + value), Transform3s::identity()))
    }

    /// The half-space moved by `tf`, keeping the swept-sphere radius.
    #[must_use]
    pub fn transform(&self, tf: &Transform3s) -> Self {
        let (n, d) = transform_plane(&self.n, self.d, tf);
        Self {
            base: self.base,
            ..Self::new(n, d)
        }
    }
}

impl Plane {
    /// Signed distance of `p` to the plane thickened by the swept-sphere radius;
    /// negative inside that slab.
    #[must_use]
    pub fn signed_distance(&self, p: &Vec3s) -> f64 {
        let dist = self.n.dot(p) - self.d;
        let signed_dist = (self.n.dot(p) - self.d).abs() - self.base.swept_sphere_radius();
        if dist >= 0.0 {
            return signed_dist;
        }
        if signed_dist >= 0.0 {
            return -signed_dist;
        }
        signed_dist
    }

    /// Distance of `p` to the surface of the plane thickened by the swept-sphere radius.
    #[must_use]
    pub fn distance(&self, p: &Vec3s) -> f64 {
        ((self.n.dot(p) - self.d).abs() - self.base.swept_sphere_radius()).abs()
    }

    /// The plane moved by `tf`, keeping the swept-sphere radius.
    #[must_use]
    pub fn transform(&self, tf: &Transform3s) -> Self {
        let (n, d) = transform_plane(&self.n, self.d, tf);
        Self {
            base: self.base,
            ..Self::new(n, d)
        }
    }

    /// The plane moved by `tf`, as the half-spaces `n . x <= d` and `-n . x <= -d`,
    /// both keeping the swept-sphere radius.
    #[must_use]
    pub fn transform_to_halfspaces(&self, tf: &Transform3s) -> [Halfspace; 2] {
        let (n, d) = transform_plane(&self.n, self.d, tf);
        [Halfspace::new(n, d), Halfspace::new(-n, -d)].map(|h| Halfspace {
            base: self.base,
            ..h
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-15;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOL
    }

    fn pose() -> Transform3s {
        let r = Matrix3s::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        Transform3s::new(r, Vec3s::new(1.0, 2.0, 3.0))
    }

    #[test]
    fn inflation_limits_and_results() {
        let b = Box::new(0.6, 0.4, 0.8);
        assert!(close(b.min_inflation_value(), -0.2));
        assert_eq!(b.inflated(-0.2), Err(TOO_SMALL));
        let (bi, tf) = b.inflated(0.1).unwrap();
        assert!((bi.half_side - Vec3s::new(0.4, 0.3, 0.5)).norm() <= TOL);
        assert!(tf.is_identity(0.0));

        assert_eq!(Sphere::new(0.4).inflated(-0.4), Err(TOO_SMALL));
        assert!(close(
            Sphere::new(0.4).inflated(-0.1).unwrap().0.radius,
            0.3
        ));

        let e = Ellipsoid::new(0.3, 0.45, 0.2);
        assert!(close(e.min_inflation_value(), -0.2));
        let ei = e.inflated(0.05).unwrap().0;
        assert!((ei.radii - Vec3s::new(0.35, 0.5, 0.25)).norm() <= TOL);

        let c = Capsule::new(0.25, 0.7).inflated(0.05).unwrap().0;
        assert!(close(c.radius, 0.3) && close(c.half_length, 0.35));

        let cy = Cylinder::new(0.3, 0.6);
        assert!(close(cy.min_inflation_value(), -0.3));
        let cyi = cy.inflated(0.1).unwrap().0;
        assert!(close(cyi.radius, 0.4) && close(cyi.half_length, 0.4));

        let h = Halfspace::new(Vec3s::z(), 1.0);
        assert_eq!(h.inflated(f64::MIN), Err(TOO_SMALL));
        assert!(close(h.inflated(-5.0).unwrap().0.d, -4.0));
    }

    #[test]
    fn inflated_cone_keeps_its_angle_and_offsets_its_surface() {
        let cone = Cone::new(0.35, 0.7);
        assert!(close(cone.min_inflation_value(), -0.35));
        let value = 0.05;
        let (big, tf) = cone.inflated(value).unwrap();
        let tan = |c: &Cone| 2.0 * c.half_length / c.radius;
        assert!(close(tan(&big), tan(&cone)));
        // The shift of the centre is half the growth in length, so the base stays where it
        // was and the apex moves up by both inflations; kept as the reference behaves.
        let base = tf.translation()[2] - big.half_length;
        assert!(close(base, -cone.half_length));
        let apex = tf.translation()[2] + big.half_length;
        let side_normal = Vec3s::new(2.0 * cone.half_length, 0.0, cone.radius).normalize();
        let top_inflation = value / side_normal[0];
        assert!(close(apex, cone.half_length + top_inflation + value));
    }

    #[test]
    fn halfspace_signed_distance_includes_swept_sphere() {
        let mut h = Halfspace::new(Vec3s::z(), 1.0);
        h.base.set_swept_sphere_radius(0.25).unwrap();
        assert!(close(h.signed_distance(&Vec3s::new(5.0, 0.0, 2.0)), 0.75));
        assert!(close(h.signed_distance(&Vec3s::new(0.0, 0.0, 0.0)), -1.25));
        assert!(close(h.distance(&Vec3s::zeros()), 1.25));
    }

    #[test]
    fn plane_signed_distance_sign_follows_the_normal_side() {
        let mut p = Plane::new(Vec3s::z(), 1.0);
        p.base.set_swept_sphere_radius(0.25).unwrap();
        for (z, want) in [(2.0, 0.75), (0.0, -0.75), (1.1, -0.15), (0.9, -0.15)] {
            let q = Vec3s::new(0.0, 0.0, z);
            assert!(close(p.signed_distance(&q), want), "z {z}");
            assert!(close(p.distance(&q), want.abs()), "z {z}");
        }
    }

    #[test]
    fn transformed_halfspace_and_plane() {
        let tf = pose();
        let mut h = Halfspace::new(Vec3s::x(), 0.5);
        h.base.set_swept_sphere_radius(0.1).unwrap();
        let ht = h.transform(&tf);
        assert_eq!(ht.n, Vec3s::y());
        assert!(close(ht.d, 2.5));
        assert_eq!(ht.base, h.base);

        let mut p = Plane::new(Vec3s::x(), 0.5);
        p.base.set_swept_sphere_radius(0.1).unwrap();
        let pt = p.transform(&tf);
        assert_eq!((pt.n, pt.d, pt.base), (ht.n, ht.d, p.base));
        let [h0, h1] = p.transform_to_halfspaces(&tf);
        assert_eq!((h0.n, h0.d, h0.base), (ht.n, ht.d, p.base));
        assert_eq!((h1.n, h1.d, h1.base), (-ht.n, -ht.d, p.base));
    }

    /// Smallest distance of the convex hull's faces to the centre, approximated by the
    /// largest support of the bound vertices in sampled directions being at least `r`.
    fn bounds_ball(vertices: &[Vec3s], centre: &Vec3s, r: f64) -> bool {
        let n = 40;
        (0..n).all(|i| {
            (0..n).all(|j| {
                let theta = PI * (f64::from(i) + 0.5) / f64::from(n);
                let phi = 2.0 * PI * f64::from(j) / f64::from(n);
                let dir = Vec3s::new(
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                );
                vertices
                    .iter()
                    .map(|v| (v - centre).dot(&dir))
                    .fold(f64::MIN, f64::max)
                    >= r - TOL
            })
        })
    }

    #[test]
    fn bound_vertices_counts_and_cover() {
        let tf = pose();
        let centre = tf.translation();
        let sphere = Sphere::new(0.4).bound_vertices(&tf);
        assert_eq!(sphere.len(), 12);
        assert!(bounds_ball(&sphere, centre, 0.4));
        // Icosahedron with inradius r: circumradius r * sqrt(15 - 6 sqrt 5).
        let circum = 0.4 * (15.0 - 6.0 * 5.0_f64.sqrt()).sqrt();
        assert!(
            sphere
                .iter()
                .all(|v| ((v - centre).norm() - circum).abs() <= 1e-12)
        );

        let ellipsoid = Ellipsoid::new(0.3, 0.3, 0.3).bound_vertices(&tf);
        assert_eq!(ellipsoid.len(), 12);
        assert!(bounds_ball(&ellipsoid, centre, 0.3));

        let corners = Box::new(0.6, 0.4, 0.8).bound_vertices(&tf);
        assert_eq!(corners.len(), 8);
        assert!(corners.contains(&tf.transform(&Vec3s::new(-0.3, 0.2, -0.4))));

        let capsule = Capsule::new(0.25, 0.7).bound_vertices(&tf);
        assert_eq!(capsule.len(), 36);
        let top = tf.transform(&Vec3s::new(0.0, 0.0, 0.35));
        assert!(bounds_ball(&capsule, &top, 0.25));

        let cone = Cone::new(0.35, 0.7).bound_vertices(&tf);
        assert_eq!(cone.len(), 7);
        assert_eq!(cone[6], tf.transform(&Vec3s::new(0.0, 0.0, 0.35)));
        // Hexagon around the base circle: every edge midpoint lies on the circle.
        let mid = (cone[0] + cone[1]) / 2.0;
        let base = tf.transform(&Vec3s::new(0.0, 0.0, -0.35));
        assert!(((mid - base).norm() - 0.35).abs() <= 1e-15);

        let cyl = Cylinder::new(0.3, 0.6).bound_vertices(&tf);
        assert_eq!(cyl.len(), 12);
        assert_eq!(
            cyl[6],
            tf.transform(&Vec3s::new(0.6 / 3.0_f64.sqrt(), 0.0, 0.3))
        );

        let tri = TriangleP::new(Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert_eq!(
            tri.bound_vertices(&tf),
            vec![
                tf.transform(&tri.a),
                tf.transform(&tri.b),
                tf.transform(&tri.c)
            ]
        );
    }
}
