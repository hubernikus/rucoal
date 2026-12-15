//! Small linear algebra helpers.
//!
//! Port of coal `include/coal/internal/tools.h`.

use super::{Matrix3s, Vec3s};

/// Scalar triple product `x . (y x z)` (coal `triple`).
#[must_use]
pub fn triple(x: &Vec3s, y: &Vec3s, z: &Vec3s) -> f64 {
    x.dot(&y.cross(z))
}

/// Two unit vectors `(u, v)` orthogonal to the unit vector `w`
/// (coal `generateCoordinateSystem`).
#[must_use]
pub fn generate_coordinate_system(w: &Vec3s) -> (Vec3s, Vec3s) {
    let mut u = Vec3s::zeros();
    let mut v = Vec3s::zeros();
    if w[0].abs() >= w[1].abs() {
        let inv_length = 1.0 / (w[0] * w[0] + w[2] * w[2]).sqrt();
        u[0] = -w[2] * inv_length;
        u[1] = 0.0;
        u[2] = w[0] * inv_length;
        v[0] = w[1] * u[2];
        v[1] = w[2] * u[0] - w[0] * u[2];
        v[2] = -w[1] * u[0];
    } else {
        let inv_length = 1.0 / (w[1] * w[1] + w[2] * w[2]).sqrt();
        u[0] = 0.0;
        u[1] = w[2] * inv_length;
        u[2] = -w[1] * inv_length;
        v[0] = w[1] * u[2] - w[2] * u[1];
        v[1] = -w[0] * u[2];
        v[2] = w[0] * u[1];
    }
    (u, v)
}

/// Pose of frame 2 in frame 1 as `(R1^T R2, R1^T (t2 - t1))` (coal `relativeTransform`).
#[must_use]
pub fn relative_transform(
    r1: &Matrix3s,
    t1: &Vec3s,
    r2: &Matrix3s,
    t2: &Vec3s,
) -> (Matrix3s, Vec3s) {
    (r1.transpose() * r2, r1.transpose() * (t2 - t1))
}

/// Eigenvalues and eigenvectors of a symmetric 3x3 matrix by Jacobi rotations (coal `eigen`).
///
/// Returns `(dout, vout)` as coal fills them: `vout[i]` is row `i` of the eigenvector matrix,
/// whose columns are the eigenvectors of the values in `dout`.
/// Returns `None` where coal prints "too many iterations" and leaves its outputs unset.
#[must_use]
#[expect(clippy::many_single_char_names, reason = "keeps coal's variable names")]
pub fn eigen(m: &Matrix3s) -> Option<([f64; 3], [Vec3s; 3])> {
    const N: usize = 3;
    let mut r = *m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut b = [r[(0, 0)], r[(1, 1)], r[(2, 2)]];
    let mut d = b;
    let mut z = [0.0; 3];
    for i in 0..50 {
        let mut sm = 0.0;
        for ip in 0..N {
            for iq in ip + 1..N {
                sm += r[(ip, iq)].abs();
            }
        }
        if sm == 0.0 {
            return Some((d, v.map(Vec3s::from)));
        }
        let tresh = if i < 3 { 0.2 * sm / 9.0 } else { 0.0 };
        for ip in 0..N {
            for iq in ip + 1..N {
                let g = 100.0 * r[(ip, iq)].abs();
                // Exact float comparisons are coal's test for "g is negligible".
                #[expect(clippy::float_cmp, reason = "coal's negligibility test")]
                let negligible =
                    i > 3 && d[ip].abs() + g == d[ip].abs() && d[iq].abs() + g == d[iq].abs();
                if negligible {
                    r[(ip, iq)] = 0.0;
                } else if r[(ip, iq)].abs() > tresh {
                    let mut h = d[iq] - d[ip];
                    #[expect(clippy::float_cmp, reason = "coal's negligibility test")]
                    let t = if h.abs() + g == h.abs() {
                        r[(ip, iq)] / h
                    } else {
                        let theta = 0.5 * h / r[(ip, iq)];
                        let t = 1.0 / (theta.abs() + (1.0 + theta * theta).sqrt());
                        if theta < 0.0 { -t } else { t }
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    let tau = s / (1.0 + c);
                    h = t * r[(ip, iq)];
                    z[ip] -= h;
                    z[iq] += h;
                    d[ip] -= h;
                    d[iq] += h;
                    r[(ip, iq)] = 0.0;
                    let rotate = |g: f64, h: f64| (g - s * (h + g * tau), h + s * (g - h * tau));
                    for j in 0..ip {
                        (r[(j, ip)], r[(j, iq)]) = rotate(r[(j, ip)], r[(j, iq)]);
                    }
                    for j in ip + 1..iq {
                        (r[(ip, j)], r[(j, iq)]) = rotate(r[(ip, j)], r[(j, iq)]);
                    }
                    for j in iq + 1..N {
                        (r[(ip, j)], r[(iq, j)]) = rotate(r[(ip, j)], r[(iq, j)]);
                    }
                    for row in &mut v {
                        (row[ip], row[iq]) = rotate(row[ip], row[iq]);
                    }
                }
            }
        }
        for ip in 0..N {
            b[ip] += z[ip];
            d[ip] = b[ip];
            z[ip] = 0.0;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-12;

    #[test]
    fn triple_is_determinant() {
        let (x, y, z) = (
            Vec3s::new(1.0, 2.0, 3.0),
            Vec3s::new(0.0, 1.0, 4.0),
            Vec3s::new(5.0, 6.0, 0.0),
        );
        let det = Matrix3s::from_columns(&[x, y, z]).determinant();
        assert!((triple(&x, &y, &z) - det).abs() < TOL);
    }

    #[test]
    fn coordinate_system_is_orthonormal() {
        for w in [Vec3s::new(1.0, 2.0, -0.5), Vec3s::new(0.1, -3.0, 0.4)] {
            let w = w.normalize();
            let (u, v) = generate_coordinate_system(&w);
            for (a, b) in [(u, v), (u, w), (v, w)] {
                assert!(a.dot(&b).abs() < TOL);
            }
            assert!((u.norm() - 1.0).abs() < TOL);
            assert!((v.norm() - 1.0).abs() < TOL);
        }
    }

    #[test]
    fn relative_transform_expresses_frame_2_in_frame_1() {
        let r1 = nalgebra::Rotation3::from_euler_angles(0.1, 0.5, -0.3).into_inner();
        let (t1, t2) = (Vec3s::new(1.0, 0.0, 2.0), Vec3s::new(-1.0, 3.0, 0.0));
        let (r, t) = relative_transform(&r1, &t1, &Matrix3s::identity(), &t2);
        assert!((r1 * t + t1 - t2).norm() < TOL);
        assert!((r1 * r - Matrix3s::identity()).norm() < TOL);
    }

    #[test]
    fn eigen_decomposes_symmetric_matrix() {
        let m = Matrix3s::new(4.0, 1.0, 0.5, 1.0, 3.0, -0.2, 0.5, -0.2, 1.0);
        let (d, rows) = eigen(&m).expect("converges");
        let vecs = Matrix3s::from_rows(&rows.map(|r| r.transpose()));
        for (i, &lambda) in d.iter().enumerate() {
            let e = vecs.column(i);
            assert!((m * e - lambda * e).norm() < TOL);
        }
        assert!((vecs.transpose() * vecs - Matrix3s::identity()).norm() < TOL);
    }

    #[test]
    fn eigen_of_diagonal_matrix_is_immediate() {
        let (d, rows) =
            eigen(&Matrix3s::from_diagonal(&Vec3s::new(3.0, 1.0, 2.0))).expect("converges");
        assert_eq!(d, [3.0, 1.0, 2.0]);
        assert_eq!(rows, [Vec3s::x(), Vec3s::y(), Vec3s::z()]);
    }
}
