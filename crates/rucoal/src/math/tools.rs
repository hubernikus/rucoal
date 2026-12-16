//! Small linear algebra helpers.

use super::{Matrix3s, Vec3s};

/// Scalar triple product `x . (y x z)`.
#[must_use]
pub fn triple(x: &Vec3s, y: &Vec3s, z: &Vec3s) -> f64 {
    x.dot(&y.cross(z))
}

/// Two unit vectors `(u, v)` orthogonal to the unit vector `w`.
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

/// Pose of frame 2 in frame 1 as `(R1^T R2, R1^T (t2 - t1))`.
#[must_use]
pub fn relative_transform(
    r1: &Matrix3s,
    t1: &Vec3s,
    r2: &Matrix3s,
    t2: &Vec3s,
) -> (Matrix3s, Vec3s) {
    (r1.transpose() * r2, r1.transpose() * (t2 - t1))
}

/// Eigen decomposition of a symmetric 3x3 matrix: `(dout, vout)`.
pub type Eigen3 = ([f64; 3], [Vec3s; 3]);

/// Eigenvalues and eigenvectors of a symmetric 3x3 matrix by Jacobi rotations.
///
/// Returns `(dout, vout)`: `vout[i]` is row `i` of the eigenvector matrix,
/// whose columns are the eigenvectors of the values in `dout`.
/// Returns `None` if the iterations do not converge.
#[must_use]
pub fn eigen(m: &Matrix3s) -> Option<Eigen3> {
    let [e] = eigen_n([m]);
    e
}

/// [`eigen`] of several matrices at once, each with exactly the result of [`eigen`].
///
/// The rotations of the matrices alternate, so the CPU overlaps their serial chains of
/// divisions and square roots.
#[must_use]
pub fn eigen_n<const K: usize>(ms: [&Matrix3s; K]) -> [Option<Eigen3>; K] {
    let mut js = ms.map(Jacobi::new);
    for i in 0..50 {
        for j in &mut js {
            j.check_convergence(i);
        }
        if js.iter().all(|j| j.converged) {
            break;
        }
        // Constant indices let each rotation unroll without bounds checks.
        for j in &mut js {
            j.rotate::<0, 1>(i);
        }
        for j in &mut js {
            j.rotate::<0, 2>(i);
        }
        for j in &mut js {
            j.rotate::<1, 2>(i);
        }
        for j in &mut js {
            j.end_sweep();
        }
    }
    js.map(|j| j.converged.then(|| (j.d, j.v.map(Vec3s::from))))
}

/// State of the Jacobi iterations of one matrix in [`eigen_n`]: the matrix being
/// diagonalised (upper triangle used), the eigenvector rows, the diagonal, its value at the
/// start of the sweep and its update during the sweep.
struct Jacobi {
    r: [[f64; 3]; 3],
    v: [[f64; 3]; 3],
    d: [f64; 3],
    b: [f64; 3],
    z: [f64; 3],
    tresh: f64,
    converged: bool,
}

impl Jacobi {
    fn new(m: &Matrix3s) -> Self {
        let d = [m[(0, 0)], m[(1, 1)], m[(2, 2)]];
        Self {
            r: [
                [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
                [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
                [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
            ],
            v: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            d,
            b: d,
            z: [0.0; 3],
            tresh: 0.0,
            converged: false,
        }
    }

    /// Stops once the off-diagonal part is zero, else sets the threshold of sweep `i`.
    fn check_convergence(&mut self, i: usize) {
        if self.converged {
            return;
        }
        let r = &self.r;
        let sm = r[0][1].abs() + r[0][2].abs() + r[1][2].abs();
        if sm == 0.0 {
            self.converged = true;
        }
        self.tresh = if i < 3 { 0.2 * sm / 9.0 } else { 0.0 };
    }

    /// Annihilates `r[IP][IQ]` in sweep `i` if it exceeds the threshold.
    #[expect(clippy::many_single_char_names, reason = "classic Jacobi names")]
    fn rotate<const IP: usize, const IQ: usize>(&mut self, i: usize) {
        if self.converged {
            return;
        }
        let (r, d) = (&mut self.r, &mut self.d);
        let g = 100.0 * r[IP][IQ].abs();
        // Exact float comparisons test whether `g` is negligible at f64 precision.
        #[expect(clippy::float_cmp, reason = "exact negligibility test")]
        let negligible = i > 3 && d[IP].abs() + g == d[IP].abs() && d[IQ].abs() + g == d[IQ].abs();
        if negligible {
            r[IP][IQ] = 0.0;
        } else if r[IP][IQ].abs() > self.tresh {
            let mut h = d[IQ] - d[IP];
            #[expect(clippy::float_cmp, reason = "exact negligibility test")]
            let t = if h.abs() + g == h.abs() {
                r[IP][IQ] / h
            } else {
                let theta = 0.5 * h / r[IP][IQ];
                let t = 1.0 / (theta.abs() + (1.0 + theta * theta).sqrt());
                if theta < 0.0 { -t } else { t }
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let tau = s / (1.0 + c);
            h = t * r[IP][IQ];
            self.z[IP] -= h;
            self.z[IQ] += h;
            d[IP] -= h;
            d[IQ] += h;
            r[IP][IQ] = 0.0;
            let rotate = |g: f64, h: f64| (g - s * (h + g * tau), h + s * (g - h * tau));
            for row in &mut r[..IP] {
                (row[IP], row[IQ]) = rotate(row[IP], row[IQ]);
            }
            for j in IP + 1..IQ {
                (r[IP][j], r[j][IQ]) = rotate(r[IP][j], r[j][IQ]);
            }
            for j in IQ + 1..3 {
                (r[IP][j], r[IQ][j]) = rotate(r[IP][j], r[IQ][j]);
            }
            for row in &mut self.v {
                (row[IP], row[IQ]) = rotate(row[IP], row[IQ]);
            }
        }
    }

    /// Applies the updates of the sweep to the diagonal.
    fn end_sweep(&mut self) {
        if self.converged {
            return;
        }
        for ip in 0..3 {
            self.b[ip] += self.z[ip];
            self.d[ip] = self.b[ip];
            self.z[ip] = 0.0;
        }
    }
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

    #[test]
    fn eigen_n_equals_eigen_of_each_matrix() {
        let ms = [
            Matrix3s::new(4.0, 1.0, 0.5, 1.0, 3.0, -0.2, 0.5, -0.2, 1.0),
            Matrix3s::from_diagonal(&Vec3s::new(3.0, 1.0, 2.0)),
            Matrix3s::new(1.0, 1e-3, 2.0, 1e-3, 1.0, 0.0, 2.0, 0.0, 5.0),
        ];
        let together = eigen_n([&ms[0], &ms[1], &ms[2]]);
        assert_eq!(together, ms.each_ref().map(eigen));
        assert_eq!(eigen_n([&ms[1], &ms[0]]), [eigen(&ms[1]), eigen(&ms[0])]);
    }
}
