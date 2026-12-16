//! Rules splitting the primitives of a BVH node between its two children.

use super::bv_node::Bv;
use super::bvh_internal::BvhModelType;
use crate::math::{Triangle, Vec3s};

/// Where a node's primitives are split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SplitMethodType {
    /// At the mean of the primitive centres.
    #[default]
    Mean,
    /// At the median of the primitive centres.
    Median,
    /// At the centre of the node's bounding volume.
    BvCenter,
}

/// Splits primitives by the side of a plane their centre lies on.
///
/// Oriented volumes (with a [`Bv::split_vector`]) split across their first axis, the others
/// across the world axis along which they are widest.
#[derive(Clone, Copy, Debug)]
pub struct BvSplitter<'a> {
    split_axis: usize,
    split_vector: Option<Vec3s>,
    split_value: f64,
    vertices: &'a [Vec3s],
    tri_indices: Option<&'a [Triangle]>,
    model_type: BvhModelType,
    split_method: SplitMethodType,
}

impl<'a> BvSplitter<'a> {
    /// Splitter of the primitives of a model with `vertices` and `tri_indices`.
    #[must_use]
    pub const fn new(
        split_method: SplitMethodType,
        vertices: &'a [Vec3s],
        tri_indices: Option<&'a [Triangle]>,
        model_type: BvhModelType,
    ) -> Self {
        Self {
            split_axis: 0,
            split_vector: None,
            split_value: 0.0,
            vertices,
            tri_indices,
            model_type,
            split_method,
        }
    }

    /// Sets the split plane for the primitives `primitive_indices` inside `bv`.
    pub fn compute_rule<BV: Bv>(&mut self, bv: &BV, primitive_indices: &[usize]) {
        self.split_vector = bv.split_vector();
        if self.split_vector.is_none() {
            self.split_axis = if bv.width() >= bv.height() && bv.width() >= bv.depth() {
                0
            } else if bv.height() >= bv.width() && bv.height() >= bv.depth() {
                1
            } else {
                2
            };
        }
        self.split_value = match self.split_method {
            SplitMethodType::Mean => self.mean(primitive_indices),
            SplitMethodType::Median => self.median(primitive_indices),
            SplitMethodType::BvCenter => {
                let center = bv.center();
                // Oriented volumes compare with the first world coordinate of the centre.
                center[if self.split_vector.is_some() {
                    0
                } else {
                    self.split_axis
                }]
            }
        };
    }

    /// True if `q` lies on the far side of the split plane.
    #[must_use]
    pub fn apply(&self, q: &Vec3s) -> bool {
        match &self.split_vector {
            Some(v) => v.dot(q) > self.split_value,
            None => q[self.split_axis] > self.split_value,
        }
    }

    /// The triangles, if the model is a mesh.
    fn triangles(&self) -> Option<&'a [Triangle]> {
        match self.model_type {
            BvhModelType::Triangles => self.tri_indices,
            _ => None,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "primitive counts are far below 2^52"
    )]
    fn mean(&self, ids: &[usize]) -> f64 {
        let vs = self.vertices;
        let n = ids.len() as f64;
        match (self.split_vector, self.triangles(), self.model_type) {
            (Some(sv), Some(ts), _) => {
                let mut c = Vec3s::zeros();
                for &i in ids {
                    let t = ts[i];
                    c += vs[t[0]] + vs[t[1]] + vs[t[2]];
                }
                c.dot(&sv) / (3 * ids.len()) as f64
            }
            (Some(sv), None, BvhModelType::PointCloud) => {
                ids.iter().fold(0.0, |sum, &i| sum + vs[i].dot(&sv)) / n
            }
            (None, Some(ts), _) => {
                let a = self.split_axis;
                let mut sum = 0.0;
                for &i in ids {
                    let t = ts[i];
                    sum += vs[t[0]][a] + vs[t[1]][a] + vs[t[2]][a];
                }
                sum / 3.0 / n
            }
            (None, None, BvhModelType::PointCloud) => {
                let a = self.split_axis;
                ids.iter().fold(0.0, |sum, &i| sum + vs[i][a]) / n
            }
            _ => 0.0 / n,
        }
    }

    fn median(&self, ids: &[usize]) -> f64 {
        let vs = self.vertices;
        let a = self.split_axis;
        let mut proj: Vec<f64> = match (self.split_vector, self.triangles(), self.model_type) {
            (Some(sv), Some(ts), _) => ids
                .iter()
                .map(|&i| {
                    let t = ts[i];
                    let (p1, p2, p3) = (vs[t[0]], vs[t[1]], vs[t[2]]);
                    let centroid3 = Vec3s::new(
                        p1[0] + p2[0] + p3[0],
                        p1[1] + p2[1] + p3[1],
                        p1[2] + p2[2] + p3[2],
                    );
                    centroid3.dot(&sv) / 3.0
                })
                .collect(),
            (Some(sv), None, BvhModelType::PointCloud) => {
                ids.iter().map(|&i| vs[i].dot(&sv)).collect()
            }
            (None, Some(ts), _) => ids
                .iter()
                .map(|&i| {
                    let t = ts[i];
                    (vs[t[0]][a] + vs[t[1]][a] + vs[t[2]][a]) / 3.0
                })
                .collect(),
            (None, None, BvhModelType::PointCloud) => ids.iter().map(|&i| vs[i][a]).collect(),
            _ => vec![0.0; ids.len()],
        };
        proj.sort_by(f64::total_cmp);
        let n = proj.len();
        if n % 2 == 1 {
            proj[(n - 1) / 2]
        } else {
            f64::midpoint(proj[n / 2], proj[n / 2 - 1])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bv::aabb::Aabb;
    use crate::bv::obb::Obb;
    use crate::bvh::bv_fitter::Fit;

    fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    fn points() -> Vec<Vec3s> {
        vec![
            v(0.0, 0.0, 0.0),
            v(1.0, 0.1, 0.0),
            v(2.0, 0.0, 0.1),
            v(6.0, 0.2, 0.0),
        ]
    }

    #[test]
    fn axis_aligned_split_values() {
        let ps = points();
        let ids = [0, 1, 2, 3];
        let bv = Aabb::fit(&ps);
        let rule = |method| {
            let mut s = BvSplitter::new(method, &ps, None, BvhModelType::PointCloud);
            s.compute_rule(&bv, &ids);
            s
        };
        let mean = rule(SplitMethodType::Mean);
        assert_eq!(mean.split_value, 2.25);
        assert!(mean.apply(&v(2.5, 0.0, 0.0)) && !mean.apply(&v(2.0, 9.0, 9.0)));
        assert_eq!(rule(SplitMethodType::Median).split_value, 1.5);
        assert_eq!(rule(SplitMethodType::BvCenter).split_value, 3.0);
    }

    #[test]
    fn oriented_split_of_triangles() {
        let ps = points();
        let ts = [
            Triangle::new(0, 1, 2),
            Triangle::new(1, 2, 3),
            Triangle::new(0, 1, 3),
        ];
        let ids = [0, 1, 2];
        let bv = Obb::fit(&ps);
        let mut s = BvSplitter::new(
            SplitMethodType::Median,
            &ps,
            Some(&ts),
            BvhModelType::Triangles,
        );
        s.compute_rule(&bv, &ids);
        let axis = bv.axes.column(0).into_owned();
        let centroid = |t: &Triangle| (ps[t[0]] + ps[t[1]] + ps[t[2]]) / 3.0;
        let proj: Vec<f64> = ts.iter().map(|t| centroid(t).dot(&axis)).collect();
        let mut sorted = proj.clone();
        sorted.sort_by(f64::total_cmp);
        assert!((s.split_value - sorted[1]).abs() < 1e-12);
        assert_eq!(s.split_vector, Some(axis));
    }
}
