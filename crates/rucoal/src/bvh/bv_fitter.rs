//! Fitting bounding volumes to points and to the primitives of a BVH model.

use super::bvh_internal::BvhModelType;
use super::bvh_utility::{
    circum_circle_computation, get_covariance, get_extent_and_center,
    get_radius_and_origin_and_rectangle_size, maximum_distance,
};
use crate::bv::aabb::Aabb;
use crate::bv::kdop::Kdop;
use crate::bv::kios::Kios;
use crate::bv::obb::Obb;
use crate::bv::obbrss::Obbrss;
use crate::bv::rss::Rss;
use crate::math::tools::{eigen, eigen_n, generate_coordinate_system};
use crate::math::{Matrix3s, Triangle, Vec3s};

/// Ratio of the largest to a smaller box extent above which a sphere volume uses 3 or 5
/// spheres.
const KIOS_RATIO: f64 = 1.5;
/// 1 / sin(30 deg).
const INV_SIN_A: f64 = 2.0;
/// cos(30 deg).
fn cos_a() -> f64 {
    3f64.sqrt() / 2.0
}

/// `v` scaled to unit length, unchanged if it is zero.
fn normalized(v: &Vec3s) -> Vec3s {
    let n = v.norm_squared();
    if n > 0.0 { v / n.sqrt() } else { *v }
}

/// Axes from row-wise eigenvectors `e` and eigenvalues `s`: the eigenvectors of the largest
/// and the middle eigenvalue, and their cross product.
#[must_use]
pub fn axis_from_eigen(e: &[Vec3s; 3], s: &[f64; 3]) -> Matrix3s {
    let (min, max) = if s[0] > s[1] { (1, 0) } else { (0, 1) };
    let (max, mid) = if s[2] < s[min] {
        (max, min)
    } else if s[2] > s[max] {
        (2, max)
    } else {
        (max, 2)
    };
    Matrix3s::new(
        e[0][max],
        e[0][mid],
        e[1][max] * e[2][mid] - e[1][mid] * e[2][max],
        e[1][max],
        e[1][mid],
        e[0][mid] * e[2][max] - e[0][max] * e[2][mid],
        e[2][max],
        e[2][mid],
        e[0][max] * e[1][mid] - e[0][mid] * e[1][max],
    )
}

/// Principal axes of a covariance matrix: [`axis_from_eigen`] of its eigen decomposition,
/// with zero eigenvalues and eigenvectors if the decomposition does not converge.
#[must_use]
pub fn principal_axes(m: &Matrix3s) -> Matrix3s {
    let (s, e) = eigen(m).unwrap_or_default();
    axis_from_eigen(&e, &s)
}

/// [`principal_axes`] of the covariances of several point sets, decomposed together.
fn covariance_axes<const K: usize>(points: [Points<'_>; K]) -> [Matrix3s; K] {
    let ms = points.map(|p| get_covariance(p.ps, p.ps2, p.ts, p.indices));
    eigen_n(ms.each_ref()).map(|e| {
        let (s, e) = e.unwrap_or_default();
        axis_from_eigen(&e, &s)
    })
}

/// Volumes around two primitive sets of `fitter`, fitted with `with_axes` to the principal
/// axes of each, which are computed together.
fn fit_pair<BV>(
    fitter: &BvFitter<'_>,
    primitive_indices: [&[usize]; 2],
    with_axes: fn(Points<'_>, Matrix3s) -> BV,
) -> [BV; 2] {
    let points = primitive_indices.map(|ids| fitter.points(ids));
    let [a0, a1] = covariance_axes(points);
    [with_axes(points[0], a0), with_axes(points[1], a1)]
}

/// Points of a fit: vertices, optional previous vertices, optional triangles and optional
/// primitive indices, as the functions of [`super::bvh_utility`] take them.
#[derive(Clone, Copy)]
struct Points<'a> {
    ps: &'a [Vec3s],
    ps2: Option<&'a [Vec3s]>,
    ts: Option<&'a [Triangle]>,
    indices: Option<&'a [usize]>,
}

impl<'a> Points<'a> {
    const fn plain(ps: &'a [Vec3s]) -> Self {
        Self {
            ps,
            ps2: None,
            ts: None,
            indices: None,
        }
    }

    fn covariance_axes(self) -> Matrix3s {
        principal_axes(&get_covariance(self.ps, self.ps2, self.ts, self.indices))
    }

    fn extent_and_center(self, axes: &Matrix3s) -> (Vec3s, Vec3s) {
        get_extent_and_center(self.ps, self.ps2, self.ts, self.indices, axes)
    }

    fn rectangle(self, axes: &Matrix3s) -> (Vec3s, [f64; 2], f64) {
        get_radius_and_origin_and_rectangle_size(self.ps, self.ps2, self.ts, self.indices, axes)
    }

    fn maximum_distance(self, query: &Vec3s) -> f64 {
        maximum_distance(self.ps, self.ps2, self.ts, self.indices, query)
    }
}

/// Source of the primitives a BVH model fits its bounding volumes to.
#[derive(Clone, Copy, Debug)]
pub struct BvFitter<'a> {
    /// Vertices.
    pub vertices: &'a [Vec3s],
    /// Vertices of the previous frame, fitted too if given.
    pub prev_vertices: Option<&'a [Vec3s]>,
    /// Triangles indexing the vertices.
    pub tri_indices: Option<&'a [Triangle]>,
    /// Whether the primitives are triangles or vertices.
    pub model_type: BvhModelType,
}

impl<'a> BvFitter<'a> {
    /// Volume around the primitives `primitive_indices`: triangles of a mesh, vertices of a
    /// point cloud.
    #[must_use]
    pub fn fit<BV: Fit>(&self, primitive_indices: &[usize]) -> BV {
        BV::fit_primitives(self, primitive_indices)
    }

    fn points<'b>(&self, indices: &'b [usize]) -> Points<'b>
    where
        'a: 'b,
    {
        Points {
            ps: self.vertices,
            ps2: self.prev_vertices,
            ts: self.tri_indices,
            indices: Some(indices),
        }
    }

    /// Calls `f` on every vertex of the primitives, then the same vertices of the previous
    /// frame, primitive by primitive.
    fn for_each_vertex(&self, primitive_indices: &[usize], mut f: impl FnMut(&Vec3s)) {
        let frames = std::iter::once(self.vertices).chain(self.prev_vertices);
        match (self.model_type, self.tri_indices) {
            (BvhModelType::Triangles, Some(ts)) => {
                for &i in primitive_indices {
                    let t = ts[i];
                    for frame in frames.clone() {
                        f(&frame[t[0]]);
                        f(&frame[t[1]]);
                        f(&frame[t[2]]);
                    }
                }
            }
            (BvhModelType::PointCloud, _) => {
                for &i in primitive_indices {
                    for frame in frames.clone() {
                        f(&frame[i]);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Fitting of a bounding volume type.
pub trait Fit: Sized {
    /// Volume around the points `ps`.
    #[must_use]
    fn fit(ps: &[Vec3s]) -> Self;

    /// Volume around the primitives `primitive_indices` of `fitter`.
    #[must_use]
    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self;

    /// Volumes around two primitive sets of `fitter`, each as [`Fit::fit_primitives`].
    #[must_use]
    fn fit_primitives_pair(fitter: &BvFitter<'_>, primitive_indices: [&[usize]; 2]) -> [Self; 2] {
        primitive_indices.map(|ids| Self::fit_primitives(fitter, ids))
    }
}

impl Fit for Aabb {
    /// Box of the points; the empty box without points.
    fn fit(ps: &[Vec3s]) -> Self {
        let Some((first, rest)) = ps.split_first() else {
            return Self::default();
        };
        let mut bv = Self::from_point(*first);
        for p in rest {
            bv += *p;
        }
        bv
    }

    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self {
        let Some(&first) = primitive_indices.first() else {
            return Self::default();
        };
        let start = match (fitter.model_type, fitter.tri_indices) {
            (BvhModelType::Triangles, Some(ts)) => fitter.vertices[ts[first][0]],
            (BvhModelType::PointCloud, _) => fitter.vertices[first],
            _ => return Self::default(),
        };
        let mut bv = Self::from_point(start);
        fitter.for_each_vertex(primitive_indices, |p| bv += *p);
        bv
    }
}

impl<const N: usize> Fit for Kdop<N> {
    fn fit(ps: &[Vec3s]) -> Self {
        let mut bv = Self::default();
        for p in ps {
            bv += *p;
        }
        bv
    }

    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self {
        let mut bv = Self::default();
        fitter.for_each_vertex(primitive_indices, |p| bv += *p);
        bv
    }
}

/// Unit axes of a segment: the first along `p1 - p2`, of length `|p1 - p2|`.
fn segment_axes(p1: &Vec3s, p2: &Vec3s) -> (Matrix3s, f64) {
    let p1p2 = p1 - p2;
    let len = p1p2.norm();
    let axis0 = normalized(&p1p2);
    let (u, v) = generate_coordinate_system(&axis0);
    (Matrix3s::from_columns(&[axis0, u, v]), len)
}

/// Axes of a triangle: the first along its longest edge, the third along its normal.
fn triangle_axes(ps: &[Vec3s]) -> Matrix3s {
    let e = [ps[0] - ps[1], ps[1] - ps[2], ps[2] - ps[0]];
    let len = e.map(|e| e.norm_squared());
    let mut imax = 0;
    if len[1] > len[0] {
        imax = 1;
    }
    if len[2] > len[imax] {
        imax = 2;
    }
    let axis2 = normalized(&e[0].cross(&e[1]));
    let axis0 = normalized(&e[imax]);
    let axis1 = axis2.cross(&axis0);
    Matrix3s::from_columns(&[axis0, axis1, axis2])
}

fn obb_fit1(ps: &[Vec3s]) -> Obb {
    Obb {
        axes: Matrix3s::identity(),
        to: ps[0],
        extent: Vec3s::zeros(),
    }
}

fn obb_fit2(ps: &[Vec3s]) -> Obb {
    let (axes, len) = segment_axes(&ps[0], &ps[1]);
    Obb {
        axes,
        to: (ps[0] + ps[1]) / 2.0,
        extent: Vec3s::new(len * 0.5, 0.0, 0.0),
    }
}

fn obb_fit3(ps: &[Vec3s]) -> Obb {
    let axes = triangle_axes(ps);
    let (to, extent) = Points::plain(&ps[..3]).extent_and_center(&axes);
    Obb { axes, to, extent }
}

fn obb_fit_points(points: Points<'_>) -> Obb {
    obb_with_axes(points, points.covariance_axes())
}

fn obb_with_axes(points: Points<'_>, axes: Matrix3s) -> Obb {
    let (to, extent) = points.extent_and_center(&axes);
    Obb { axes, to, extent }
}

impl Fit for Obb {
    fn fit(ps: &[Vec3s]) -> Self {
        match ps.len() {
            1 => obb_fit1(ps),
            2 => obb_fit2(ps),
            3 => obb_fit3(ps),
            6 => obb_fit3(ps) + obb_fit3(&ps[3..]),
            _ => obb_fit_points(Points::plain(ps)),
        }
    }

    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self {
        obb_fit_points(fitter.points(primitive_indices))
    }

    fn fit_primitives_pair(fitter: &BvFitter<'_>, primitive_indices: [&[usize]; 2]) -> [Self; 2] {
        fit_pair(fitter, primitive_indices, obb_with_axes)
    }
}

fn rss_fit1(ps: &[Vec3s]) -> Rss {
    Rss {
        axes: Matrix3s::identity(),
        tr: ps[0],
        length: [0.0; 2],
        radius: 0.0,
    }
}

fn rss_fit2(ps: &[Vec3s]) -> Rss {
    let axis0 = ps[0] - ps[1];
    let len = axis0.norm();
    let axis0 = axis0 / len;
    let (u, v) = generate_coordinate_system(&axis0);
    Rss {
        axes: Matrix3s::from_columns(&[axis0, u, v]),
        tr: ps[1],
        length: [len, 0.0],
        radius: 0.0,
    }
}

fn rss_with_axes(points: Points<'_>, axes: Matrix3s) -> Rss {
    let (tr, length, radius) = points.rectangle(&axes);
    Rss {
        axes,
        tr,
        length,
        radius,
    }
}

impl Fit for Rss {
    fn fit(ps: &[Vec3s]) -> Self {
        match ps.len() {
            1 => rss_fit1(ps),
            2 => rss_fit2(ps),
            3 => rss_with_axes(Points::plain(&ps[..3]), triangle_axes(ps)),
            _ => {
                let points = Points::plain(ps);
                rss_with_axes(points, points.covariance_axes())
            }
        }
    }

    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self {
        let points = fitter.points(primitive_indices);
        rss_with_axes(points, points.covariance_axes())
    }

    fn fit_primitives_pair(fitter: &BvFitter<'_>, primitive_indices: [&[usize]; 2]) -> [Self; 2] {
        fit_pair(fitter, primitive_indices, rss_with_axes)
    }
}

fn obbrss_with_axes(points: Points<'_>, axes: Matrix3s) -> Obbrss {
    Obbrss {
        obb: obb_with_axes(points, axes),
        rss: rss_with_axes(points, axes),
    }
}

impl Fit for Obbrss {
    /// Unlike [`Obb::fit`], six points (a triangle in two frames) get the general fit.
    fn fit(ps: &[Vec3s]) -> Self {
        let obb = if ps.len() == 6 {
            obb_fit_points(Points::plain(ps))
        } else {
            Obb::fit(ps)
        };
        Self {
            obb,
            rss: Rss::fit(ps),
        }
    }

    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self {
        let points = fitter.points(primitive_indices);
        obbrss_with_axes(points, points.covariance_axes())
    }

    fn fit_primitives_pair(fitter: &BvFitter<'_>, primitive_indices: [&[usize]; 2]) -> [Self; 2] {
        fit_pair(fitter, primitive_indices, obbrss_with_axes)
    }
}

fn kios_fit1(ps: &[Vec3s]) -> Kios {
    let mut bv = Kios {
        num_spheres: 1,
        obb: obb_fit1(ps),
        ..Kios::default()
    };
    bv.spheres[0].o = ps[0];
    bv.spheres[0].r = 0.0;
    bv
}

fn kios_fit2(ps: &[Vec3s]) -> Kios {
    let (axes, len) = segment_axes(&ps[0], &ps[1]);
    let r0 = len * 0.5;
    let mut bv = Kios {
        num_spheres: 5,
        obb: Obb {
            axes,
            to: (ps[0] + ps[1]) * 0.5,
            extent: Vec3s::new(r0, 0.0, 0.0),
        },
        ..Kios::default()
    };
    bv.spheres[0].o = bv.obb.to;
    bv.spheres[0].r = r0;
    let r1 = r0 * INV_SIN_A;
    let r1_cos_a = r1 * cos_a();
    let delta = axes.column(1) * r1_cos_a;
    bv.spheres[1].o = bv.spheres[0].o - delta;
    bv.spheres[2].o = bv.spheres[0].o + delta;
    let delta = axes.column(2) * r1_cos_a;
    bv.spheres[3].o = bv.spheres[0].o - delta;
    bv.spheres[4].o = bv.spheres[0].o + delta;
    for s in &mut bv.spheres[1..] {
        s.r = r1;
    }
    bv
}

fn kios_fit3(ps: &[Vec3s]) -> Kios {
    let axes = triangle_axes(ps);
    let (to, extent) = Points::plain(&ps[..3]).extent_and_center(&axes);
    let mut bv = Kios {
        num_spheres: 3,
        obb: Obb { axes, to, extent },
        ..Kios::default()
    };
    let (center, r0) = circum_circle_computation(&ps[0], &ps[1], &ps[2]);
    bv.spheres[0].o = center;
    bv.spheres[0].r = r0;
    let r1 = r0 * INV_SIN_A;
    let delta = axes.column(2) * (r1 * cos_a());
    bv.spheres[1].r = r1;
    bv.spheres[1].o = center - delta;
    bv.spheres[2].r = r1;
    bv.spheres[2].o = center + delta;
    bv
}

/// Box along the principal axes, then 1, 3 or 5 spheres depending on its elongation.
fn kios_fit_points(points: Points<'_>) -> Kios {
    kios_with_axes(points, points.covariance_axes())
}

fn kios_with_axes(points: Points<'_>, axes: Matrix3s) -> Kios {
    let (center, extent) = points.extent_and_center(&axes);
    let mut bv = Kios {
        obb: Obb {
            axes,
            to: center,
            extent,
        },
        ..Kios::default()
    };
    let r0 = points.maximum_distance(&center);
    bv.num_spheres = if extent[0] > KIOS_RATIO * extent[2] {
        if extent[0] > KIOS_RATIO * extent[1] {
            5
        } else {
            3
        }
    } else {
        1
    };
    bv.spheres[0].o = center;
    bv.spheres[0].r = r0;
    if bv.num_spheres >= 3 {
        let r10 = (r0 * r0 - extent[2] * extent[2]).sqrt() * INV_SIN_A;
        let delta = axes.column(2) * (r10 * cos_a() - extent[2]);
        bv.spheres[1].o = center - delta;
        bv.spheres[2].o = center + delta;
        let r11 = points.maximum_distance(&bv.spheres[1].o);
        let r12 = points.maximum_distance(&bv.spheres[2].o);
        bv.spheres[1].o += axes.column(2) * (-r10 + r11);
        bv.spheres[2].o += axes.column(2) * (r10 - r12);
        bv.spheres[1].r = r10;
        bv.spheres[2].r = r10;
    }
    if bv.num_spheres >= 5 {
        let r10 = bv.spheres[1].r;
        let delta = axes.column(1)
            * ((r10 * r10 - extent[0] * extent[0] - extent[2] * extent[2]).sqrt() - extent[1]);
        bv.spheres[3].o = bv.spheres[0].o - delta;
        bv.spheres[4].o = bv.spheres[0].o + delta;
        let r21 = points.maximum_distance(&bv.spheres[3].o);
        let r22 = points.maximum_distance(&bv.spheres[4].o);
        bv.spheres[3].o += axes.column(1) * (-r10 + r21);
        bv.spheres[4].o += axes.column(1) * (r10 - r22);
        bv.spheres[3].r = r10;
        bv.spheres[4].r = r10;
    }
    bv
}

impl Fit for Kios {
    fn fit(ps: &[Vec3s]) -> Self {
        match ps.len() {
            1 => kios_fit1(ps),
            2 => kios_fit2(ps),
            3 => kios_fit3(ps),
            _ => kios_fit_points(Points::plain(ps)),
        }
    }

    fn fit_primitives(fitter: &BvFitter<'_>, primitive_indices: &[usize]) -> Self {
        kios_fit_points(fitter.points(primitive_indices))
    }

    fn fit_primitives_pair(fitter: &BvFitter<'_>, primitive_indices: [&[usize]; 2]) -> [Self; 2] {
        fit_pair(fitter, primitive_indices, kios_with_axes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    fn cloud() -> Vec<Vec3s> {
        vec![
            v(0.1, 0.0, 0.2),
            v(1.0, 0.2, -0.1),
            v(2.1, 0.4, 0.0),
            v(0.3, 0.9, 0.3),
            v(1.5, -0.4, 0.1),
            v(0.7, 0.1, -0.3),
            v(1.9, 0.6, 0.25),
        ]
    }

    #[test]
    fn axis_from_eigen_orders_by_eigenvalue() {
        let e = [v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0)];
        let axes = axis_from_eigen(&e, &[1.0, 3.0, 2.0]);
        assert_eq!(axes.column(0), v(0.0, 1.0, 0.0));
        assert_eq!(axes.column(1), v(0.0, 0.0, 1.0));
        assert_eq!(axes.column(2), v(1.0, 0.0, 0.0));
    }

    #[test]
    fn every_fit_contains_its_points() {
        let ps = cloud();
        for n in 1..=ps.len() {
            let ps = &ps[..n];
            let obb = Obb::fit(ps);
            let rss = Rss::fit(ps);
            let kios = Kios::fit(ps);
            let aabb = Aabb::fit(ps);
            for p in ps {
                let local = obb.axes.transpose() * (p - obb.to);
                assert!(
                    (0..3).all(|i| local[i].abs() <= obb.extent[i] + 1e-12),
                    "obb {n}"
                );
                assert!(rss_contains(&rss, p), "rss {n}");
                for s in &kios.spheres[..kios.num_spheres] {
                    assert!((p - s.o).norm() <= s.r + 1e-12, "kios {n}");
                }
                assert!(aabb.contain(p));
            }
        }
        assert_eq!(Aabb::fit(&[]), Aabb::default());
    }

    fn rss_contains(rss: &Rss, p: &Vec3s) -> bool {
        let local = rss.axes.transpose() * (p - rss.tr);
        let q = v(
            local[0].clamp(0.0, rss.length[0]),
            local[1].clamp(0.0, rss.length[1]),
            0.0,
        );
        (local - q).norm() <= rss.radius + 1e-12
    }

    #[test]
    fn fitter_matches_point_fit_of_a_point_cloud() {
        let ps = cloud();
        let fitter = BvFitter {
            vertices: &ps,
            prev_vertices: None,
            tri_indices: None,
            model_type: BvhModelType::PointCloud,
        };
        let ids: Vec<usize> = (0..ps.len()).collect();
        assert_eq!(fitter.fit::<Obb>(&ids), Obb::fit(&ps));
        assert_eq!(fitter.fit::<Rss>(&ids), Rss::fit(&ps));
        assert_eq!(fitter.fit::<Kios>(&ids), Kios::fit(&ps));
        assert_eq!(fitter.fit::<Aabb>(&ids), Aabb::fit(&ps));
        assert_eq!(fitter.fit::<Kdop<16>>(&ids), Kdop::<16>::fit(&ps));
        let obbrss = fitter.fit::<Obbrss>(&ids);
        assert_eq!((obbrss.obb, obbrss.rss), (Obb::fit(&ps), Rss::fit(&ps)));
    }

    fn check_pair_fit<BV: Fit + PartialEq + std::fmt::Debug>(
        fitter: &BvFitter<'_>,
        pair: [&[usize]; 2],
    ) {
        assert_eq!(
            BV::fit_primitives_pair(fitter, pair),
            pair.map(|ids| fitter.fit::<BV>(ids))
        );
    }

    #[test]
    fn pair_fit_equals_separate_fits() {
        let ps = cloud();
        let fitter = BvFitter {
            vertices: &ps,
            prev_vertices: None,
            tri_indices: None,
            model_type: BvhModelType::PointCloud,
        };
        let ids: Vec<usize> = (0..ps.len()).collect();
        let pair = [&ids[..3], &ids[3..]];
        check_pair_fit::<Obb>(&fitter, pair);
        check_pair_fit::<Rss>(&fitter, pair);
        check_pair_fit::<Obbrss>(&fitter, pair);
        check_pair_fit::<Kios>(&fitter, pair);
        check_pair_fit::<Aabb>(&fitter, pair);
    }
}
