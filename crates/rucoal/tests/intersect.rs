//! Triangle distance against reference values from `data/gen_intersect.py`.

use rucoal::math::{Matrix3s, Transform3s, Vec3s};
use rucoal::narrowphase::intersect::{sqr_tri_distance, sqr_tri_distance_rt, sqr_tri_distance_tf};

const TOL_M: f64 = 1e-12;

struct Case {
    s: [Vec3s; 3],
    t: [Vec3s; 3],
    r: Matrix3s,
    tl: Vec3s,
    distance: f64,
    p: Vec3s,
    q: Vec3s,
}

fn cases() -> Vec<Case> {
    include_str!("data/tri_distance.txt")
        .lines()
        .map(|line| {
            let x: Vec<f64> = line
                .split_whitespace()
                .map(|v| v.parse().unwrap_or(f64::NAN))
                .collect();
            assert!(
                x.len() == 37 && x.iter().all(|v| v.is_finite()),
                "bad line: {line}"
            );
            let v = |i: usize| Vec3s::new(x[i], x[i + 1], x[i + 2]);
            Case {
                s: [v(0), v(3), v(6)],
                t: [v(9), v(12), v(15)],
                r: Matrix3s::from_row_slice(&x[18..27]),
                tl: v(27),
                distance: x[30],
                p: v(31),
                q: v(34),
            }
        })
        .collect()
}

fn assert_close(a: &Vec3s, b: &Vec3s, line: usize) {
    assert!((a - b).norm() < TOL_M, "line {line}: {a} vs {b}");
}

#[test]
fn matches_reference() {
    let cases = cases();
    assert_eq!(cases.len(), 212);
    for (k, c) in cases.iter().enumerate() {
        let line = k + 1;
        let tf = Transform3s::new(c.r, c.tl);
        let t_world = c.t.map(|v| tf.transform(&v));
        let (d2, p, q) = sqr_tri_distance_rt(&c.s, &c.t, &c.r, &c.tl);
        assert!(
            (d2.sqrt() - c.distance).abs() < TOL_M,
            "line {line}: {d2} vs {}",
            c.distance
        );
        assert_close(&p, &c.p, line);
        assert_close(&q, &c.q, line);
        for (d2_other, p_other, q_other) in [
            sqr_tri_distance_tf(&c.s, &c.t, &tf),
            sqr_tri_distance(&c.s, &t_world),
        ] {
            assert!((d2_other - d2).abs() < TOL_M, "line {line}");
            assert_close(&p_other, &p, line);
            assert_close(&q_other, &q, line);
        }
    }
}
