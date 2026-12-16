//! Timings of representative queries, without a benchmark framework.
//!
//! Prints one tab-separated line per case: name, then the median, 25th and 75th percentile
//! time per call in nanoseconds. `bench/compare.py` builds the same scenes through the
//! Python API, so the case names match its table. An argument filters cases by substring.

use std::error::Error;
use std::hint::black_box;
use std::io::Write;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rucoal::broadphase::{
    BroadPhaseCollisionManager, BroadPhaseObject, CollisionCallBackCollect,
    DynamicAABBTreeCollisionManager,
};
use rucoal::bv::aabb::Aabb;
use rucoal::bv::obb::Obb;
use rucoal::bv::obbrss::Obbrss;
use rucoal::bvh::{Bv, BvhModel};
use rucoal::collision::{
    CollisionGeometryRef, CollisionRequest, CollisionRequestFlag, CollisionResult,
    ContactPatchRequest, ContactPatchResult, DistanceRequest, DistanceResult, collide,
    compute_contact_patch, distance,
};
use rucoal::hfield::{HeightField, HeightFieldBv};
use rucoal::math::{Matrix3s, MatrixXs, Transform3s, Triangle, Vec3s};
use rucoal::shape::convex::Convex;
use rucoal::shape::{Box, Capsule, Cone, Cylinder, Ellipsoid, Sphere};

type Res<T = ()> = Result<T, std::boxed::Box<dyn Error>>;

const SAMPLES: usize = 21;
const SAMPLE_TIME: Duration = Duration::from_millis(10);
/// Centre distance at which every shape pair overlaps, and at which none does.
const OVERLAP_M: f64 = 0.4;
const APART_M: f64 = 1.2;

struct Bench {
    filter: Option<String>,
    out: std::io::StdoutLock<'static>,
}

impl Bench {
    /// Times `f` and prints its median and quartiles per call.
    fn run(&mut self, name: &str, mut f: impl FnMut() -> Res) -> Res {
        if self
            .filter
            .as_ref()
            .is_some_and(|s| !name.contains(s.as_str()))
        {
            return Ok(());
        }
        let mut iters = 1_u32;
        loop {
            let start = Instant::now();
            for _ in 0..iters {
                f()?;
            }
            if start.elapsed() >= SAMPLE_TIME {
                break;
            }
            iters *= 2;
        }
        let mut ns = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let start = Instant::now();
            for _ in 0..iters {
                f()?;
            }
            ns.push(start.elapsed().as_secs_f64() * 1e9 / f64::from(iters));
        }
        ns.sort_by(f64::total_cmp);
        let q = |p: usize| ns[(SAMPLES - 1) * p / 100];
        writeln!(self.out, "{name}\t{:.1}\t{:.1}\t{:.1}", q(50), q(25), q(75))?;
        Ok(())
    }
}

/// Rotation by `angle` about `axis`.
fn rot(axis: [f64; 3], angle: f64) -> Matrix3s {
    let k = Vec3s::from(axis).normalize();
    let c = k.cross_matrix();
    Matrix3s::identity() + c * angle.sin() + c * c * (1.0 - angle.cos())
}

/// Poses of the two operands, the second `d` metres away from the first.
fn poses(d: f64) -> (Transform3s, Transform3s) {
    let dir = Vec3s::new(1.0, 0.3, 0.2).normalize();
    (
        Transform3s::new(rot([-1.0, 1.0, 0.5], 0.4), Vec3s::zeros()),
        Transform3s::new(rot([1.0, 2.0, 3.0], 0.7), dir * d),
    )
}

struct Shapes {
    sphere: Sphere,
    r#box: Box,
    capsule: Capsule,
    cylinder: Cylinder,
    cone: Cone,
    ellipsoid: Ellipsoid,
    convex: Convex<Triangle>,
}

impl Shapes {
    fn new() -> Res<Self> {
        let points = [
            [0.3, 0.0, 0.0],
            [-0.3, 0.0, 0.0],
            [0.0, 0.25, 0.0],
            [0.0, -0.25, 0.0],
            [0.0, 0.0, 0.4],
            [0.0, 0.0, -0.35],
        ]
        .map(Vec3s::from);
        let tris = [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ]
        .map(|[a, b, c]| Triangle::new(a, b, c));
        Ok(Self {
            sphere: Sphere::new(0.4),
            r#box: Box::new(0.6, 0.4, 0.8),
            capsule: Capsule::new(0.25, 0.7),
            cylinder: Cylinder::new(0.3, 0.6),
            cone: Cone::new(0.35, 0.7),
            ellipsoid: Ellipsoid::new(0.3, 0.45, 0.2),
            convex: Convex::new(Arc::new(points.to_vec()), Arc::new(tris.to_vec()))?,
        })
    }

    fn get(&self, name: &str) -> CollisionGeometryRef<'_> {
        match name {
            "sphere" => (&self.sphere).into(),
            "box" => (&self.r#box).into(),
            "capsule" => (&self.capsule).into(),
            "cylinder" => (&self.cylinder).into(),
            "cone" => (&self.cone).into(),
            "ellipsoid" => (&self.ellipsoid).into(),
            _ => (&self.convex.base).into(),
        }
    }
}

/// Shape pairs: every shape with itself, plus mixed pairs that go through GJK and EPA.
const SHAPE_PAIRS: [(&str, &str); 11] = [
    ("sphere", "sphere"),
    ("box", "box"),
    ("capsule", "capsule"),
    ("cylinder", "cylinder"),
    ("cone", "cone"),
    ("ellipsoid", "ellipsoid"),
    ("convex", "convex"),
    ("box", "capsule"),
    ("box", "cone"),
    ("cylinder", "cone"),
    ("convex", "ellipsoid"),
];

/// Torus around z: `rings` x `sides` quads split into triangles.
fn torus(rings: u32, sides: u32) -> (Vec<Vec3s>, Vec<Triangle>) {
    let (major, minor) = (0.35, 0.1);
    let mut verts = Vec::new();
    for i in 0..rings {
        for j in 0..sides {
            let u = f64::from(i) * std::f64::consts::TAU / f64::from(rings);
            let w = f64::from(j) * std::f64::consts::TAU / f64::from(sides);
            let ring = major + minor * w.cos();
            verts.push(Vec3s::new(ring * u.cos(), ring * u.sin(), minor * w.sin()));
        }
    }
    let idx = |i: u32, j: u32| ((i % rings) * sides + j % sides) as usize;
    let mut tris = Vec::new();
    for i in 0..rings {
        for j in 0..sides {
            let quad = [idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)];
            tris.push(Triangle::new(quad[0], quad[1], quad[2]));
            tris.push(Triangle::new(quad[0], quad[2], quad[3]));
        }
    }
    (verts, tris)
}

fn bvh<BV: Bv>(verts: &[Vec3s], tris: &[Triangle]) -> Res<BvhModel<BV>> {
    let mut m = BvhModel::<BV>::new();
    m.begin_model(tris.len(), verts.len())?;
    m.base.add_vertices(verts)?;
    m.base.add_triangles(tris)?;
    m.end_model()?;
    Ok(m)
}

fn hfield<BV: HeightFieldBv>() -> Res<HeightField<BV>> {
    let heights = MatrixXs::from_fn(64, 64, |i, j| {
        #[expect(clippy::cast_precision_loss, reason = "grid indices below 64")]
        let (i, j) = (i as f64, j as f64);
        0.1 + 0.05 * (0.3 * i).sin() * (0.2 * j).cos()
    });
    Ok(HeightField::new(2.0, 2.0, &heights, 0.0)?)
}

/// Broad phase handle of a sphere's world box, compared by identity.
#[derive(Clone, Debug)]
struct Ball(Rc<Aabb>);

impl PartialEq for Ball {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Ball {}

impl std::hash::Hash for Ball {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Rc::as_ptr(&self.0).hash(state);
    }
}

impl BroadPhaseObject for Ball {
    type BV = Aabb;

    fn aabb(&self) -> Aabb {
        *self.0
    }
}

fn ball(c: Vec3s, r: f64) -> Ball {
    Ball(Rc::new(Aabb::from_points(
        &c.add_scalar(-r),
        &c.add_scalar(r),
    )))
}

/// `n` spheres spread over a 4 m cube by low-discrepancy sequences.
fn balls(n: u32) -> Vec<Ball> {
    let frac = |x: f64| x - x.floor();
    (0..n)
        .map(|i| {
            let i = f64::from(i);
            let c = Vec3s::new(
                frac(i * 0.754_877_666_2),
                frac(i * 0.569_840_291_0),
                frac(i * 0.414_213_562_4),
            ) * 4.0
                - Vec3s::repeat(2.0);
            ball(c, 0.05 + 0.1 * frac(i * 0.618_033_988_7))
        })
        .collect()
}

fn collide_req(max_contacts: usize) -> CollisionRequest {
    CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, max_contacts)
}

fn shape_cases(b: &mut Bench, shapes: &Shapes) -> Res {
    let (near1, near2) = poses(OVERLAP_M);
    let (far1, far2) = poses(APART_M);
    for (n1, n2) in SHAPE_PAIRS {
        let (g1, g2) = (shapes.get(n1), shapes.get(n2));
        b.run(&format!("shape/collide/{n1}-{n2}"), || {
            let mut res = CollisionResult::default();
            black_box(collide(
                g1,
                &near1,
                g2,
                &near2,
                &mut collide_req(1),
                &mut res,
            )?);
            Ok(())
        })?;
        b.run(&format!("shape/distance/{n1}-{n2}"), || {
            let mut res = DistanceResult::default();
            let mut req = DistanceRequest::default();
            black_box(distance(g1, &far1, g2, &far2, &mut req, &mut res)?);
            Ok(())
        })?;
    }
    Ok(())
}

fn mesh_cases(b: &mut Bench, shapes: &Shapes) -> Res {
    let (near1, near2) = poses(OVERLAP_M);
    let (far1, far2) = poses(APART_M);
    let (verts, tris) = torus(48, 24);
    let obbrss = bvh::<Obbrss>(&verts, &tris)?;
    let obb = bvh::<Obb>(&verts, &tris)?;
    let aabb = bvh::<Aabb>(&verts, &tris)?;
    let meshes: [(&str, CollisionGeometryRef<'_>); 3] = [
        ("obbrss", (&obbrss).into()),
        ("obb", (&obb).into()),
        ("aabb", (&aabb).into()),
    ];
    for (bv, mesh) in meshes {
        for shape in ["sphere", "box", "capsule"] {
            let g = shapes.get(shape);
            b.run(&format!("mesh_shape/{bv}/collide/torus-{shape}"), || {
                let mut res = CollisionResult::default();
                black_box(collide(
                    mesh,
                    &near1,
                    g,
                    &near2,
                    &mut collide_req(1),
                    &mut res,
                )?);
                Ok(())
            })?;
            if bv == "obbrss" {
                b.run(&format!("mesh_shape/{bv}/distance/torus-{shape}"), || {
                    let mut res = DistanceResult::default();
                    let mut req = DistanceRequest::default();
                    black_box(distance(mesh, &far1, g, &far2, &mut req, &mut res)?);
                    Ok(())
                })?;
            }
        }
        for max_contacts in [1, 1000] {
            b.run(
                &format!("mesh_mesh/{bv}/collide{max_contacts}/torus-torus"),
                || {
                    let mut res = CollisionResult::default();
                    let mut req = collide_req(max_contacts);
                    black_box(collide(mesh, &near1, mesh, &near2, &mut req, &mut res)?);
                    Ok(())
                },
            )?;
        }
    }
    b.run("mesh_mesh/obbrss/distance/torus-torus", || {
        let mut res = DistanceResult::default();
        let mut req = DistanceRequest::default();
        black_box(distance(
            &obbrss, &far1, &obbrss, &far2, &mut req, &mut res,
        )?);
        Ok(())
    })?;
    b.run("bvh_build/obbrss/torus", || {
        black_box(bvh::<Obbrss>(&verts, &tris)?);
        Ok(())
    })?;
    b.run("bvh_build/obb/torus", || {
        black_box(bvh::<Obb>(&verts, &tris)?);
        Ok(())
    })?;
    b.run("bvh_build/aabb/torus", || {
        black_box(bvh::<Aabb>(&verts, &tris)?);
        Ok(())
    })
}

fn hfield_cases(b: &mut Bench, shapes: &Shapes) -> Res {
    let hf_obbrss = hfield::<Obbrss>()?;
    let hf_aabb = hfield::<Aabb>()?;
    let fields: [(&str, CollisionGeometryRef<'_>); 2] =
        [("obbrss", (&hf_obbrss).into()), ("aabb", (&hf_aabb).into())];
    let on_field = Transform3s::new(*poses(0.0).1.rotation(), Vec3s::new(0.1, 0.2, 0.2));
    let id = Transform3s::identity();
    for (bv, field) in fields {
        for shape in ["sphere", "box", "convex"] {
            let g = shapes.get(shape);
            b.run(&format!("hfield/{bv}/collide/{shape}"), || {
                let mut res = CollisionResult::default();
                black_box(collide(
                    field,
                    &id,
                    g,
                    &on_field,
                    &mut collide_req(1),
                    &mut res,
                )?);
                Ok(())
            })?;
        }
    }
    Ok(())
}

fn contact_patch_cases(b: &mut Bench, shapes: &Shapes) -> Res {
    let twist = rot([0.0, 0.0, 1.0], 0.3);
    let base = Transform3s::identity();
    let g1 = shapes.get("box");
    // The second shape rests on the box top, 1 cm deep.
    let cases = [
        ("box-box", Vec3s::new(0.05, 0.02, 0.79), shapes.get("box")),
        (
            "box-cylinder",
            Vec3s::new(0.05, 0.02, 0.69),
            shapes.get("cylinder"),
        ),
    ];
    for (name, t, g2) in cases {
        let top = Transform3s::new(twist, t);
        let mut cres = CollisionResult::default();
        collide(g1, &base, g2, &top, &mut collide_req(1), &mut cres)?;
        let request = ContactPatchRequest::new(1, 12, 1e-3);
        b.run(&format!("contact_patch/{name}"), || {
            let mut patches = ContactPatchResult::new(&request);
            compute_contact_patch(g1, &base, g2, &top, &cres, &request, &mut patches)?;
            black_box(patches);
            Ok(())
        })?;
    }
    Ok(())
}

fn broadphase_cases(b: &mut Bench) -> Res {
    let objects = balls(1000);
    let mut manager = DynamicAABBTreeCollisionManager::new();
    manager.register_objects(&objects);
    manager.setup();
    let mut collect = CollisionCallBackCollect::new(100_000);
    b.run("broadphase/collide/1000", || {
        manager.collide(&mut collect);
        black_box(collect.num_collision_pairs());
        Ok(())
    })?;
    let probe = ball(Vec3s::zeros(), 0.5);
    b.run("broadphase/collide_object/1000", || {
        manager.collide_object(&probe, &mut collect);
        black_box(collect.num_collision_pairs());
        Ok(())
    })?;
    b.run("broadphase/update/1000", || Ok(manager.update()?))?;
    b.run("broadphase/setup/1000", || {
        let mut m = DynamicAABBTreeCollisionManager::new();
        m.register_objects(&objects);
        m.setup();
        black_box(m.size());
        Ok(())
    })
}

fn main() -> Res {
    let mut b = Bench {
        filter: std::env::args().skip(1).find(|a| !a.starts_with("--")),
        out: std::io::stdout().lock(),
    };
    let shapes = Shapes::new()?;
    shape_cases(&mut b, &shapes)?;
    mesh_cases(&mut b, &shapes)?;
    hfield_cases(&mut b, &shapes)?;
    contact_patch_cases(&mut b, &shapes)?;
    broadphase_cases(&mut b)
}
