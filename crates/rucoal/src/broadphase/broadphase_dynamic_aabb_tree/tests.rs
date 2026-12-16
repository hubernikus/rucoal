use std::cell::RefCell;
use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use super::*;
use crate::broadphase::default_broadphase_callbacks::CollisionCallBackCollect;
use crate::broadphase::test_support::Rng;
use crate::bv::aabb::Aabb;
use crate::math::Vec3s;

#[derive(Clone, Debug)]
enum Geometry {
    Sphere {
        center: Vec3s,
        radius: f64,
    },
    /// Points x with normal . x <= offset.
    Halfspace {
        normal: Vec3s,
        offset: f64,
    },
}

/// Shared object compared by id, like a pointer to a collision object.
#[derive(Clone, Debug)]
struct Obj {
    id: usize,
    geometry: Rc<RefCell<Geometry>>,
}

impl PartialEq for Obj {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Obj {}

impl Hash for Obj {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl Obj {
    fn sphere(id: usize, center: Vec3s, radius: f64) -> Self {
        Self {
            id,
            geometry: Rc::new(RefCell::new(Geometry::Sphere { center, radius })),
        }
    }

    fn halfspace(id: usize, normal: Vec3s, offset: f64) -> Self {
        Self {
            id,
            geometry: Rc::new(RefCell::new(Geometry::Halfspace { normal, offset })),
        }
    }

    fn sphere_parts(&self) -> (Vec3s, f64) {
        match *self.geometry.borrow() {
            Geometry::Sphere { center, radius } => (center, radius),
            Geometry::Halfspace { .. } => panic!("not a sphere"),
        }
    }

    fn set_center(&self, c: Vec3s) {
        if let Geometry::Sphere { center, .. } = &mut *self.geometry.borrow_mut() {
            *center = c;
        }
    }
}

impl BroadPhaseObject for Obj {
    type BV = Aabb;

    fn aabb(&self) -> Aabb {
        match *self.geometry.borrow() {
            Geometry::Sphere { center, radius } => {
                Aabb::from_points(&center.add_scalar(-radius), &center.add_scalar(radius))
            }
            Geometry::Halfspace { .. } => {
                Aabb::from_points(&Vec3s::repeat(-f64::MAX), &Vec3s::repeat(f64::MAX))
            }
        }
    }

    fn is_unbounded(&self) -> bool {
        matches!(*self.geometry.borrow(), Geometry::Halfspace { .. })
    }

    fn overlap_unbounded(&self, bv: &Aabb) -> bool {
        match *self.geometry.borrow() {
            Geometry::Halfspace { normal, offset } => {
                let lowest = Vec3s::from_fn(|i, _| {
                    if normal[i] >= 0.0 {
                        bv.min[i]
                    } else {
                        bv.max[i]
                    }
                });
                normal.dot(&lowest) <= offset
            }
            Geometry::Sphere { .. } => true,
        }
    }
}

type Manager = DynamicAABBTreeCollisionManager<Obj>;

/// Unordered pair of ids.
fn key(a: &Obj, b: &Obj) -> (usize, usize) {
    (a.id.min(b.id), a.id.max(b.id))
}

/// Candidate pairs, asserting that none is reported twice.
fn pairs(cb: &CollisionCallBackCollect<Obj>) -> BTreeSet<(usize, usize)> {
    let set: BTreeSet<_> = cb
        .get_collision_pairs()
        .iter()
        .map(|(a, b)| key(a, b))
        .collect();
    assert_eq!(
        set.len(),
        cb.num_collision_pairs(),
        "a pair was reported twice"
    );
    set
}

/// Pairs whose boxes overlap, or that involve a half-space overlapping the other box.
fn brute_force(a: &[Obj], b: &[Obj], same: bool) -> BTreeSet<(usize, usize)> {
    let mut set = BTreeSet::new();
    for (i, x) in a.iter().enumerate() {
        let others = if same { &b[i + 1..] } else { b };
        for y in others {
            let hit = match (x.is_unbounded(), y.is_unbounded()) {
                (true, true) => true,
                (true, false) => x.overlap_unbounded(&y.aabb()),
                (false, true) => y.overlap_unbounded(&x.aabb()),
                (false, false) => x.aabb().overlap(&y.aabb()),
            };
            if hit {
                set.insert(key(x, y));
            }
        }
    }
    set
}

fn random_spheres(rng: &mut Rng, n: usize, first_id: usize) -> Vec<Obj> {
    (0..n)
        .map(|i| {
            let c = rng.point(1.0);
            let r = rng.uniform(0.05, 0.25);
            Obj::sphere(first_id + i, c, r)
        })
        .collect()
}

fn registered(objs: &[Obj]) -> Manager {
    let mut m = Manager::new();
    for obj in objs {
        m.register_object(obj.clone());
    }
    m.setup();
    m
}

fn self_pairs(m: &Manager) -> BTreeSet<(usize, usize)> {
    let mut cb = CollisionCallBackCollect::new(100);
    m.collide(&mut cb);
    pairs(&cb)
}

fn query_pairs(m: &Manager, query: &Obj) -> BTreeSet<(usize, usize)> {
    let mut cb = CollisionCallBackCollect::new(100);
    m.collide_object(query, &mut cb);
    pairs(&cb)
}

#[test]
fn self_collision_matches_brute_force() {
    let mut rng = Rng::new(10);
    let objs = random_spheres(&mut rng, 120, 0);
    let expected = brute_force(&objs, &objs, true);
    assert!(!expected.is_empty());
    assert_eq!(self_pairs(&registered(&objs)), expected);

    for level in 0..4 {
        let mut m = Manager::new();
        m.tree_init_level = level;
        m.register_objects(&objs);
        m.setup();
        assert_eq!(m.size(), 120);
        assert_eq!(self_pairs(&m), expected, "init level {level}");
    }
}

#[test]
fn query_and_manager_collision_match_brute_force() {
    let mut rng = Rng::new(11);
    let objs = random_spheres(&mut rng, 80, 0);
    let others = random_spheres(&mut rng, 30, 1000);
    let m = registered(&objs);
    for q in &others {
        assert_eq!(
            query_pairs(&m, q),
            brute_force(&objs, std::slice::from_ref(q), false)
        );
    }
    let mut cb = CollisionCallBackCollect::new(100);
    m.collide_manager(&registered(&others), &mut cb);
    assert_eq!(pairs(&cb), brute_force(&objs, &others, false));
}

#[test]
fn update_and_unregister_follow_the_objects() {
    let mut rng = Rng::new(12);
    let objs = random_spheres(&mut rng, 100, 0);
    let mut m = registered(&objs);
    for obj in objs.iter().step_by(2) {
        obj.set_center(obj.sphere_parts().0 * 1.5);
    }
    m.update().expect("positive volumes");
    assert_eq!(self_pairs(&m), brute_force(&objs, &objs, true));

    obj_move(&objs[1], &mut rng);
    m.update_object(&objs[1]).expect("never fails");
    obj_move(&objs[3], &mut rng);
    obj_move(&objs[5], &mut rng);
    m.update_objects(&objs[3..6]).expect("never fails");
    assert_eq!(self_pairs(&m), brute_force(&objs, &objs, true));

    let kept: Vec<Obj> = objs.iter().filter(|o| o.id % 3 != 0).cloned().collect();
    for obj in objs.iter().filter(|o| o.id % 3 == 0) {
        m.unregister_object(obj);
    }
    m.unregister_object(&Obj::sphere(999, Vec3s::zeros(), 1.0));
    assert_eq!(m.size(), kept.len());
    let ids: BTreeSet<usize> = m.get_objects().iter().map(|o| o.id).collect();
    assert_eq!(ids, kept.iter().map(|o| o.id).collect());
    assert_eq!(self_pairs(&m), brute_force(&kept, &kept, true));

    m.clear();
    assert!(m.empty() && m.get_objects().is_empty());
    assert!(self_pairs(&m).is_empty());
}

#[test]
fn update_refreshes_the_table_leaf_of_a_twice_registered_object() {
    let obj = Obj::sphere(0, Vec3s::zeros(), 0.1);
    let mut m = registered(&[obj.clone(), Obj::sphere(1, Vec3s::new(1.0, 0.0, 0.0), 0.1)]);
    m.register_object(obj.clone());
    let stale = obj.aabb();
    obj.set_center(Vec3s::new(0.0, 2.0, 0.0));
    m.update().expect("positive volumes");
    let table_leaf = m.table[&obj];
    assert_eq!(m.dtree.node(table_leaf).bv, obj.aabb());
    let boxes: Vec<Aabb> = m
        .dtree
        .leaves_mut()
        .filter(|(o, _)| o.id == 0)
        .map(|(_, bv)| *bv)
        .collect();
    assert_eq!(boxes.len(), 2);
    assert!(boxes.contains(&stale) && boxes.contains(&obj.aabb()));
}

fn obj_move(obj: &Obj, rng: &mut Rng) {
    obj.set_center(rng.point(1.0));
}

#[test]
fn update_rejects_flat_boxes() {
    let mut m = registered(&[Obj::sphere(0, Vec3s::zeros(), 0.1)]);
    m.register_object(Obj::sphere(1, Vec3s::zeros(), 0.0));
    assert_eq!(
        m.update(),
        Err(Error::InvalidArgument(
            "The bounding volume has a negative volume."
        ))
    );
}

#[test]
fn halfspaces_use_their_exact_overlap() {
    let mut rng = Rng::new(13);
    let mut objs = random_spheres(&mut rng, 60, 0);
    objs.push(Obj::halfspace(100, Vec3s::new(0.0, 0.0, 1.0), -0.5));
    objs.push(Obj::halfspace(
        101,
        Vec3s::new(1.0, 1.0, 0.0).normalize(),
        -1.0,
    ));
    let m = registered(&objs);
    let expected = brute_force(&objs, &objs, true);
    assert!(expected.contains(&(100, 101)));
    assert!(expected.iter().filter(|p| p.1 == 100).count() < 60);
    assert_eq!(self_pairs(&m), expected);
    let ground = Obj::halfspace(200, Vec3s::new(0.0, 0.0, 1.0), 0.0);
    assert_eq!(
        query_pairs(&m, &ground),
        brute_force(&objs, std::slice::from_ref(&ground), false)
    );
}

#[test]
fn query_holds_the_box_and_unboundedness() {
    let sphere = Obj::sphere(0, Vec3s::new(1.0, 2.0, 3.0), 0.5);
    let query = Query::new(&sphere);
    assert!(query.obj == &sphere && query.bv == sphere.aabb() && !query.unbounded);
    assert!(Query::new(&Obj::halfspace(1, Vec3s::z(), 0.0)).unbounded);
}

/// Exact sphere distance; keeps the smallest and stops at contact.
struct SphereDistance {
    calls: usize,
}

fn sphere_distance(a: &Obj, b: &Obj) -> f64 {
    let ((ca, ra), (cb, rb)) = (a.sphere_parts(), b.sphere_parts());
    (cb - ca).norm() - ra - rb
}

impl DistanceCallBackBase<Obj> for SphereDistance {
    fn init(&mut self) {
        self.calls = 0;
    }

    fn distance(&mut self, o1: &Obj, o2: &Obj, dist: &mut f64) -> bool {
        self.calls += 1;
        *dist = dist.min(sphere_distance(o1, o2));
        *dist <= 0.0
    }
}

/// Smallest distance the manager query finds, with the number of pairs evaluated.
fn min_distance(run: impl FnOnce(&mut dyn DistanceCallBackBase<Obj>)) -> (f64, usize) {
    struct Record {
        inner: SphereDistance,
        min: f64,
    }
    impl DistanceCallBackBase<Obj> for Record {
        fn init(&mut self) {
            self.inner.init();
            self.min = f64::MAX;
        }
        fn distance(&mut self, o1: &Obj, o2: &Obj, dist: &mut f64) -> bool {
            let stop = self.inner.distance(o1, o2, dist);
            self.min = self.min.min(*dist);
            stop
        }
    }
    let mut cb = Record {
        inner: SphereDistance { calls: 0 },
        min: f64::MAX,
    };
    run(&mut cb);
    (cb.min, cb.inner.calls)
}

fn brute_min(a: &[Obj], b: &[Obj], same: bool) -> f64 {
    let mut min = f64::MAX;
    for (i, x) in a.iter().enumerate() {
        for y in if same { &b[i + 1..] } else { b } {
            min = min.min(sphere_distance(x, y));
        }
    }
    min
}

#[test]
fn distance_matches_brute_force_and_prunes() {
    let mut rng = Rng::new(14);
    let objs: Vec<Obj> = random_spheres(&mut rng, 100, 0)
        .into_iter()
        .inspect(|o| o.set_center(o.sphere_parts().0 * 10.0))
        .collect();
    let others = random_spheres(&mut rng, 20, 1000);
    let m = registered(&objs);

    let (min, calls) = min_distance(|cb| m.distance(cb));
    assert!(min > 0.0);
    assert!((min - brute_min(&objs, &objs, true)).abs() < 1e-12);
    assert!(calls < 100 * 99 / 2 / 4, "{calls} pairs evaluated");

    for q in &others {
        let (min, _) = min_distance(|cb| m.distance_object(q, cb));
        assert!((min - brute_min(&objs, std::slice::from_ref(q), false)).abs() < 1e-12);
    }
    let (min, _) = min_distance(|cb| m.distance_manager(&registered(&others), cb));
    assert!((min - brute_min(&objs, &others, false)).abs() < 1e-12);

    // Overlapping spheres stop the query at the first contact.
    let close = random_spheres(&mut rng, 50, 0);
    let (min, _) = min_distance(|cb| registered(&close).distance(cb));
    assert!(min <= 0.0);
}

#[test]
fn empty_manager_queries_nothing() {
    let m = Manager::default();
    let q = Obj::sphere(0, Vec3s::zeros(), 1.0);
    assert!(query_pairs(&m, &q).is_empty());
    assert_eq!(min_distance(|cb| m.distance_object(&q, cb)).1, 0);
    let mut cb = CollisionCallBackCollect::new(1);
    m.collide_manager(&registered(&[q]), &mut cb);
    assert_eq!(cb.num_collision_pairs(), 0);
    assert_eq!(m.get_tree().size(), 0);
}

/// Distance of the last pair evaluated, the pruning bound of the next ones, like the
/// default callback that overwrites its result with each pair's distance.
struct LastDistance(f64);

impl DistanceCallBackBase<Obj> for LastDistance {
    fn distance(&mut self, o1: &Obj, o2: &Obj, dist: &mut f64) -> bool {
        *dist = sphere_distance(o1, o2);
        self.0 = *dist;
        *dist <= 0.0
    }
}

/// One scene of the reference file written by `tests/data/gen_dynamic_aabb_tree.py`.
#[derive(Default)]
struct Scene {
    spheres: Vec<(Vec3s, f64)>,
    aabbs: Vec<Aabb>,
    pairs: BTreeSet<(usize, usize)>,
    query: Option<(Vec3s, f64, BTreeSet<usize>)>,
    moved: Option<(f64, BTreeSet<(usize, usize)>)>,
    distance: Option<(f64, f64)>,
}

fn parse_pairs(values: &[f64]) -> BTreeSet<(usize, usize)> {
    values
        .chunks(2)
        .map(|p| (index(p[0]), index(p[1])))
        .collect()
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "indices are small"
)]
fn index(v: f64) -> usize {
    v as usize
}

/// Scenes of the reference file, and the chain with its min distance.
fn reference_scenes() -> (Vec<Scene>, Scene, f64) {
    let mut scenes = Vec::new();
    let mut chain_distance = None;
    for line in include_str!("../../../tests/data/dynamic_aabb_tree_spheres.txt").lines() {
        let mut words = line.split_whitespace();
        let tag = words.next().expect("tag");
        let v: Vec<f64> = words.map(|w| w.parse().expect("number")).collect();
        if tag == "scene" || tag == "chain" {
            scenes.push(Scene::default());
            if tag == "chain" {
                chain_distance = Some(v[1]);
            }
            continue;
        }
        let s = scenes.last_mut().expect("scene first");
        match tag {
            "sphere" => s.spheres.push((Vec3s::new(v[0], v[1], v[2]), v[3])),
            "aabb" => s.aabbs.push(Aabb::from_points(
                &Vec3s::new(v[0], v[1], v[2]),
                &Vec3s::new(v[3], v[4], v[5]),
            )),
            "pairs" => s.pairs = parse_pairs(&v),
            "query" => {
                let hits = v[4..].iter().map(|&i| index(i)).collect();
                s.query = Some((Vec3s::new(v[0], v[1], v[2]), v[3], hits));
            }
            "moved" => s.moved = Some((v[0], parse_pairs(&v[1..]))),
            "distance" => s.distance = Some((v[0], v[1])),
            _ => panic!("unknown tag {tag}"),
        }
    }
    let chain = scenes.pop().expect("chain last");
    (scenes, chain, chain_distance.expect("chain"))
}

#[test]
fn matches_reference_scenes() {
    let (scenes, _, _) = reference_scenes();
    assert_eq!(scenes.len(), 6);
    for s in scenes {
        let objs: Vec<Obj> = s
            .spheres
            .iter()
            .enumerate()
            .map(|(i, &(c, r))| Obj::sphere(i, c, r))
            .collect();
        for (obj, aabb) in objs.iter().zip(&s.aabbs) {
            assert_eq!(&obj.aabb(), aabb);
        }
        let mut m = registered(&objs);
        assert_eq!(self_pairs(&m), s.pairs);

        let (qc, qr, hits) = s.query.expect("query");
        let q = Obj::sphere(1000, qc, qr);
        let found: BTreeSet<usize> = query_pairs(&m, &q).iter().map(|p| p.0).collect();
        assert_eq!(found, hits);

        let (factor, moved_pairs) = s.moved.expect("moved");
        for obj in objs.iter().step_by(2) {
            obj.set_center(obj.sphere_parts().0 * factor);
        }
        m.update().expect("positive volumes");
        assert_eq!(self_pairs(&m), moved_pairs);

        let (spread, reference) = s.distance.expect("distance");
        let spread_objs: Vec<Obj> = s
            .spheres
            .iter()
            .enumerate()
            .map(|(i, &(c, r))| Obj::sphere(i, c * spread, r))
            .collect();
        let mut cb = LastDistance(f64::MAX);
        registered(&spread_objs).distance(&mut cb);
        assert!((cb.0 - reference).abs() < 1e-12, "{} vs {reference}", cb.0);
    }
}

#[test]
fn matches_reference_after_top_down_rebuild() {
    let (_, chain, reference) = reference_scenes();
    let objs: Vec<Obj> = chain
        .spheres
        .iter()
        .enumerate()
        .map(|(i, &(c, r))| Obj::sphere(i, c, r))
        .collect();
    let mut m = Manager::new();
    for obj in &objs {
        m.register_object(obj.clone());
    }
    #[expect(clippy::cast_precision_loss, reason = "the leaf count is small")]
    let balanced = (objs.len() as f64).log2();
    #[expect(clippy::cast_precision_loss, reason = "the height is small")]
    let height = m.get_tree().get_max_height() as f64;
    assert!(height - balanced >= f64::from(m.max_tree_nonbalanced_level));
    m.setup();
    // The traversal order decides the result, so it checks the rebuilt tree's shape.
    let mut cb = LastDistance(f64::MAX);
    m.distance(&mut cb);
    assert!((cb.0 - reference).abs() < 1e-12, "{} vs {reference}", cb.0);
}
