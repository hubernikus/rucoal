//! Collision, distance and contact patch dispatch of octrees against shapes, meshes,
//! height fields and octrees, and octree file loading.

use rucoal::Error;
use rucoal::bv::aabb::Aabb;
use rucoal::bv::obbrss::Obbrss;
use rucoal::bvh::BvhModel;
use rucoal::collision::{
    CollisionGeometry, CollisionGeometryRef, CollisionRequest, CollisionRequestFlag,
    CollisionResult, ComputeContactPatch, ContactPatchRequest, ContactPatchResult, DistanceRequest,
    DistanceResult, GeometryId, NodeType, collide, compute_contact_patch, distance,
};
use rucoal::hfield::HeightField;
use rucoal::math::{MatrixXs, Transform3s, Triangle, Vec3s};
use rucoal::mesh_loader::MeshLoader;
use rucoal::octree::{OcTree, make_octree};
use rucoal::shape::{Box, Ellipsoid, Halfspace, Sphere, TriangleP};

/// Octree of a 0.4 m cube of points around the origin, at 0.1 m resolution.
fn cube() -> OcTree {
    let mut points = Vec::new();
    for i in 0..4_i32 {
        for j in 0..4_i32 {
            for k in 0..4_i32 {
                let c = |v: i32| f64::from(v) * 0.1 - 0.15;
                points.push(Vec3s::new(c(i), c(j), c(k)));
            }
        }
    }
    make_octree(&points, 0.1)
}

fn at(x: f64, y: f64, z: f64) -> Transform3s {
    Transform3s::from_translation(Vec3s::new(x, y, z))
}

fn contacts() -> CollisionRequest {
    CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, 100)
}

fn plate() -> BvhModel<Obbrss> {
    let mut m = BvhModel::<Obbrss>::new();
    let v = [
        Vec3s::new(-1.0, -1.0, 0.0),
        Vec3s::new(1.0, -1.0, 0.0),
        Vec3s::new(1.0, 1.0, 0.0),
        Vec3s::new(-1.0, 1.0, 0.0),
    ];
    assert!(m.begin_model(0, 0).is_ok());
    let tris = [Triangle::new(0, 1, 2), Triangle::new(0, 2, 3)];
    assert!(m.base.add_sub_model(&v, &tris).is_ok());
    assert!(m.end_model().is_ok());
    m
}

#[test]
fn octree_shape_collision_in_both_orders() {
    let t = cube();
    let b = Box::new(0.3, 0.3, 0.3);
    let id = Transform3s::identity();
    let (mut ts, mut st) = (CollisionResult::default(), CollisionResult::default());
    let n = collide(&t, &id, &b, &at(0.0, 0.0, 0.3), &mut contacts(), &mut ts).unwrap();
    assert!(n > 0);
    assert_eq!(
        collide(&b, &at(0.0, 0.0, 0.3), &t, &id, &mut contacts(), &mut st),
        Ok(n)
    );
    // Only the first contact records its octree node.
    assert!(ts.contacts()[0].b1 >= 0 && ts.contacts()[0].b2 < 0);
    for (a, c) in ts.contacts().iter().zip(st.contacts()) {
        assert_eq!(a.o1, Some(GeometryId::of(&t)));
        assert_eq!(c.o1, Some(GeometryId::of(&t)));
        assert!((a.penetration_depth - c.penetration_depth).abs() < 1e-12);
    }
    let mut far = CollisionResult::default();
    let mut req = CollisionRequest::default();
    assert_eq!(
        collide(&t, &id, &b, &at(0.0, 0.0, 1.0), &mut req, &mut far),
        Ok(0)
    );
    assert!(far.distance_lower_bound > 0.0);
    let half = Halfspace::new(Vec3s::z(), -0.1);
    assert!(collide(&t, &id, &half, &id, &mut contacts(), &mut far).unwrap() > 0);
    let e = Ellipsoid::new(0.1, 0.1, 0.1);
    assert!(collide(&t, &id, &e, &id, &mut req, &mut far).is_ok());
    let unsupported = collide(&e, &id, &t, &id, &mut req, &mut far);
    assert!(matches!(unsupported, Err(Error::UnsupportedPair { .. })));
    let tri = TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
    assert!(collide(&t, &id, &tri, &id, &mut req, &mut far).is_err());
}

#[test]
fn uncertain_shapes_and_negative_margins() {
    let t = cube();
    let s = Sphere::new(0.2);
    let id = Transform3s::identity();
    let data = CollisionGeometry {
        cost_density: 0.5,
        ..CollisionGeometry::default()
    };
    let mut res = CollisionResult::default();
    let uncertain = CollisionGeometryRef::new(&s, &data);
    assert_eq!(
        collide(&t, &id, uncertain, &id, &mut contacts(), &mut res),
        Ok(0)
    );
    let mut req = CollisionRequest {
        security_margin: -0.01,
        ..CollisionRequest::default()
    };
    assert_eq!(
        collide(&t, &id, &s, &id, &mut req, &mut res),
        Err(Error::InvalidArgument(
            "Negative security margin are not handled yet for Octree"
        ))
    );
}

#[test]
fn octree_mesh_and_octree_pairs() {
    let t = cube();
    let m = plate();
    let id = Transform3s::identity();
    let (mut tm, mut mt) = (CollisionResult::default(), CollisionResult::default());
    let n = collide(&t, &id, &m, &id, &mut contacts(), &mut tm).unwrap();
    assert!(n > 0);
    assert_eq!(collide(&m, &id, &t, &id, &mut contacts(), &mut mt), Ok(n));
    assert!(tm.contacts().iter().all(|c| c.b2 >= 0));
    assert!(
        mt.contacts()
            .iter()
            .all(|c| c.o1 == Some(GeometryId::of(&t)))
    );

    let other = cube();
    let mut tt = CollisionResult::default();
    assert!(
        collide(
            &t,
            &id,
            &other,
            &at(0.35, 0.0, 0.0),
            &mut contacts(),
            &mut tt
        )
        .unwrap()
            > 0
    );
    // With contacts requested, overlapping root boxes already count as a contact.
    let mut root = CollisionResult::default();
    let mut req = CollisionRequest::default();
    assert_eq!(
        collide(&t, &id, &other, &at(1.0, 0.0, 0.0), &mut req, &mut root),
        Ok(1)
    );
    assert_eq!((root.contacts()[0].b1, root.contacts()[0].b2), (0, 0));
    let mut none = CollisionResult::default();
    req.enable_contact = false;
    assert_eq!(
        collide(&t, &id, &other, &at(1.0, 0.0, 0.0), &mut req, &mut none),
        Ok(0)
    );

    let empty = OcTree::new(0.1);
    assert_eq!(collide(&t, &id, &empty, &id, &mut req, &mut none), Ok(0));
    let mut d = DistanceResult::default();
    let dist = distance(
        &t,
        &id,
        &empty,
        &id,
        &mut DistanceRequest::default(),
        &mut d,
    );
    assert_eq!(dist, Ok(f64::MAX));
}

#[test]
fn octree_height_field_collision_in_both_orders() {
    let heights = MatrixXs::from_element(3, 3, 0.0);
    let hf = HeightField::<Aabb>::new(2.0, 2.0, &heights, -0.5).unwrap();
    let t = cube();
    let id = Transform3s::identity();
    let (mut th, mut ht) = (CollisionResult::default(), CollisionResult::default());
    let n = collide(&t, &id, &hf, &id, &mut contacts(), &mut th).unwrap();
    assert!(n > 0);
    assert_eq!(collide(&hf, &id, &t, &id, &mut contacts(), &mut ht), Ok(n));
    for (a, b) in th.contacts().iter().zip(ht.contacts()) {
        assert!((a.normal + b.normal).norm() < 1e-12);
        assert!((a.penetration_depth - b.penetration_depth).abs() < 1e-12);
    }
    let mut none = CollisionResult::default();
    let mut req = CollisionRequest::default();
    assert_eq!(
        collide(&t, &at(0.0, 0.0, 1.0), &hf, &id, &mut req, &mut none),
        Ok(0)
    );
    let mut d = DistanceResult::default();
    let err = distance(&t, &id, &hf, &id, &mut DistanceRequest::default(), &mut d).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Distance function between node type GEOM_OCTREE and node type HF_AABB is not yet \
         supported."
    );
}

#[test]
fn octree_distances() {
    let t = cube();
    let id = Transform3s::identity();
    let s = Sphere::new(0.1);
    let mut req = DistanceRequest::default();
    let (mut ts, mut st) = (DistanceResult::default(), DistanceResult::default());
    let d = distance(&t, &id, &s, &at(0.0, 0.0, 1.0), &mut req, &mut ts).unwrap();
    assert!((d - 0.7).abs() < 1e-9, "{d}");
    assert_eq!(
        distance(&s, &at(0.0, 0.0, 1.0), &t, &id, &mut req, &mut st),
        Ok(d)
    );
    assert_eq!(st.o1, Some(GeometryId::of(&t)));
    assert!((st.nearest_points[0].z - 0.2).abs() < 1e-9);

    let mut tm = DistanceResult::default();
    let d = distance(&t, &id, &plate(), &at(0.0, 0.0, -0.5), &mut req, &mut tm).unwrap();
    assert!((d - 0.3).abs() < 1e-9, "{d}");
    assert!(tm.b2 >= 0);

    let mut tt = DistanceResult::default();
    let d = distance(&t, &id, &cube(), &at(1.0, 0.0, 0.0), &mut req, &mut tt).unwrap();
    assert!((d - 0.6).abs() < 1e-9, "{d}");
}

#[test]
fn octree_contact_patches_are_not_implemented() {
    let t = cube();
    let b = Box::new(0.3, 0.3, 0.3);
    let id = Transform3s::identity();
    let mut res = CollisionResult::default();
    collide(&t, &id, &b, &id, &mut contacts(), &mut res).unwrap();
    let req = ContactPatchRequest::default();
    let mut patches = ContactPatchResult::new(&req);
    let err = compute_contact_patch(&t, &id, &b, &id, &res, &req, &mut patches).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Contact patch function between node type GEOM_OCTREE and node type GEOM_BOX is not \
         yet supported."
    );
    let none = CollisionResult::default();
    assert!(compute_contact_patch(&t, &id, &b, &id, &none, &req, &mut patches).is_ok());
    assert_eq!(t.node_type(), NodeType::GeomOctree);
}

#[test]
fn octree_contact_patch_functor_reports_the_error() {
    let t = cube();
    let b = Box::new(0.3, 0.3, 0.3);
    let id = Transform3s::identity();
    let mut res = CollisionResult::default();
    collide(&t, &id, &b, &id, &mut contacts(), &mut res).unwrap();
    let req = ContactPatchRequest::default();
    let mut patches = ContactPatchResult::new(&req);
    let mut functor = ComputeContactPatch::new(&t, &b).unwrap();
    let err = functor
        .try_call(&id, &id, &res, &req, &mut patches)
        .unwrap_err();
    assert!(matches!(err, Error::UnsupportedContactPatchPair { .. }));
    functor.call(&id, &id, &res, &req, &mut patches);
    assert_eq!(patches.num_contact_patches(), 0);
}

#[test]
fn load_octree_reads_bt_files() {
    let loader = MeshLoader::new(NodeType::BvObbrss);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/octree.bt");
    let t = loader.load_octree(path).unwrap();
    assert_eq!((t.size(), t.resolution()), (312, 0.05));
    let err = loader.load_octree("/nonexistent.bt").unwrap_err();
    assert!(
        err.to_string()
            .starts_with("Cannot load octree /nonexistent.bt")
    );
}
