//! Collision and distance dispatch: which pairs exist, operand order, object records,
//! request handling and collision objects.

#[cfg(test)]
mod tests {
    use rucoal::Error;
    use rucoal::bv::aabb::Aabb;
    use rucoal::bv::obbrss::Obbrss;
    use rucoal::bvh::AnyBvhModel;
    use rucoal::collision::{
        AnyGeometryRef, CollisionGeometry, CollisionGeometryRef, CollisionObject, CollisionRequest,
        CollisionRequestFlag, CollisionResult, ComputeCollision, ComputeDistance, DistanceRequest,
        DistanceResult, NodeType, collide, collide_objects, distance, distance_objects,
    };
    use rucoal::hfield::HeightField;
    use rucoal::math::{GjkInitialGuess, Matrix3s, Transform3s, Triangle, Vec3s};
    use rucoal::shape::convex::Convex;
    use rucoal::shape::{
        Box, Capsule, Cone, Cylinder, Ellipsoid, Halfspace, Plane, Sphere, TriangleP,
    };
    use rucoal::traversal::AnyShapeRef;
    use std::sync::Arc;

    const BVS: [NodeType; 8] = [
        NodeType::BvAabb,
        NodeType::BvObb,
        NodeType::BvRss,
        NodeType::BvKios,
        NodeType::BvObbrss,
        NodeType::BvKdop16,
        NodeType::BvKdop18,
        NodeType::BvKdop24,
    ];

    /// Unit cube mesh centred at the origin, with volumes of `bv`.
    fn cube(bv: NodeType) -> AnyBvhModel {
        let mut m = AnyBvhModel::new(bv).unwrap();
        let v: Vec<Vec3s> = (0..8)
            .map(|i| {
                Vec3s::new(
                    f64::from(i & 1) - 0.5,
                    f64::from((i >> 1) & 1) - 0.5,
                    f64::from((i >> 2) & 1) - 0.5,
                )
            })
            .collect();
        let t = [
            (0, 2, 3),
            (0, 3, 1),
            (4, 5, 7),
            (4, 7, 6),
            (0, 1, 5),
            (0, 5, 4),
            (2, 6, 7),
            (2, 7, 3),
            (0, 4, 6),
            (0, 6, 2),
            (1, 3, 7),
            (1, 7, 5),
        ]
        .map(|(a, b, c)| Triangle::new(a, b, c));
        m.begin_model(0, 0).unwrap();
        m.base_mut().add_sub_model(&v, &t).unwrap();
        m.end_model().unwrap();
        m.base_mut().compute_local_aabb();
        m
    }

    struct Shapes {
        triangle: TriangleP,
        r#box: Box,
        sphere: Sphere,
        ellipsoid: Ellipsoid,
        capsule: Capsule,
        cone: Cone,
        cylinder: Cylinder,
        convex: Convex,
        halfspace: Halfspace,
        plane: Plane,
    }

    fn shapes() -> Shapes {
        let points = [
            (0.5, 0.0, 0.0),
            (-0.5, 0.0, 0.0),
            (0.0, 0.4, 0.0),
            (0.0, -0.4, 0.0),
            (0.0, 0.0, 0.6),
            (0.0, 0.0, -0.6),
        ]
        .map(|(x, y, z)| Vec3s::new(x, y, z));
        let faces = [
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ]
        .map(|(a, b, c)| Triangle::new(a, b, c));
        Shapes {
            triangle: TriangleP::new(
                Vec3s::new(-0.3, -0.2, 0.0),
                Vec3s::new(0.4, -0.1, 0.0),
                Vec3s::new(0.0, 0.35, 0.0),
            ),
            r#box: Box::new(0.6, 0.4, 0.8),
            sphere: Sphere::new(0.4),
            ellipsoid: Ellipsoid::new(0.3, 0.45, 0.2),
            capsule: Capsule::new(0.25, 0.7),
            cone: Cone::new(0.35, 0.7),
            cylinder: Cylinder::new(0.3, 0.6),
            convex: Convex::new(Arc::new(points.to_vec()), Arc::new(faces.to_vec())).unwrap(),
            halfspace: Halfspace::new(Vec3s::z(), 0.0),
            plane: Plane::new(Vec3s::z(), 0.0),
        }
    }

    fn shape_refs(s: &Shapes) -> Vec<AnyShapeRef<'_>> {
        vec![
            (&s.triangle).into(),
            (&s.r#box).into(),
            (&s.sphere).into(),
            (&s.ellipsoid).into(),
            (&s.capsule).into(),
            (&s.cone).into(),
            (&s.cylinder).into(),
            (&s.convex.base).into(),
            (&s.halfspace).into(),
            (&s.plane).into(),
        ]
    }

    fn is_triangle(n: NodeType) -> bool {
        n == NodeType::GeomTriangle
    }

    fn is_bv(n: NodeType) -> bool {
        BVS.contains(&n)
    }

    /// Collision exists for every shape pair, a mesh against any shape but a triangle
    /// (either order) and a mesh of the same volume type.
    fn collision_exists(n1: NodeType, n2: NodeType) -> bool {
        match (is_bv(n1), is_bv(n2)) {
            (false, false) => true,
            (true, false) => !is_triangle(n2),
            (false, true) => !is_triangle(n1),
            (true, true) => n1 == n2,
        }
    }

    /// Distance exists for shape pairs without triangles, oriented meshes against those
    /// shapes and meshes of the same non-k-DOP volume type.
    fn distance_exists(n1: NodeType, n2: NodeType) -> bool {
        let oriented = |n| {
            matches!(
                n,
                NodeType::BvObb | NodeType::BvRss | NodeType::BvKios | NodeType::BvObbrss
            )
        };
        let kdop = |n| {
            matches!(
                n,
                NodeType::BvKdop16 | NodeType::BvKdop18 | NodeType::BvKdop24
            )
        };
        match (is_bv(n1), is_bv(n2)) {
            (false, false) => !is_triangle(n1) && !is_triangle(n2),
            (true, false) => oriented(n1) && !is_triangle(n2),
            (false, true) => oriented(n2) && !is_triangle(n1),
            (true, true) => n1 == n2 && !kdop(n1),
        }
    }

    fn far() -> Transform3s {
        Transform3s::from_translation(Vec3s::new(0.0, 0.0, 5.0))
    }

    #[test]
    fn every_pair_runs_or_is_rejected() {
        let s = shapes();
        let meshes: Vec<AnyBvhModel> = BVS.iter().map(|&bv| cube(bv)).collect();
        let mut all: Vec<AnyGeometryRef<'_>> = shape_refs(&s)
            .into_iter()
            .map(AnyGeometryRef::from)
            .collect();
        all.extend(meshes.iter().map(AnyGeometryRef::from));
        let tf1 = Transform3s::identity();
        for &g1 in &all {
            for &g2 in &all {
                let (n1, n2) = (g1.node_type(), g2.node_type());
                let mut creq = CollisionRequest::default();
                let c = collide(
                    g1,
                    &tf1,
                    g2,
                    &far(),
                    &mut creq,
                    &mut CollisionResult::default(),
                );
                if collision_exists(n1, n2) {
                    assert!(c.is_ok(), "{n1:?} {n2:?}");
                } else {
                    let want = Error::UnsupportedPair {
                        query: "Collision",
                        node_type1: n1,
                        node_type2: n2,
                    };
                    assert_eq!(c, Err(want.clone()), "{n1:?} {n2:?}");
                    assert_eq!(ComputeCollision::new(g1, g2).err(), Some(want));
                }
                let mut dreq = DistanceRequest::default();
                let d = distance(
                    g1,
                    &tf1,
                    g2,
                    &far(),
                    &mut dreq,
                    &mut DistanceResult::default(),
                );
                if distance_exists(n1, n2) {
                    assert!(d.is_ok(), "{n1:?} {n2:?}");
                } else {
                    let want = Error::UnsupportedPair {
                        query: "Distance",
                        node_type1: n1,
                        node_type2: n2,
                    };
                    assert_eq!(d, Err(want.clone()), "{n1:?} {n2:?}");
                    assert_eq!(ComputeDistance::new(g1, g2).err(), Some(want));
                }
            }
        }
    }

    #[test]
    fn unsupported_pair_message_names_both_types() {
        let s = shapes();
        let mesh = cube(NodeType::BvKdop16);
        let err = distance(
            &s.sphere,
            &Transform3s::identity(),
            &mesh,
            &far(),
            &mut DistanceRequest::default(),
            &mut DistanceResult::default(),
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Distance function between node type GEOM_SPHERE and node type BV_KDOP16 is not \
             yet supported."
        );
    }

    #[test]
    fn geometries_without_data_are_rejected() {
        let sphere = Sphere::new(0.5);
        let tf = Transform3s::identity();
        let convex = Convex::new(Arc::new(Vec::new()), Arc::new(Vec::<Triangle>::new())).unwrap();
        let field = HeightField::<Obbrss>::default();
        let mut unbuilt = AnyBvhModel::new(NodeType::BvObbrss).unwrap();
        unbuilt.begin_model(0, 0).unwrap();
        let v = [Vec3s::zeros(), Vec3s::x(), Vec3s::y()];
        unbuilt
            .base_mut()
            .add_sub_model(&v, &[Triangle::new(0, 1, 2)])
            .unwrap();
        let geometries: [AnyGeometryRef<'_>; 3] =
            [(&convex.base).into(), (&field).into(), (&unbuilt).into()];
        for g in geometries {
            let Some(msg) = g.missing_data() else {
                panic!("{:?} has data", g.node_type());
            };
            let mut collision_request = CollisionRequest::default();
            let mut distance_request = DistanceRequest::default();
            for (a, b) in [(g, (&sphere).into()), ((&sphere).into(), g)] {
                let err = Error::InvalidArgument(msg);
                let mut collision_result = CollisionResult::default();
                assert_eq!(
                    collide(
                        a,
                        &tf,
                        b,
                        &tf,
                        &mut collision_request,
                        &mut collision_result
                    ),
                    Err(err.clone())
                );
                let mut distance_result = DistanceResult::default();
                assert_eq!(
                    distance(a, &tf, b, &tf, &mut distance_request, &mut distance_result),
                    Err(err)
                );
                assert!(ComputeCollision::new(a, b).is_err());
                assert!(ComputeDistance::new(a, b).is_err());
            }
        }
        assert_eq!(AnyGeometryRef::from(&sphere).missing_data(), None);
        assert_eq!(
            AnyGeometryRef::from(&cube(NodeType::BvObb)).missing_data(),
            None
        );
    }

    #[test]
    fn shape_first_pairs_return_the_callers_order() {
        let sphere = Sphere::new(0.3);
        let mesh = cube(NodeType::BvObbrss);
        let tf_mesh = Transform3s::identity();
        let tf_sphere = Transform3s::from_translation(Vec3s::new(0.7, 0.1, 0.0));
        let mut req = CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, 10);
        let (mut ms, mut sm) = (CollisionResult::default(), CollisionResult::default());
        let n = collide(&mesh, &tf_mesh, &sphere, &tf_sphere, &mut req, &mut ms).unwrap();
        assert!(n > 0);
        assert_eq!(
            collide(&sphere, &tf_sphere, &mesh, &tf_mesh, &mut req, &mut sm).unwrap(),
            n
        );
        let mesh_id = AnyGeometryRef::from(&mesh).id();
        let sphere_id = AnyGeometryRef::from(&sphere).id();
        for (a, b) in ms.contacts().iter().zip(sm.contacts()) {
            assert_eq!((a.o1, a.o2), (Some(mesh_id), Some(sphere_id)));
            assert_eq!((b.o1, b.o2), (Some(sphere_id), Some(mesh_id)));
            assert_eq!((a.b1, a.b2), (b.b2, b.b1));
            assert_eq!(a.normal, -b.normal);
            assert_eq!(a.nearest_points, [b.nearest_points[1], b.nearest_points[0]]);
            assert_eq!(a.penetration_depth, b.penetration_depth);
        }

        let far_sphere = Transform3s::from_translation(Vec3s::new(1.5, 0.1, 0.0));
        let mut dreq = DistanceRequest::default();
        let (mut ms, mut sm) = (DistanceResult::default(), DistanceResult::default());
        let d = distance(&mesh, &tf_mesh, &sphere, &far_sphere, &mut dreq, &mut ms).unwrap();
        let d2 = distance(&sphere, &far_sphere, &mesh, &tf_mesh, &mut dreq, &mut sm).unwrap();
        assert_eq!(d, d2);
        assert_eq!((ms.o1, ms.o2), (Some(mesh_id), Some(sphere_id)));
        assert_eq!((sm.o1, sm.o2), (Some(sphere_id), Some(mesh_id)));
        assert_eq!(ms.normal, -sm.normal);
        assert_eq!(
            ms.nearest_points,
            [sm.nearest_points[1], sm.nearest_points[0]]
        );
        // Primitive indices keep the mesh-first order.
        assert_eq!((ms.b1, ms.b2), (sm.b1, sm.b2));
    }

    #[test]
    fn reused_distance_result_records_the_writing_pair() {
        let (a, b, c, d) = (
            Sphere::new(0.5),
            Sphere::new(0.5),
            Sphere::new(0.5),
            Sphere::new(0.5),
        );
        let tf1 = Transform3s::identity();
        let tf2 = Transform3s::from_translation(Vec3s::new(2.0, 0.0, 0.0));
        let mut req = DistanceRequest::default();
        let mut res = DistanceResult::default();
        let id = |s: &Sphere| Some(AnyGeometryRef::from(s).id());
        distance(&a, &tf1, &b, &tf2, &mut req, &mut res).unwrap();
        // The closed form writes the same numbers, yet the result names the new pair.
        distance(&c, &tf1, &d, &tf2, &mut req, &mut res).unwrap();
        assert_eq!((res.o1, res.o2), (id(&c), id(&d)));

        // A mesh query that finds no smaller distance keeps the recorded pair.
        let mesh = cube(NodeType::BvObbrss);
        let far = Transform3s::from_translation(Vec3s::new(5.0, 0.0, 0.0));
        distance(&mesh, &far, &a, &tf1, &mut req, &mut res).unwrap();
        assert_eq!((res.o1, res.o2), (id(&c), id(&d)));
        res.clear();
        distance(&mesh, &far, &a, &tf1, &mut req, &mut res).unwrap();
        assert_eq!(
            (res.o1, res.o2),
            (Some(AnyGeometryRef::from(&mesh).id()), id(&a))
        );
    }

    #[test]
    fn request_checks_and_guess_caching() {
        let (a, b) = (Sphere::new(0.5), Box::new(1.0, 1.0, 1.0));
        let tf = Transform3s::identity();
        let near = Transform3s::from_translation(Vec3s::new(0.8, 0.0, 0.0));

        let mut result = CollisionResult::default();
        let mut req = CollisionRequest::default();
        assert_eq!(collide(&a, &tf, &b, &near, &mut req, &mut result), Ok(1));
        req.security_margin = f64::NEG_INFINITY;
        assert_eq!(collide(&a, &tf, &b, &near, &mut req, &mut result), Ok(0));
        assert!(!result.is_collision());

        let mut req = CollisionRequest {
            num_max_contacts: 0,
            ..CollisionRequest::default()
        };
        assert!(matches!(
            collide(&a, &tf, &b, &near, &mut req, &mut result),
            Err(Error::InvalidArgument(_))
        ));
        // The prepared query has no such check.
        let mut query = ComputeCollision::new(&a, &b).unwrap();
        assert_eq!(query.call(&tf, &near, &mut req, &mut result), Ok(0));

        // GJK runs for an ellipsoid; its last direction is cached in the result and, when
        // asked for, in the request.
        let e = Ellipsoid::new(0.3, 0.4, 0.5);
        let mut req = DistanceRequest::default();
        let mut res = DistanceResult::default();
        distance(&e, &tf, &b, &near, &mut req, &mut res).unwrap();
        let initial = DistanceRequest::default().query.cached_gjk_guess;
        assert_ne!(res.query.cached_gjk_guess, initial);
        assert_eq!(req.query.cached_gjk_guess, initial);
        req.query.enable_cached_gjk_guess = true;
        distance(&e, &tf, &b, &near, &mut req, &mut res).unwrap();
        assert_eq!(req.query.cached_gjk_guess, res.query.cached_gjk_guess);
    }

    #[test]
    fn bounding_volume_guess_needs_local_boxes() {
        let (e, c) = (Ellipsoid::new(0.3, 0.4, 0.5), Cylinder::new(0.3, 0.6));
        let tf = Transform3s::identity();
        let near = Transform3s::from_translation(Vec3s::new(2.0, 0.0, 0.0));
        let mut req = DistanceRequest::default();
        req.query.gjk_initial_guess = GjkInitialGuess::BoundingVolumeGuess;
        let mut res = DistanceResult::default();
        assert!(matches!(
            distance(&e, &tf, &c, &near, &mut req, &mut res),
            Err(Error::Runtime(_))
        ));
        let (mut de, mut dc) = (CollisionGeometry::default(), CollisionGeometry::default());
        de.compute_local_aabb((&e).into()).unwrap();
        dc.compute_local_aabb((&c).into()).unwrap();
        let d = distance(
            CollisionGeometryRef::new(&e, &de),
            &tf,
            CollisionGeometryRef::new(&c, &dc),
            &near,
            &mut req,
            &mut res,
        )
        .unwrap();
        assert!((d - 1.4).abs() < 1e-6);
    }

    #[test]
    fn prepared_queries_match_the_free_functions() {
        let (a, b) = (Capsule::new(0.2, 0.5), Cylinder::new(0.3, 0.4));
        let tf = Transform3s::identity();
        let near = Transform3s::from_translation(Vec3s::new(0.4, 0.1, 0.2));
        let mut creq = CollisionRequest::default();
        creq.query.enable_timings = true;
        let (mut r1, mut r2) = (CollisionResult::default(), CollisionResult::default());
        collide(&a, &tf, &b, &near, &mut creq, &mut r1).unwrap();
        ComputeCollision::new(&a, &b)
            .unwrap()
            .call(&tf, &near, &mut creq, &mut r2)
            .unwrap();
        assert_eq!(r1, r2);
        assert!(r2.query.timings.user >= 0.0);
        assert_eq!(r2.query.timings.wall, 0.0);

        let mut dreq = DistanceRequest::default();
        let (mut d1, mut d2) = (DistanceResult::default(), DistanceResult::default());
        distance(&a, &tf, &b, &near, &mut dreq, &mut d1).unwrap();
        ComputeDistance::new(&a, &b)
            .unwrap()
            .call(&tf, &near, &mut dreq, &mut d2)
            .unwrap();
        assert_eq!(d1, d2);
    }

    #[test]
    fn local_boxes_of_shapes() {
        let mut data = CollisionGeometry::default();
        assert_eq!(data.aabb_radius, -1.0);
        assert!(data.is_occupied() && !data.is_free() && !data.is_uncertain());
        let mut s = Sphere::new(0.5);
        s.base.set_swept_sphere_radius(0.1).unwrap();
        data.compute_local_aabb((&s).into()).unwrap();
        assert_eq!(data.aabb_local.max, Vec3s::repeat(0.6));
        assert_eq!(data.aabb_center, Vec3s::zeros());
        assert_eq!(data.aabb_radius, 0.5);
        let b = Box::new(2.0, 4.0, 4.0);
        data.compute_local_aabb((&b).into()).unwrap();
        assert_eq!(data.aabb_radius, 3.0);
        data.cost_density = 0.5;
        assert!(data.is_uncertain());
    }

    #[test]
    fn objects_move_and_query() {
        let b = Box::new(1.0, 2.0, 3.0);
        let mut data = CollisionGeometry::default();
        data.compute_local_aabb((&b).into()).unwrap();
        let mut obj = CollisionObject::new(
            CollisionGeometryRef::new(&b, &data),
            Transform3s::from_translation(Vec3s::new(1.0, 0.0, 0.0)),
        );
        assert_eq!(obj.node_type(), NodeType::GeomBox);
        assert_eq!(obj.aabb().min, Vec3s::new(0.5, -1.0, -1.5));
        // A quarter turn about z swaps the x and y extents.
        let r = Matrix3s::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        obj.set_rotation(r);
        assert_eq!(obj.aabb().min, Vec3s::new(0.5, -1.0, -1.5));
        obj.compute_aabb();
        assert_eq!(obj.aabb().min, Vec3s::new(0.0, -0.5, -1.5));
        assert!(!obj.is_identity_transform());
        obj.set_identity_transform();
        assert!(obj.is_identity_transform());

        let s = Sphere::new(0.5);
        let other = CollisionObject::new(&s, far());
        let mut distance_request = DistanceRequest::default();
        let mut distance_result = DistanceResult::default();
        let d =
            distance_objects(&obj, &other, &mut distance_request, &mut distance_result).unwrap();
        assert!((d - 3.0).abs() < 1e-12);
        let mut collision_request = CollisionRequest::default();
        let mut collision_result = CollisionResult::default();
        assert_eq!(
            collide_objects(&obj, &other, &mut collision_request, &mut collision_result),
            Ok(0)
        );
        assert_eq!(other.aabb(), &Aabb::default());
    }
}
