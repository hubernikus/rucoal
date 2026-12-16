//! Collision and distance dispatch of height fields against shapes.

#[cfg(test)]
mod tests {
    use rucoal::Error;
    use rucoal::bv::aabb::Aabb;
    use rucoal::bv::obbrss::Obbrss;
    use rucoal::collision::{
        CollisionGeometryRef, CollisionRequest, CollisionRequestFlag, CollisionResult,
        DistanceRequest, DistanceResult, collide, distance,
    };
    use rucoal::hfield::{HeightField, HeightFieldBv};
    use rucoal::math::{MatrixXs, Transform3s, Vec3s};
    use rucoal::shape::{Halfspace, Sphere, TriangleP};

    fn field<BV: HeightFieldBv>() -> HeightField<BV> {
        let heights = MatrixXs::from_row_slice(2, 3, &[0.1, 0.2, 0.0, 0.3, 0.05, 0.1]);
        HeightField::new(2.0, 1.0, &heights, 0.0).unwrap()
    }

    fn check<BV: HeightFieldBv>()
    where
        for<'a> &'a HeightField<BV>: Into<CollisionGeometryRef<'a>>,
    {
        let hf = field::<BV>();
        let sphere = Sphere::new(0.2);
        let tf = Transform3s::identity();
        let near = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 0.3));
        let mut req = CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, 10);
        let (mut hs, mut sh) = (CollisionResult::default(), CollisionResult::default());
        let n = collide(&hf, &tf, &sphere, &near, &mut req, &mut hs).unwrap();
        assert!(n > 0);
        assert_eq!(collide(&sphere, &near, &hf, &tf, &mut req, &mut sh), Ok(n));
        for (a, b) in hs.contacts().iter().zip(sh.contacts()) {
            assert_eq!((a.b1, b.b2), (b.b2, a.b1));
            assert!((a.penetration_depth - b.penetration_depth).abs() < 1e-12);
        }
        let far = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 2.0));
        let mut none = CollisionResult::default();
        assert_eq!(collide(&hf, &tf, &sphere, &far, &mut req, &mut none), Ok(0));
        let half = Halfspace::new(Vec3s::z(), 0.0);
        let err = collide(&hf, &tf, &half, &tf, &mut req, &mut none).unwrap_err();
        assert_eq!(err, Error::Runtime("Unsupported geometric shape"));
        let tri = TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        assert!(collide(&hf, &tf, &tri, &tf, &mut req, &mut none).is_err());
        let mut dres = DistanceResult::default();
        let err = distance(
            &hf,
            &tf,
            &sphere,
            &near,
            &mut DistanceRequest::default(),
            &mut dres,
        );
        assert_eq!(
            err,
            Err(Error::InvalidArgument(
                "Distance between a height field and a shape is not implemented"
            ))
        );
    }

    #[test]
    fn aabb_field_against_shapes() {
        check::<Aabb>();
    }

    #[test]
    fn obbrss_field_against_shapes() {
        check::<Obbrss>();
    }
}
