//! Default callbacks running the narrow phase on each pair, their data, and a callback
//! collecting candidate pairs.

use super::broadphase_callbacks::CollisionCallBackBase;
use crate::Error;
use crate::collision::collision_data::{
    CollisionRequest, CollisionResult, DistanceRequest, DistanceResult,
};
use crate::collision::{CollisionObject, collide_objects, distance_objects};

/// Request and accumulated result of a broad phase collision query.
#[derive(Clone, Debug, Default)]
pub struct CollisionData {
    /// Request for each pair.
    pub request: CollisionRequest,
    /// Result accumulated over the pairs.
    pub result: CollisionResult,
    /// Whether the query can stop.
    pub done: bool,
}

impl CollisionData {
    /// Clears the result and `done`.
    pub fn clear(&mut self) {
        self.result.clear();
        self.done = false;
    }
}

/// Request and result of a broad phase distance query.
///
/// The default distance callback runs the pair distance query into `result` and passes
/// `result.min_distance` on as the pruning bound. The query between two shapes overwrites
/// `min_distance` instead of keeping the smaller value, so after a manager query it holds
/// the distance of the last pair evaluated, which need not be the smallest.
#[derive(Clone, Debug, Default)]
pub struct DistanceData {
    /// Request for each pair.
    pub request: DistanceRequest,
    /// Result of the pairs.
    pub result: DistanceResult,
    /// Whether the query can stop.
    pub done: bool,
}

impl DistanceData {
    /// Clears the result and `done`.
    pub fn clear(&mut self) {
        self.result.clear();
        self.done = false;
    }
}

/// Collision query of the default collision callback on one pair: adds the pair's
/// contacts to `data.result` and sets `data.done` once the result holds
/// `num_max_contacts` contacts. Returns `data.done`, which stops the manager's query.
///
/// # Errors
/// The errors of [`collide_objects`].
pub fn default_collision_function(
    o1: &CollisionObject<'_>,
    o2: &CollisionObject<'_>,
    data: &mut CollisionData,
) -> Result<bool, Error> {
    if data.done {
        return Ok(true);
    }
    collide_objects(o1, o2, &mut data.request, &mut data.result)?;
    if data.result.is_collision() && data.result.num_contacts() >= data.request.num_max_contacts {
        data.done = true;
    }
    Ok(data.done)
}

/// Distance query of the default distance callback on one pair: writes the pair's
/// distance into `data.result` and the pruning bound `dist`. Returns `true`, which stops
/// the manager's query, once the objects touch or overlap or `data.done` is set.
///
/// # Errors
/// The errors of [`distance_objects`].
pub fn default_distance_function(
    o1: &CollisionObject<'_>,
    o2: &CollisionObject<'_>,
    data: &mut DistanceData,
    dist: &mut f64,
) -> Result<bool, Error> {
    if data.done {
        *dist = data.result.min_distance;
        return Ok(true);
    }
    distance_objects(o1, o2, &mut data.request, &mut data.result)?;
    *dist = data.result.min_distance;
    if *dist <= 0.0 {
        return Ok(true);
    }
    Ok(data.done)
}

/// Collects every candidate pair the manager reports, in the order reported.
#[derive(Clone, Debug)]
pub struct CollisionCallBackCollect<O> {
    collision_pairs: Vec<(O, O)>,
    max_size: usize,
}

impl<O: Clone + PartialEq> CollisionCallBackCollect<O> {
    /// Collector reserving room for `max_size` pairs; more pairs are still collected.
    #[must_use]
    pub fn new(max_size: usize) -> Self {
        Self {
            collision_pairs: Vec::with_capacity(max_size),
            max_size,
        }
    }

    /// Number of collected pairs.
    #[must_use]
    pub fn num_collision_pairs(&self) -> usize {
        self.collision_pairs.len()
    }

    /// Collected pairs.
    #[must_use]
    pub fn get_collision_pairs(&self) -> &[(O, O)] {
        &self.collision_pairs
    }

    /// Whether the pair `(o1, o2)` was collected in this order.
    #[must_use]
    pub fn exist(&self, o1: &O, o2: &O) -> bool {
        self.collision_pairs.iter().any(|(a, b)| a == o1 && b == o2)
    }

    /// Number of pairs reserved at construction.
    #[must_use]
    pub fn max_size(&self) -> usize {
        self.max_size
    }
}

impl<O: Clone + PartialEq> CollisionCallBackBase<O> for CollisionCallBackCollect<O> {
    fn init(&mut self) {
        self.collision_pairs.clear();
    }

    fn collide(&mut self, o1: &O, o2: &O) -> bool {
        self.collision_pairs.push((o1.clone(), o2.clone()));
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_records_ordered_pairs() {
        let mut cb = CollisionCallBackCollect::new(4);
        assert_eq!(cb.max_size(), 4);
        assert!(!cb.collide(&1, &2));
        cb.collide(&3, &1);
        assert_eq!(cb.num_collision_pairs(), 2);
        assert!(cb.exist(&1, &2) && cb.exist(&3, &1) && !cb.exist(&2, &1));
        assert_eq!(cb.get_collision_pairs(), &[(1, 2), (3, 1)]);
        cb.init();
        assert_eq!(cb.num_collision_pairs(), 0);
    }

    #[test]
    fn default_functions_query_pairs() {
        use crate::collision::{CollisionGeometry, CollisionGeometryRef};
        use crate::math::{Transform3s, Vec3s};
        use crate::shape::Sphere;

        let sphere = Sphere::new(0.5);
        let mut geom = CollisionGeometry::default();
        geom.compute_local_aabb((&sphere).into()).unwrap();
        let at = |x: f64| {
            CollisionObject::new(
                CollisionGeometryRef::new(&sphere, &geom),
                Transform3s::from_translation(Vec3s::new(x, 0.0, 0.0)),
            )
        };
        let (a, b, c) = (at(0.0), at(0.8), at(3.0));

        let mut cd = CollisionData::default();
        assert!(!default_collision_function(&a, &c, &mut cd).unwrap());
        assert!(default_collision_function(&a, &b, &mut cd).unwrap());
        assert!(cd.done && cd.result.num_contacts() == 1);
        assert!(default_collision_function(&a, &c, &mut cd).unwrap());
        assert_eq!(
            cd.result.num_contacts(),
            1,
            "a done query runs no narrow phase"
        );

        let mut dd = DistanceData::default();
        let mut dist = f64::MAX;
        assert!(!default_distance_function(&a, &c, &mut dd, &mut dist).unwrap());
        assert!((dist - 2.0).abs() < 1e-12);
        assert!(default_distance_function(&a, &b, &mut dd, &mut dist).unwrap());
        assert!(dist <= 0.0);
        dd.done = true;
        assert!(default_distance_function(&a, &c, &mut dd, &mut dist).unwrap());
        assert_eq!(dist, dd.result.min_distance);
    }

    #[test]
    fn data_clear_resets_done() {
        let mut c = CollisionData {
            done: true,
            ..CollisionData::default()
        };
        c.clear();
        assert!(!c.done && !c.result.is_collision());
        let mut d = DistanceData {
            done: true,
            ..DistanceData::default()
        };
        d.clear();
        assert!(!d.done);
        assert!(d.result.min_distance > 1e300);
    }
}
