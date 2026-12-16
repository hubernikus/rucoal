//! Requests, results and contacts of collision and distance queries.

use std::ops::{BitAnd, BitOr, BitXor, Not};

use super::collision_object::GeometryId;
use crate::Error;
use crate::math::{
    DUMMY_PRECISION, GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkInitialGuess,
    GjkVariant, SupportFuncGuess, Vec3s,
};
use crate::narrowphase::narrowphase_defaults::{
    EPA_DEFAULT_MAX_ITERATIONS, EPA_DEFAULT_TOLERANCE, GJK_DEFAULT_MAX_ITERATIONS,
    GJK_DEFAULT_TOLERANCE,
};

/// Marks an unset primitive index in [`Contact`] and [`DistanceResult`].
pub const NONE: i32 = -1;

fn nan_vec() -> Vec3s {
    Vec3s::repeat(f64::NAN)
}

/// CPU times of a query in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuTimes {
    /// Wall time in microseconds.
    pub wall: f64,
    /// User time in microseconds.
    pub user: f64,
    /// System time in microseconds.
    pub system: f64,
}

impl CpuTimes {
    /// Resets all times to zero.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Contact between two primitives.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Contact {
    /// First geometry, set by the collision query; not serialized.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub o1: Option<GeometryId>,
    /// Second geometry, set by the collision query; not serialized.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub o2: Option<GeometryId>,
    /// Primitive index in the first object, or [`NONE`].
    pub b1: i32,
    /// Primitive index in the second object, or [`NONE`].
    pub b2: i32,
    /// Contact normal, pointing from the first object to the second.
    pub normal: Vec3s,
    /// Nearest points on the first and second object.
    pub nearest_points: [Vec3s; 2],
    /// Contact position, midway between the nearest points.
    pub pos: Vec3s,
    /// Penetration depth in metres.
    pub penetration_depth: f64,
}

impl Default for Contact {
    fn default() -> Self {
        Self::with_indices(NONE, NONE)
    }
}

impl Contact {
    /// Contact of primitives `b1` and `b2` with unset geometry.
    #[must_use]
    pub fn with_indices(b1: i32, b2: i32) -> Self {
        Self {
            o1: None,
            o2: None,
            b1,
            b2,
            normal: nan_vec(),
            nearest_points: [nan_vec(); 2],
            pos: nan_vec(),
            penetration_depth: f64::MAX,
        }
    }

    /// Contact at `pos` with `normal` and `depth`; nearest points are `pos -/+ depth normal / 2`.
    #[must_use]
    pub fn new(b1: i32, b2: i32, pos: Vec3s, normal: Vec3s, depth: f64) -> Self {
        Self {
            o1: None,
            o2: None,
            b1,
            b2,
            normal,
            nearest_points: [pos - (depth * normal / 2.0), pos + (depth * normal / 2.0)],
            pos,
            penetration_depth: depth,
        }
    }

    /// Contact from the nearest points `p1` and `p2`; `pos` is their midpoint.
    #[must_use]
    pub fn from_points(b1: i32, b2: i32, p1: Vec3s, p2: Vec3s, normal: Vec3s, depth: f64) -> Self {
        Self {
            o1: None,
            o2: None,
            b1,
            b2,
            normal,
            nearest_points: [p1, p2],
            pos: (p1 + p2) / 2.0,
            penetration_depth: depth,
        }
    }

    /// Penetration depth minus the request's security margin.
    #[must_use]
    pub fn distance_to_collision(&self, request: &CollisionRequest) -> f64 {
        self.penetration_depth - request.security_margin
    }
}

/// Options shared by collision and distance requests.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QueryRequest {
    /// Initial guess of GJK.
    pub gjk_initial_guess: GjkInitialGuess,
    /// Deprecated: use `gjk_initial_guess` instead.
    pub enable_cached_gjk_guess: bool,
    /// Cached GJK direction, updated by [`QueryRequest::update_guess`].
    pub cached_gjk_guess: Vec3s,
    /// Cached support function warm starts.
    pub cached_support_func_guess: SupportFuncGuess,
    /// Maximum GJK iterations.
    pub gjk_max_iterations: usize,
    /// GJK tolerance.
    pub gjk_tolerance: f64,
    /// GJK variant.
    pub gjk_variant: GjkVariant,
    /// GJK convergence criterion.
    pub gjk_convergence_criterion: GjkConvergenceCriterion,
    /// Whether the convergence criterion is relative or absolute.
    pub gjk_convergence_criterion_type: GjkConvergenceCriterionType,
    /// Maximum EPA iterations.
    pub epa_max_iterations: usize,
    /// EPA tolerance.
    pub epa_tolerance: f64,
    /// Measure the time of the query.
    pub enable_timings: bool,
    /// Distance below which shapes count as colliding.
    pub collision_distance_threshold: f64,
}

impl Default for QueryRequest {
    fn default() -> Self {
        Self {
            gjk_initial_guess: GjkInitialGuess::DefaultGuess,
            enable_cached_gjk_guess: false,
            cached_gjk_guess: Vec3s::x(),
            cached_support_func_guess: SupportFuncGuess::zeros(),
            gjk_max_iterations: GJK_DEFAULT_MAX_ITERATIONS,
            gjk_tolerance: GJK_DEFAULT_TOLERANCE,
            gjk_variant: GjkVariant::DefaultGJK,
            gjk_convergence_criterion: GjkConvergenceCriterion::Default,
            gjk_convergence_criterion_type: GjkConvergenceCriterionType::Relative,
            epa_max_iterations: EPA_DEFAULT_MAX_ITERATIONS,
            epa_tolerance: EPA_DEFAULT_TOLERANCE,
            enable_timings: false,
            collision_distance_threshold: DUMMY_PRECISION,
        }
    }
}

impl QueryRequest {
    /// Copies the cached guesses of `result` when cached guesses are enabled.
    pub fn update_guess(&mut self, result: &QueryResult) {
        if self.gjk_initial_guess == GjkInitialGuess::CachedGuess || self.enable_cached_gjk_guess {
            self.cached_gjk_guess = result.cached_gjk_guess;
            self.cached_support_func_guess = result.cached_support_func_guess;
        }
    }
}

/// Output shared by collision and distance results.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QueryResult {
    /// GJK direction to warm-start the next query.
    pub cached_gjk_guess: Vec3s,
    /// Support function warm starts for the next query.
    pub cached_support_func_guess: SupportFuncGuess,
    /// Time of the query.
    pub timings: CpuTimes,
}

impl Default for QueryResult {
    fn default() -> Self {
        Self {
            cached_gjk_guess: Vec3s::zeros(),
            cached_support_func_guess: SupportFuncGuess::repeat(-1),
            timings: CpuTimes::default(),
        }
    }
}

/// Bit flags of a collision request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CollisionRequestFlag(pub i32);

impl CollisionRequestFlag {
    /// Compute contacts.
    pub const CONTACT: Self = Self(0x00001);
    /// Compute a distance lower bound (deprecated: always computed).
    pub const DISTANCE_LOWER_BOUND: Self = Self(0x00002);
    /// No request.
    pub const NO_REQUEST: Self = Self(0x01000);

    const fn has(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl BitOr for CollisionRequestFlag {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for CollisionRequestFlag {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitXor for CollisionRequestFlag {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl Not for CollisionRequestFlag {
    type Output = Self;
    fn not(self) -> Self {
        Self(!self.0)
    }
}

/// Collision query options.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CollisionRequest {
    /// Options shared with distance requests.
    pub query: QueryRequest,
    /// Maximum number of contacts to report.
    pub num_max_contacts: usize,
    /// Compute contact points.
    pub enable_contact: bool,
    /// Deprecated: a lower bound on the distance is always computed.
    pub enable_distance_lower_bound: bool,
    /// Distance below which objects count as colliding, in metres.
    pub security_margin: f64,
    /// Distance below which bounding volumes are broken down, in metres.
    pub break_distance: f64,
    /// Distance above which the distance lower bound is not computed precisely, in metres.
    pub distance_upper_bound: f64,
}

impl Default for CollisionRequest {
    fn default() -> Self {
        Self {
            enable_contact: true,
            ..Self::with_flag(CollisionRequestFlag(0), 1)
        }
    }
}

impl CollisionRequest {
    /// Request with the features in `flag` and up to `num_max_contacts` contacts.
    #[must_use]
    pub fn with_flag(flag: CollisionRequestFlag, num_max_contacts: usize) -> Self {
        Self {
            query: QueryRequest::default(),
            num_max_contacts,
            enable_contact: flag.has(CollisionRequestFlag::CONTACT),
            enable_distance_lower_bound: flag.has(CollisionRequestFlag::DISTANCE_LOWER_BOUND),
            security_margin: 0.0,
            break_distance: 1e-3,
            distance_upper_bound: f64::MAX,
        }
    }

    /// True once `result` holds `num_max_contacts` contacts.
    #[must_use]
    pub fn is_satisfied(&self, result: &CollisionResult) -> bool {
        result.is_collision() && self.num_max_contacts <= result.num_contacts()
    }
}

/// Collision query output.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CollisionResult {
    /// Output shared with distance results.
    pub query: QueryResult,
    contacts: Vec<Contact>,
    /// Lower bound on the distance between the objects, in metres.
    pub distance_lower_bound: f64,
    /// Normal of the nearest points when not colliding.
    pub normal: Vec3s,
    /// Nearest points when not colliding.
    pub nearest_points: [Vec3s; 2],
}

impl Default for CollisionResult {
    fn default() -> Self {
        Self {
            query: QueryResult::default(),
            contacts: Vec::new(),
            distance_lower_bound: f64::MAX,
            normal: nan_vec(),
            nearest_points: [nan_vec(); 2],
        }
    }
}

const NO_CONTACT: Error =
    Error::InvalidArgument("The number of contacts is zero. No Contact can be returned.");

impl CollisionResult {
    /// Lowers the distance lower bound to `distance_lower_bound` if smaller.
    pub const fn update_distance_lower_bound(&mut self, distance_lower_bound: f64) {
        if distance_lower_bound < self.distance_lower_bound {
            self.distance_lower_bound = distance_lower_bound;
        }
    }

    /// Appends a contact.
    pub fn add_contact(&mut self, c: Contact) {
        self.contacts.push(c);
    }

    /// True if any contact was found.
    #[must_use]
    pub const fn is_collision(&self) -> bool {
        !self.contacts.is_empty()
    }

    /// Number of contacts.
    #[must_use]
    pub const fn num_contacts(&self) -> usize {
        self.contacts.len()
    }

    /// Contact `i`, or the last one if `i` is out of range.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if there are no contacts.
    pub fn contact(&self, i: usize) -> Result<&Contact, Error> {
        self.contacts
            .get(i)
            .or(self.contacts.last())
            .ok_or(NO_CONTACT)
    }

    /// Replaces contact `i`, or the last one if `i` is out of range.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if there are no contacts.
    pub fn set_contact(&mut self, i: usize, c: Contact) -> Result<(), Error> {
        let last = self.contacts.len().checked_sub(1).ok_or(NO_CONTACT)?;
        self.contacts[i.min(last)] = c;
        Ok(())
    }

    /// All contacts.
    #[must_use]
    pub fn contacts(&self) -> &[Contact] {
        &self.contacts
    }

    /// Sets the geometries of the contacts from index `first` on.
    pub(crate) fn set_contact_objects(&mut self, first: usize, o1: GeometryId, o2: GeometryId) {
        for c in &mut self.contacts[first..] {
            c.o1 = Some(o1);
            c.o2 = Some(o2);
        }
    }

    /// Reverses the object order of every contact: swaps the geometries, primitive
    /// indices and nearest points and flips the normal.
    pub fn swap_objects(&mut self) {
        for c in &mut self.contacts {
            std::mem::swap(&mut c.o1, &mut c.o2);
            std::mem::swap(&mut c.b1, &mut c.b2);
            c.nearest_points.swap(0, 1);
            c.normal *= -1.0;
        }
    }

    /// Resets to the default result, keeping the cached guesses.
    pub fn clear(&mut self) {
        self.distance_lower_bound = f64::MAX;
        self.contacts.clear();
        self.query.timings.clear();
        self.nearest_points = [nan_vec(); 2];
        self.normal = nan_vec();
    }
}

/// Compares contacts, lower bound, nearest points and normal, not the cached guesses
/// or timings.
impl PartialEq for CollisionResult {
    fn eq(&self, other: &Self) -> bool {
        self.contacts == other.contacts
            && self.distance_lower_bound == other.distance_lower_bound
            && self.nearest_points == other.nearest_points
            && self.normal == other.normal
    }
}

/// Lowers the distance lower bound of `res` to `sqrt(sqr_dist_lower_bound)` unless it
/// already shows a collision.
pub fn update_distance_lower_bound_from_bv(res: &mut CollisionResult, sqr_dist_lower_bound: f64) {
    if res.distance_lower_bound <= 0.0 {
        return;
    }
    let new_dlb = sqr_dist_lower_bound.sqrt();
    if new_dlb < res.distance_lower_bound {
        res.distance_lower_bound = new_dlb;
    }
}

/// Lowers the distance lower bound of `res` to `distance` and stores its nearest points
/// and normal.
pub fn update_distance_lower_bound_from_leaf(
    res: &mut CollisionResult,
    distance: f64,
    p0: Vec3s,
    p1: Vec3s,
    normal: Vec3s,
) {
    if distance < res.distance_lower_bound {
        res.distance_lower_bound = distance;
        res.nearest_points = [p0, p1];
        res.normal = normal;
    }
}

/// Distance query options.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DistanceRequest {
    /// Options shared with collision requests.
    pub query: QueryRequest,
    /// Deprecated: nearest points are always computed.
    pub enable_nearest_points: bool,
    /// Compute the signed distance (penetration depth) when colliding.
    pub enable_signed_distance: bool,
    /// Relative error, between 0 and 1.
    pub rel_err: f64,
    /// Absolute error in metres.
    pub abs_err: f64,
}

impl Default for DistanceRequest {
    fn default() -> Self {
        Self::new(true, true, 0.0, 0.0)
    }
}

impl DistanceRequest {
    /// Request with the given options and default [`QueryRequest`] options.
    #[must_use]
    pub fn new(
        enable_nearest_points: bool,
        enable_signed_distance: bool,
        rel_err: f64,
        abs_err: f64,
    ) -> Self {
        Self {
            query: QueryRequest::default(),
            enable_nearest_points,
            enable_signed_distance,
            rel_err,
            abs_err,
        }
    }

    /// True once the objects are found colliding.
    #[must_use]
    pub fn is_satisfied(&self, result: &DistanceResult) -> bool {
        result.min_distance <= 0.0
    }
}

/// Distance query output.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DistanceResult {
    /// Output shared with collision results.
    pub query: QueryResult,
    /// Minimum distance in metres; negative when penetrating.
    pub min_distance: f64,
    /// Normal from the first to the second nearest point.
    pub normal: Vec3s,
    /// Nearest points on the first and second object.
    pub nearest_points: [Vec3s; 2],
    /// First geometry, set by the distance query; not serialized.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub o1: Option<GeometryId>,
    /// Second geometry, set by the distance query; not serialized.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub o2: Option<GeometryId>,
    /// Primitive index in the first object, or [`NONE`].
    pub b1: i32,
    /// Primitive index in the second object, or [`NONE`].
    pub b2: i32,
}

impl Default for DistanceResult {
    fn default() -> Self {
        Self::new(f64::MAX)
    }
}

impl DistanceResult {
    /// Result with `min_distance` and nothing else set.
    #[must_use]
    pub fn new(min_distance: f64) -> Self {
        Self {
            query: QueryResult::default(),
            min_distance,
            normal: nan_vec(),
            nearest_points: [nan_vec(); 2],
            o1: None,
            o2: None,
            b1: NONE,
            b2: NONE,
        }
    }

    /// Takes `distance` and the primitive indices if `distance` is smaller.
    pub const fn update(&mut self, distance: f64, b1: i32, b2: i32) {
        if self.min_distance > distance {
            self.min_distance = distance;
            self.b1 = b1;
            self.b2 = b2;
        }
    }

    /// Takes `distance`, the primitive indices, nearest points and normal if `distance` is smaller.
    pub fn update_with_points(
        &mut self,
        distance: f64,
        b1: i32,
        b2: i32,
        p1: Vec3s,
        p2: Vec3s,
        normal: Vec3s,
    ) {
        if self.min_distance > distance {
            self.min_distance = distance;
            self.b1 = b1;
            self.b2 = b2;
            self.nearest_points = [p1, p2];
            self.normal = normal;
        }
    }

    /// Takes the distance data of `other` if its distance is smaller.
    pub fn update_from(&mut self, other: &Self) {
        if self.min_distance > other.min_distance {
            self.min_distance = other.min_distance;
            self.o1 = other.o1;
            self.o2 = other.o2;
            self.b1 = other.b1;
            self.b2 = other.b2;
            self.nearest_points = other.nearest_points;
            self.normal = other.normal;
        }
    }

    /// Resets to the default result, keeping the cached guesses.
    pub fn clear(&mut self) {
        self.min_distance = f64::MAX;
        self.o1 = None;
        self.o2 = None;
        self.b1 = NONE;
        self.b2 = NONE;
        self.nearest_points = [nan_vec(); 2];
        self.normal = nan_vec();
        self.query.timings.clear();
    }
}

/// Compares the distance data, not the cached guesses or timings.
impl PartialEq for DistanceResult {
    fn eq(&self, other: &Self) -> bool {
        self.min_distance == other.min_distance
            && self.nearest_points == other.nearest_points
            && self.normal == other.normal
            && self.o1 == other.o1
            && self.o2 == other.o2
            && self.b1 == other.b1
            && self.b2 == other.b2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_nan(v: &Vec3s) -> bool {
        v.iter().all(|x| x.is_nan())
    }

    #[test]
    fn contact_defaults_match_coal() {
        let c = Contact::default();
        assert_eq!((c.b1, c.b2), (NONE, NONE));
        assert_eq!(c.penetration_depth, f64::MAX);
        assert!(is_nan(&c.normal) && is_nan(&c.pos));
        assert!(c.nearest_points.iter().all(is_nan));
    }

    #[test]
    fn contact_constructors_place_nearest_points() {
        let n = Vec3s::z();
        let c = Contact::new(1, 2, Vec3s::zeros(), n, 0.2);
        assert_eq!(
            c.nearest_points,
            [Vec3s::new(0.0, 0.0, -0.1), Vec3s::new(0.0, 0.0, 0.1)]
        );
        let d = Contact::from_points(1, 2, c.nearest_points[0], c.nearest_points[1], n, 0.2);
        assert_eq!(d, c);
        let request = CollisionRequest {
            security_margin: 0.05,
            ..CollisionRequest::default()
        };
        assert!((c.distance_to_collision(&request) - 0.15).abs() < 1e-15);
    }

    #[test]
    fn query_request_defaults_match_coal() {
        let q = QueryRequest::default();
        assert_eq!(q.gjk_max_iterations, 128);
        assert_eq!(q.epa_max_iterations, 64);
        assert_eq!((q.gjk_tolerance, q.epa_tolerance), (1e-6, 1e-6));
        assert_eq!(q.cached_gjk_guess, Vec3s::x());
        assert_eq!(q.cached_support_func_guess, SupportFuncGuess::zeros());
        assert_eq!(q.collision_distance_threshold, 1e-12);
        assert!(!q.enable_timings && !q.enable_cached_gjk_guess);
    }

    #[test]
    fn update_guess_only_when_cached() {
        let result = QueryResult {
            cached_gjk_guess: Vec3s::y(),
            ..QueryResult::default()
        };
        let mut q = QueryRequest::default();
        q.update_guess(&result);
        assert_eq!(q.cached_gjk_guess, Vec3s::x());
        q.gjk_initial_guess = GjkInitialGuess::CachedGuess;
        q.update_guess(&result);
        assert_eq!(q.cached_gjk_guess, Vec3s::y());
        assert_eq!(q.cached_support_func_guess, SupportFuncGuess::repeat(-1));
    }

    #[test]
    fn collision_request_defaults_and_flags() {
        let r = CollisionRequest::default();
        assert_eq!(r.num_max_contacts, 1);
        assert!(r.enable_contact && !r.enable_distance_lower_bound);
        assert_eq!((r.security_margin, r.break_distance), (0.0, 1e-3));
        assert_eq!(r.distance_upper_bound, f64::MAX);
        let flag = CollisionRequestFlag::CONTACT | CollisionRequestFlag::DISTANCE_LOWER_BOUND;
        let f = CollisionRequest::with_flag(flag, 4);
        assert!(f.enable_contact && f.enable_distance_lower_bound);
        assert_eq!(f.num_max_contacts, 4);
        let none = CollisionRequest::with_flag(CollisionRequestFlag::NO_REQUEST, 1);
        assert!(!none.enable_contact && !none.enable_distance_lower_bound);
        assert_eq!(
            flag & CollisionRequestFlag::CONTACT,
            CollisionRequestFlag::CONTACT
        );
        assert_eq!(
            flag ^ CollisionRequestFlag::CONTACT,
            CollisionRequestFlag::DISTANCE_LOWER_BOUND
        );
        assert_eq!((!flag & CollisionRequestFlag::CONTACT).0, 0);
    }

    #[test]
    fn collision_result_contacts() {
        let mut res = CollisionResult::default();
        assert_eq!(res.distance_lower_bound, f64::MAX);
        assert!(!res.is_collision());
        assert_eq!(res.contact(0), Err(NO_CONTACT));
        assert_eq!(res.set_contact(0, Contact::default()), Err(NO_CONTACT));
        let request = CollisionRequest::default();
        assert!(!request.is_satisfied(&res));
        res.add_contact(Contact::with_indices(0, 1));
        res.add_contact(Contact::with_indices(2, 3));
        assert!(request.is_satisfied(&res));
        assert_eq!(res.contact(7).map(|c| c.b1), Ok(2));
        res.set_contact(9, Contact::with_indices(4, 5)).unwrap();
        assert_eq!(res.contacts()[1].b2, 5);
        res.update_distance_lower_bound(0.5);
        res.update_distance_lower_bound(0.7);
        assert_eq!(res.distance_lower_bound, 0.5);
        res.query.timings.wall = 1.0;
        res.clear();
        assert_eq!(res.num_contacts(), 0);
        assert_eq!(res.distance_lower_bound, f64::MAX);
        assert_eq!(res.query.timings, CpuTimes::default());
    }

    #[test]
    fn result_equality_ignores_query_output() {
        let finite = |mut r: DistanceResult| {
            r.normal = Vec3s::z();
            r.nearest_points = [Vec3s::x(), Vec3s::y()];
            r
        };
        let a = finite(DistanceResult::new(1.0));
        let mut b = a;
        b.query.cached_gjk_guess = Vec3s::y();
        b.query.timings.wall = 3.0;
        assert_eq!(a, b);
        b.b2 = 7;
        assert_ne!(a, b);
        // NaN defaults compare unequal, as in the reference.
        assert_ne!(DistanceResult::default(), DistanceResult::default());

        let mut c = CollisionResult::default();
        update_distance_lower_bound_from_leaf(&mut c, 0.3, Vec3s::x(), Vec3s::y(), Vec3s::z());
        let mut d = c.clone();
        d.query.timings.user = 1.0;
        assert_eq!(c, d);
        d.add_contact(Contact::new(0, 0, Vec3s::zeros(), Vec3s::z(), 0.1));
        assert_ne!(c, d);
    }

    #[test]
    fn distance_lower_bound_updates() {
        let mut res = CollisionResult::default();
        update_distance_lower_bound_from_bv(&mut res, 0.25);
        assert_eq!(res.distance_lower_bound, 0.5);
        update_distance_lower_bound_from_bv(&mut res, 1.0);
        assert_eq!(res.distance_lower_bound, 0.5);
        update_distance_lower_bound_from_leaf(&mut res, 0.6, Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert!(is_nan(&res.normal));
        update_distance_lower_bound_from_leaf(&mut res, -0.1, Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert_eq!(
            (res.distance_lower_bound, res.normal, res.nearest_points),
            (-0.1, Vec3s::z(), [Vec3s::x(), Vec3s::y()])
        );
        // A collision found so far is never raised again by a bounding volume.
        update_distance_lower_bound_from_bv(&mut res, 0.0);
        assert_eq!(res.distance_lower_bound, -0.1);
    }

    #[test]
    fn distance_request_defaults_and_satisfaction() {
        let r = DistanceRequest::default();
        assert!(r.enable_nearest_points && r.enable_signed_distance);
        assert_eq!((r.rel_err, r.abs_err), (0.0, 0.0));
        assert!(!r.is_satisfied(&DistanceResult::new(0.1)));
        assert!(r.is_satisfied(&DistanceResult::new(0.0)));
    }

    #[test]
    fn distance_result_updates_keep_minimum() {
        let mut res = DistanceResult::default();
        assert_eq!((res.min_distance, res.b1, res.b2), (f64::MAX, NONE, NONE));
        assert!(is_nan(&res.normal));
        res.update(1.0, 3, 4);
        res.update(2.0, 5, 6);
        assert_eq!((res.min_distance, res.b1, res.b2), (1.0, 3, 4));
        res.update_with_points(0.5, 1, 1, Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert_eq!(res.nearest_points, [Vec3s::x(), Vec3s::y()]);
        let mut other = DistanceResult::new(0.25);
        other.normal = -Vec3s::z();
        res.update_from(&other);
        assert_eq!((res.min_distance, res.normal), (0.25, -Vec3s::z()));
        res.clear();
        assert_eq!(res.min_distance, f64::MAX);
        assert!(res.nearest_points.iter().all(is_nan));
    }
}
