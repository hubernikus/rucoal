//! Callbacks a broad phase manager calls on each pair of objects it could not cull.

/// Callback for the candidate pairs of a collision query.
pub trait CollisionCallBackBase<O> {
    /// Prepares the callback; the manager calls it before a query.
    fn init(&mut self) {}

    /// Handles a pair whose bounding volumes overlap. Returning `true` stops the query.
    fn collide(&mut self, o1: &O, o2: &O) -> bool;
}

/// Callback for the candidate pairs of a distance query.
pub trait DistanceCallBackBase<O> {
    /// Prepares the callback; the manager calls it before a query.
    fn init(&mut self) {}

    /// Handles a pair that may be closer than `dist`, the smallest distance so far in
    /// metres, which the callback updates. Returning `true` stops the query.
    fn distance(&mut self, o1: &O, o2: &O, dist: &mut f64) -> bool;
}
