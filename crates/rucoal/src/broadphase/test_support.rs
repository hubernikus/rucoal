//! Axis-aligned box and random numbers for the broad phase tests.

use super::detail::hierarchy_tree::BoundingVolume;
use crate::math::Vec3s;

/// Minimal axis-aligned box with the merge the tree needs.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TestAabb {
    pub(crate) min_: Vec3s,
    pub(crate) max_: Vec3s,
}

impl Default for TestAabb {
    fn default() -> Self {
        Self {
            min_: Vec3s::repeat(f64::INFINITY),
            max_: Vec3s::repeat(f64::NEG_INFINITY),
        }
    }
}

impl TestAabb {
    pub(crate) fn new(min_: Vec3s, max_: Vec3s) -> Self {
        Self { min_, max_ }
    }

    pub(crate) fn around(center: Vec3s, radius: f64) -> Self {
        Self::new(
            center - Vec3s::repeat(radius),
            center + Vec3s::repeat(radius),
        )
    }
}

impl BoundingVolume for TestAabb {
    fn min(&self) -> &Vec3s {
        &self.min_
    }

    fn max(&self) -> &Vec3s {
        &self.max_
    }

    fn merge(&self, other: &Self) -> Self {
        Self::new(self.min_.inf(&other.min_), self.max_.sup(&other.max_))
    }
}

/// Seeded xorshift generator, so the tests need no dependency.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in [lo, hi).
    pub(crate) fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        #[expect(
            clippy::cast_precision_loss,
            reason = "53 random bits fit an f64 exactly"
        )]
        let unit = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        lo + (hi - lo) * unit
    }

    pub(crate) fn point(&mut self, half_extent: f64) -> Vec3s {
        Vec3s::new(
            self.uniform(-half_extent, half_extent),
            self.uniform(-half_extent, half_extent),
            self.uniform(-half_extent, half_extent),
        )
    }

    /// Box at a random centre in a cube of `half_extent`, with half sizes up to `max_half`.
    pub(crate) fn aabb(&mut self, half_extent: f64, max_half: f64) -> TestAabb {
        let c = self.point(half_extent);
        let h = Vec3s::new(
            self.uniform(0.01, max_half),
            self.uniform(0.01, max_half),
            self.uniform(0.01, max_half),
        );
        TestAabb::new(c - h, c + h)
    }
}
