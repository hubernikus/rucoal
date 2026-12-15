//! Random numbers and boxes for the broad phase tests.

use crate::bv::aabb::Aabb;
use crate::math::Vec3s;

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
    pub(crate) fn aabb(&mut self, half_extent: f64, max_half: f64) -> Aabb {
        let c = self.point(half_extent);
        let h = Vec3s::new(
            self.uniform(0.01, max_half),
            self.uniform(0.01, max_half),
            self.uniform(0.01, max_half),
        );
        Aabb::from_points(&(c - h), &(c + h))
    }
}
