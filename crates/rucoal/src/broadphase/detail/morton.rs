//! Morton codes: interleave the bits of quantised coordinates so that sorting by code
//! groups points that are close in space.

use crate::math::Vec3s;

/// Scales `x` in [0, 1] to an integer in [0, n - 1]; values outside clamp to the range.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "`as` saturates negative and NaN values to 0, the bottom of the range"
)]
fn quantize(x: f64, n: u32) -> u32 {
    ((x * f64::from(n)) as u32).min(n - 1)
}

/// 30 bit Morton code interleaving the low 10 bits of `x`, `y` and `z` (x lowest).
#[must_use]
pub fn morton_code(mut x: u32, mut y: u32, mut z: u32) -> u32 {
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;

    y = (y | (y << 16)) & 0x0300_00FF;
    y = (y | (y << 8)) & 0x0300_F00F;
    y = (y | (y << 4)) & 0x030C_30C3;
    y = (y | (y << 2)) & 0x0924_9249;

    z = (z | (z << 16)) & 0x0300_00FF;
    z = (z | (z << 8)) & 0x0300_F00F;
    z = (z | (z << 4)) & 0x030C_30C3;
    z = (z | (z << 2)) & 0x0924_9249;

    x | (y << 1) | (z << 2)
}

/// Maps points of a bounding box to 30 bit Morton codes, 10 bits per axis.
#[derive(Clone, Copy, Debug)]
pub struct MortonFunctor {
    base: Vec3s,
    inv: Vec3s,
}

impl MortonFunctor {
    /// Number of bits of a code.
    pub const BITS: i32 = 30;

    /// Coder for points in the box from `min` to `max`.
    #[must_use]
    pub fn new(min: &Vec3s, max: &Vec3s) -> Self {
        Self {
            base: *min,
            inv: Vec3s::new(
                1.0 / (max[0] - min[0]),
                1.0 / (max[1] - min[1]),
                1.0 / (max[2] - min[2]),
            ),
        }
    }

    /// Morton code of `point`.
    #[must_use]
    pub fn code(&self, point: &Vec3s) -> u32 {
        let x = quantize((point[0] - self.base[0]) * self.inv[0], 1024);
        let y = quantize((point[1] - self.base[1]) * self.inv[1], 1024);
        let z = quantize((point[2] - self.base[2]) * self.inv[2], 1024);
        morton_code(x, y, z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaves_bits() {
        assert_eq!(morton_code(1, 0, 0), 0b001);
        assert_eq!(morton_code(0, 1, 0), 0b010);
        assert_eq!(morton_code(0, 0, 1), 0b100);
        assert_eq!(morton_code(0b11, 0, 0), 0b1001);
        assert_eq!(morton_code(1023, 1023, 1023), (1 << 30) - 1);
    }

    #[test]
    fn quantizes_and_clamps() {
        assert_eq!(quantize(0.5, 1024), 512);
        assert_eq!(quantize(1.0, 1024), 1023);
        assert_eq!(quantize(-0.1, 1024), 0);
        assert_eq!(quantize(f64::NAN, 1024), 0);
    }

    #[test]
    fn codes_box_corners() {
        let coder = MortonFunctor::new(&Vec3s::new(-1.0, 0.0, 2.0), &Vec3s::new(1.0, 4.0, 3.0));
        assert_eq!(MortonFunctor::BITS, 30);
        assert_eq!(coder.code(&Vec3s::new(-1.0, 0.0, 2.0)), 0);
        assert_eq!(coder.code(&Vec3s::new(1.0, 4.0, 3.0)), (1 << 30) - 1);
        assert_eq!(
            coder.code(&Vec3s::new(0.0, 0.0, 2.0)),
            morton_code(512, 0, 0)
        );
    }
}
