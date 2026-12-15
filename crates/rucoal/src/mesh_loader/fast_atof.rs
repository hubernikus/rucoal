//! Decimal number parsing of the text mesh formats.
//!
//! Port of assimp's `fast_atof.h`. It is not correctly rounded: the integer and the
//! fractional digits are converted separately and summed in single precision, so about a
//! quarter of all values end one unit in the last place away from the nearest `f32`.
//! Meshes must read exactly as the reference loader reads them, so the rounding is kept.
//!
//! Copyright (c) 2006-2026, assimp team; BSD-3-Clause, see `THIRD_PARTY_NOTICES` at the repository root.

/// Powers of ten for the fractional digits, indexed by their count.
const FRACTION_SCALE: [f64; 16] = [
    0.0,
    0.1,
    0.01,
    0.001,
    0.0001,
    0.00001,
    0.000_001,
    0.000_000_1,
    0.000_000_01,
    0.000_000_001,
    0.000_000_000_1,
    0.000_000_000_01,
    0.000_000_000_001,
    0.000_000_000_000_1,
    0.000_000_000_000_01,
    0.000_000_000_000_001,
];

/// Fractional digits that are read; later ones are skipped.
const RELEVANT_DECIMALS: u32 = 15;

/// Byte at `i`, or NUL past the end, as the NUL-terminated buffers of the importers read.
pub(super) fn at(s: &[u8], i: usize) -> u8 {
    s.get(i).copied().unwrap_or(0)
}

/// `s` from `i` up to its first NUL, with non-printable bytes replaced by `?`.
fn printable(s: &[u8], i: usize) -> String {
    s.get(i..)
        .unwrap_or_default()
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| {
            if c.is_ascii_graphic() || c == b' ' {
                char::from(c)
            } else {
                '?'
            }
        })
        .collect()
}

/// True if `s` holds `word` at `i`, ignoring ASCII case.
pub(super) fn starts_with_ignore_case(s: &[u8], i: usize, word: &[u8]) -> bool {
    s.get(i..i + word.len())
        .is_some_and(|w| w.eq_ignore_ascii_case(word))
}

/// Reads decimal digits at `*pos` into an integer and moves `*pos` past them.
///
/// With `max_digits`, stops after that many digits, skips the rest, and otherwise stores the
/// number of digits read in it. On overflow the value is 0 and `*pos` stays put.
fn strtoul10_64(s: &[u8], pos: &mut usize, max_digits: Option<&mut u32>) -> Result<u64, String> {
    let mut i = *pos;
    if !at(s, i).is_ascii_digit() {
        return Err(format!(
            "The string \"{}\" cannot be converted into a value.",
            printable(s, i)
        ));
    }
    let mut digits = 0;
    let mut value: u64 = 0;
    while at(s, i).is_ascii_digit() {
        let new_value = value
            .wrapping_mul(10)
            .wrapping_add(u64::from(at(s, i) - b'0'));
        if new_value < value {
            return Ok(0);
        }
        value = new_value;
        i += 1;
        digits += 1;
        if max_digits.as_deref() == Some(&digits) {
            while at(s, i).is_ascii_digit() {
                i += 1;
            }
            *pos = i;
            return Ok(value);
        }
    }
    *pos = i;
    if let Some(max) = max_digits {
        *max = digits;
    }
    Ok(value)
}

/// Reads a real number at `*pos` and moves `*pos` past it.
///
/// Accepts an optional sign, `nan`, `inf`, `infinity`, digits with a `.` or `,` decimal
/// separator, and an exponent. Text after the number is left unread.
#[expect(
    clippy::cast_precision_loss,
    reason = "the integer parts are rounded to f32 and f64 like the reference parser"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the fraction is rounded to f32 like the reference parser"
)]
pub(super) fn fast_atoreal_move(s: &[u8], pos: &mut usize) -> Result<f32, String> {
    let mut i = *pos;
    let negative = at(s, i) == b'-';
    if negative || at(s, i) == b'+' {
        i += 1;
    }
    if starts_with_ignore_case(s, i, b"nan") {
        *pos = i + 3;
        return Ok(f32::NAN);
    }
    if starts_with_ignore_case(s, i, b"inf") {
        i += 3;
        if starts_with_ignore_case(s, i, b"inity") {
            i += 5;
        }
        *pos = i;
        return Ok(if negative {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        });
    }
    let is_separator = |c: u8| c == b'.' || c == b',';
    if !(at(s, i).is_ascii_digit() || is_separator(at(s, i)) && at(s, i + 1).is_ascii_digit()) {
        return Err(format!(
            "Cannot parse string \"{}\" as a real number: does not start with digit or decimal \
             point followed by digit.",
            printable(s, i)
        ));
    }
    let mut f = 0.0_f32;
    if !is_separator(at(s, i)) {
        f = strtoul10_64(s, &mut i, None)? as f32;
    }
    if is_separator(at(s, i)) && at(s, i + 1).is_ascii_digit() {
        i += 1;
        let mut digits = RELEVANT_DECIMALS;
        let fraction = strtoul10_64(s, &mut i, Some(&mut digits))? as f64;
        f += (fraction * FRACTION_SCALE[digits as usize]) as f32;
    } else if at(s, i) == b'.' {
        i += 1;
    }
    if at(s, i) == b'e' || at(s, i) == b'E' {
        i += 1;
        let negative_exponent = at(s, i) == b'-';
        if negative_exponent || at(s, i) == b'+' {
            i += 1;
        }
        let mut exponent = strtoul10_64(s, &mut i, None)? as f32;
        if negative_exponent {
            exponent = -exponent;
        }
        f *= 10.0_f32.powf(exponent);
    }
    if negative {
        f = -f;
    }
    *pos = i;
    Ok(f)
}

/// Reads a real number from the start of `s`, ignoring what follows it.
pub(super) fn fast_atof(s: &[u8]) -> Result<f32, String> {
    fast_atoreal_move(s, &mut 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> f32 {
        fast_atof(s.as_bytes()).unwrap_or(f32::MAX)
    }

    #[test]
    fn reads_plain_numbers() {
        assert_eq!(parse("0").to_bits(), 0.0_f32.to_bits());
        assert_eq!(parse("-2.5").to_bits(), (-2.5_f32).to_bits());
        assert_eq!(parse("+.5").to_bits(), 0.5_f32.to_bits());
        assert_eq!(parse("1,5").to_bits(), 1.5_f32.to_bits());
        assert_eq!(parse("3.").to_bits(), 3.0_f32.to_bits());
        assert_eq!(parse("1e3").to_bits(), 1000.0_f32.to_bits());
        assert_eq!(parse("25E-1").to_bits(), 2.5_f32.to_bits());
        assert_eq!(parse("7abc").to_bits(), 7.0_f32.to_bits());
    }

    #[test]
    fn reads_special_values() {
        assert!(parse("nan").is_nan());
        assert!(parse("-NaN").is_nan());
        assert_eq!(parse("-inf").to_bits(), f32::NEG_INFINITY.to_bits());
        let mut pos = 0;
        let v = fast_atoreal_move(b"Infinity 1", &mut pos);
        assert_eq!(v, Ok(f32::INFINITY));
        assert_eq!(pos, 8);
    }

    #[test]
    fn keeps_the_reference_rounding() {
        // Values the reference loader reads one ulp away from the nearest f32.
        // The nearest f32 values are 0xbdc3_55c7 and 0xb33b_f62e.
        assert_eq!(parse("-95378450242351957e-18").to_bits(), 0xbdc3_55c8);
        assert_eq!(parse("-4.37632297e-08").to_bits(), 0xb33b_f62d);
        // Only 15 fractional digits count.
        assert_eq!(parse("0.1234567890123456789"), parse("0.123456789012345"));
    }

    #[test]
    fn rejects_non_numbers() {
        assert!(fast_atof(b"x 1").is_err_and(|e| e.starts_with("Cannot parse string \"x 1\"")));
        assert!(fast_atof(b"1e+").is_err());
        assert!(fast_atof(b".").is_err());
    }

    #[test]
    fn overflowing_integers_read_as_zero() {
        let mut pos = 0;
        assert_eq!(
            fast_atoreal_move(b"99999999999999999999", &mut pos),
            Ok(0.0)
        );
        assert_eq!(pos, 0);
    }
}
