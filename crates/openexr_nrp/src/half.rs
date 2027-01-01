//! IEEE 754 binary16 ("half") conversions as OpenEXRCore performs them.
//!
//! OpenEXRCore uses two pairs of conversions between 16-bit half-precision floats (represented
//! by their raw 16-bit IEEE 754 bit pattern in a `u16`) and `f32`:
//!
//! - [`half_to_float`] and [`float_to_half`]: Imath's scalar conversions, which preserve a
//!   NaN's payload bits (setting the lowest payload bit when truncation would make a NaN look
//!   like infinity).
//! - [`f16c_to_float`] and [`f16c_to_half`]: x86 F16C's `vcvtph2ps` and `vcvtps2ph`
//!   (round-to-nearest-even), which quiet any NaN operand while keeping the upper bits of its
//!   payload.

/// A NaN with its quiet bit set, as an x86 instruction passes one on.
#[inline]
pub(crate) const fn quiet(x: f32) -> f32 {
    f32::from_bits(x.to_bits() | 0x0040_0000)
}

/// Converts a 16-bit half (`h`, raw IEEE 754 binary16 bits) to `f32` as OpenEXRCore and Imath
/// do (`imath_half_to_float`): exact, with any NaN keeping its signalling/quiet bit and payload.
#[must_use]
#[inline]
pub const fn half_to_float(h: u16) -> f32 {
    HALF_TO_FLOAT[h as usize]
}

/// Every half as a float, worked out when the crate is compiled.
static HALF_TO_FLOAT: [f32; 65536] = {
    let mut table = [0.0; 65536];
    let mut h = 0;
    while h < 65536 {
        table[h] = f32::from_bits(half_to_float_bits(h as u16));
        h += 1;
    }
    table
};

/// The bits of the float a half is.
const fn half_to_float_bits(h: u16) -> u32 {
    let h = h as u32;
    let sign = (h >> 15) << 31;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;
    if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else if exp != 0 {
        sign | ((exp + 112) << 23) | (mant << 13)
    } else if mant != 0 {
        // A denormal: shift the mantissa up to its leading one.
        let lead = mant.ilog2(); // 0..=9
        let shift = 10 - lead;
        sign | ((113 - shift) << 23) | (((mant << shift) & 0x3ff) << 13)
    } else {
        sign
    }
}

/// Converts `f` to a 16-bit half (raw IEEE 754 binary16 bits) as OpenEXRCore and Imath do
/// (`imath_float_to_half`): rounded to nearest, ties to even, with a NaN keeping the top 10
/// bits of its payload (or `1` if those 10 bits are all zero).
#[must_use]
#[inline]
pub const fn float_to_half(f: f32) -> u16 {
    let bits = f.to_bits();
    let mut ui = bits & !0x8000_0000;
    let mut ret = (bits >> 16) & 0x8000;

    if ui >= 0x3880_0000 {
        if ui >= 0x7f80_0000 {
            ret |= 0x7c00;
            if ui == 0x7f80_0000 {
                return ret as u16;
            }
            let m = (ui & 0x7f_ffff) >> 13;
            let nonzero = if m == 0 { 1 } else { 0 };
            return (ret | m | nonzero) as u16;
        }
        if ui > 0x477f_efff {
            return (ret | 0x7c00) as u16;
        }
        ui -= 0x3800_0000;
        ui = (ui + 0x0000_0fff + ((ui >> 13) & 1)) >> 13;
        return (ret | ui) as u16;
    }

    // zero or flush to 0
    if ui < 0x3300_0001 {
        return ret as u16;
    }

    // produce a denormalized half
    let e = ui >> 23;
    let shift = 0x7e - e;
    let m = 0x80_0000 | (ui & 0x7f_ffff);
    let r = m << (32 - shift);
    ret |= m >> shift;
    if r > 0x8000_0000 || (r == 0x8000_0000 && (ret & 1) != 0) {
        ret += 1;
    }
    ret as u16
}

/// Converts a 16-bit half (`h`, raw IEEE 754 binary16 bits) to `f32` as x86 F16C's `vcvtph2ps`
/// instruction does: exact, with any signalling NaN quieted.
#[must_use]
#[inline]
pub const fn f16c_to_float(h: u16) -> f32 {
    let f = half_to_float(h);
    if f.is_nan() { quiet(f) } else { f }
}

/// Converts `f` to a 16-bit half (raw IEEE 754 binary16 bits) as x86 F16C's `vcvtps2ph`
/// instruction with round-to-nearest-even (`_MM_FROUND_TO_NEAREST_INT`) does: any NaN is
/// quieted (`0x0200` set) while preserving the top bits of its payload.
#[must_use]
#[inline]
pub const fn f16c_to_half(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let ui = bits & 0x7fff_ffff;
    if ui > 0x7f80_0000 {
        return (sign | 0x7e00 | ((ui >> 13) & 0x3ff)) as u16;
    }
    if ui == 0x7f80_0000 {
        return (sign | 0x7c00) as u16;
    }
    let exp = (ui >> 23) as i32;
    let mant = ui & 0x7f_ffff;
    if exp >= 113 {
        // A normal half, or past the largest.
        let half_exp = (exp - 112) as u32;
        let mut h = (half_exp << 10) | (mant >> 13);
        let rest = mant & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && (h & 1) != 0) {
            h += 1;
        }
        if h >= 0x7c00 {
            h = 0x7c00;
        }
        return (sign | h) as u16;
    }
    if exp < 102 {
        // Under half the smallest denormal (or exactly a power of two that small).
        // 2^-25 is at exp 102: a tie with zero, which goes to zero (even).
        return sign as u16;
    }
    // A denormal half: the value in units of 2^-24, rounded.
    let m = mant | 0x80_0000; // the value is m * 2^(exp - 150)
    let shift = (126 - exp) as u32; // 13 + (113 - exp), from 14 to 24
    let mut h = m >> shift;
    let rest = m & ((1 << shift) - 1);
    let halfway = 1u32 << (shift - 1);
    if rest > halfway || (rest == halfway && (h & 1) != 0) {
        h += 1;
    }
    (sign | h) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_match_openexrcore_and_f16c_hashes() {
        let mut hash = 14_695_981_039_346_656_037_u64;
        for h in 0..=u16::MAX {
            for b in half_to_float(h).to_bits().to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(1_099_511_628_211);
            }
        }
        assert_eq!(hash, 0xb065_9868_ec05_3145);

        let mut hash = 14_695_981_039_346_656_037_u64;
        for h in 0..=u16::MAX {
            for b in f16c_to_float(h).to_bits().to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(1_099_511_628_211);
            }
        }
        assert_eq!(hash, 0x5d79_f1b0_86f3_0345);
    }

    #[test]
    fn special_values_and_const_eval() {
        const ONE: u16 = float_to_half(1.0);
        const ONE_F: f32 = half_to_float(ONE);
        const ONE_F16C: u16 = f16c_to_half(1.0);
        const ONE_F16C_F: f32 = f16c_to_float(ONE_F16C);
        assert_eq!(ONE, 0x3c00);
        assert_eq!(ONE_F.to_bits(), 1.0f32.to_bits());
        assert_eq!(ONE_F16C, 0x3c00);
        assert_eq!(ONE_F16C_F.to_bits(), 1.0f32.to_bits());

        // Signalling NaN: preserved by Imath, quieted by F16C.
        let snan_h: u16 = 0x7c01;
        assert_eq!(half_to_float(snan_h).to_bits(), 0x7f80_2000);
        assert_eq!(f16c_to_float(snan_h).to_bits(), 0x7fc0_2000);

        // Signalling NaN with tiny payload in f32: Imath sets bit 0, F16C sets quiet bit.
        let snan_f = f32::from_bits(0x7f80_0001);
        assert_eq!(float_to_half(snan_f), 0x7c01);
        assert_eq!(f16c_to_half(snan_f), 0x7e00);

        // Every finite half round-trips exactly through both float_to_half and f16c_to_half.
        for h in 0..=u16::MAX {
            if (h & 0x7c00) != 0x7c00 {
                let f = half_to_float(h);
                assert_eq!(float_to_half(f), h);
                assert_eq!(f16c_to_half(f), h);
            }
        }
    }
}
