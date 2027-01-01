//! The arithmetic of DWAA and DWAB as OpenEXRCore does it on an x86-64 machine with AVX and
//! F16C (any from about 2011 on), which is the code it picks there: its AVX inverse DCT, its
//! F16C conversions of halves, and its SSE2 colour conversion and forward DCT. Each sum and
//! product is the instruction's: the order of the operands is kept, and a NaN comes out as
//! the instruction gives it (the first operand's, quieted, then the second's, or the default
//! NaN for an invalid operation).

use crate::half::quiet;
pub(super) use crate::half::{f16c_to_float, f16c_to_half, float_to_half, half_to_float};

/// The NaN x86 gives for an invalid operation (infinity less infinity, zero times infinity).
const DEFAULT_NAN: u32 = 0xffc0_0000;

/// `r`, the result of an operation on `a` and `b`, or the NaN x86 gives in its place.
#[inline]
fn nan_or(a: f32, b: f32, r: f32) -> f32 {
    // (A NaN operand always makes a NaN result, so the result alone says whether to look.)
    if r.is_nan() { x86_nan(a, b) } else { r }
}

/// The NaN x86 gives for an operation on `a` and `b` whose result is NaN.
#[cold]
fn x86_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        quiet(a)
    } else if b.is_nan() {
        quiet(b)
    } else {
        f32::from_bits(DEFAULT_NAN)
    }
}

/// `addps`/`addss`, `a` its first source.
#[inline]
pub(super) fn add(a: f32, b: f32) -> f32 {
    nan_or(a, b, a + b)
}

/// `subps`/`subss`.
#[inline]
pub(super) fn sub(a: f32, b: f32) -> f32 {
    nan_or(a, b, a - b)
}

/// `mulps`/`mulss`, `a` its first source.
#[inline]
pub(super) fn mul(a: f32, b: f32) -> f32 {
    nan_or(a, b, a * b)
}

// ---------------------------------------------------------------------------------------
// The colour conversion.

/// `csc709Inverse`, for a block of one value: Y'CbCr to R'G'B'.
pub(super) fn csc709_inverse(data: &mut [[f32; 64]], idx: [usize; 3]) {
    let src0 = data[idx[0]][0];
    let src1 = data[idx[1]][0];
    let src2 = data[idx[2]][0];
    data[idx[0]][0] = add(src0, mul(1.5747f32, src2));
    data[idx[1]][0] = sub(sub(src0, mul(0.1873f32, src1)), mul(0.4682f32, src2));
    data[idx[2]][0] = add(src0, mul(1.8556f32, src1));
}

/// `csc709Inverse64`, the SSE2 one. (The three blocks may be one block, which a file's
/// rules for its channels can have; each step reads it as it then is, hence the indexing.)
#[allow(clippy::needless_range_loop)]
#[inline]
pub(super) fn csc709_inverse64(data: &mut [[f32; 64]], idx: [usize; 3]) {
    let (c0, c1, c2, c3) = (1.5747f32, 1.8556f32, -0.1873f32, -0.4682f32);
    let [r, g, b] = idx;
    for i in 0..64 {
        let src0 = data[r][i];
        let src1 = data[g][i];
        let mut src2 = data[b][i];
        data[r][i] = add(data[r][i], mul(src2, c0));
        let mut gi = mul(data[g][i], c2);
        src2 = mul(src2, c3);
        gi = add(gi, src0);
        gi = add(gi, src2);
        data[g][i] = gi;
        let mut bi = mul(c1, src1);
        bi = add(bi, src0);
        data[b][i] = bi;
    }
}

/// `csc709Forward64`: R'G'B' to Y'CbCr. (As for the inverse, the three blocks may be one.)
#[allow(clippy::needless_range_loop)]
pub(super) fn csc709_forward64(data: &mut [[f32; 64]], idx: [usize; 3]) {
    for i in 0..64 {
        let src0 = data[idx[0]][i];
        let src1 = data[idx[1]][i];
        let src2 = data[idx[2]][i];
        data[idx[0]][i] = add(
            add(mul(0.2126f32, src0), mul(0.7152f32, src1)),
            mul(0.0722f32, src2),
        );
        data[idx[1]][i] = add(
            sub(mul(-0.1146f32, src0), mul(0.3854f32, src1)),
            mul(0.5000f32, src2),
        );
        data[idx[2]][i] = sub(
            sub(mul(0.5000f32, src0), mul(0.4542f32, src1)),
            mul(0.0458f32, src2),
        );
    }
}

// ---------------------------------------------------------------------------------------
// Zig-zag order.

/// Where each value of a block in zig-zag order goes in the block.
pub(super) const INV_REMAP: [usize; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

/// `fromHalfZigZag_f16c`: a block of halves in zig-zag order, as floats in order.
pub(super) fn from_half_zig_zag(src: &[u16; 64], dst: &mut [f32; 64]) {
    for (i, d) in dst.iter_mut().enumerate() {
        *d = f16c_to_float(src[INV_REMAP[i]]);
    }
}

/// `convertFloatToHalf64_f16c`.
pub(super) fn convert_float_to_half64(dst: &mut [u16], src: &[f32; 64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f16c_to_half(s);
    }
}

// ---------------------------------------------------------------------------------------
// The inverse DCT.

const A: f32 = 3.535_536e-01;
const C: f32 = 4.619_398e-01;
const F: f32 = 1.913_422e-01;
const B: f32 = 4.903_927e-01;
const D: f32 = 4.157_349e-01;
const E: f32 = 2.777_855e-01;
const G: f32 = 9.754_573e-02;

/// The columns of M1 and of M2 (`sAvxCoef`).
const M1: [[f32; 4]; 4] = [[A, A, A, A], [C, F, -F, -C], [A, -A, -A, A], [F, -C, C, -F]];
const M2: [[f32; 4]; 4] = [[B, D, E, G], [D, -G, -B, -E], [E, -B, G, D], [G, -E, D, -B]];

/// `dctInverse8x8DcOnly`.
pub(super) fn dct_inverse8x8_dc_only(data: &mut [f32; 64]) {
    let val = mul(mul(data[0], 3.535_536e-01), 3.535_536e-01);
    data.fill(val);
}

/// The row pass of the AVX inverse DCT on one row.
fn idct_row(row: &[f32]) -> [f32; 8] {
    let mut out = [0f32; 8];
    for j in 0..4 {
        let even = add(
            add(mul(M1[0][j], row[0]), mul(M1[1][j], row[2])),
            add(mul(M1[2][j], row[4]), mul(M1[3][j], row[6])),
        );
        let odd = add(
            add(mul(M2[0][j], row[1]), mul(M2[1][j], row[3])),
            add(mul(M2[2][j], row[5]), mul(M2[3][j], row[7])),
        );
        out[j] = add(even, odd);
        out[7 - j] = sub(even, odd);
    }
    out
}

/// `dctInverse8x8_avx_<zeroed_rows>`: the last `zeroed_rows` rows of the block are taken to
/// be zero (and are left out of the sums), from 0 to 7.
// (The names are those of the published transform, as OpenEXRCore has them.)
#[allow(clippy::many_single_char_names)]
#[inline]
pub(super) fn dct_inverse8x8(data: &mut [f32; 64], zeroed_rows: usize) {
    if zeroed_rows == 7 {
        let row = idct_row(&data[0..8]);
        for y in 0..8 {
            for x in 0..8 {
                data[y * 8 + x] = mul(row[x], A);
            }
        }
        return;
    }

    // The rows go through in pairs; a pair is left out when its first row is.
    let rows = 8 - zeroed_rows; // 2..=8
    let has = |r: usize| r < rows;
    let mut y = [[0f32; 8]; 8];
    for pair in 0..4 {
        if has(2 * pair) {
            y[2 * pair] = idct_row(&data[16 * pair..16 * pair + 8]);
            y[2 * pair + 1] = idct_row(&data[16 * pair + 8..16 * pair + 16]);
        }
    }

    let mut out = [[0f32; 8]; 8];
    for x in 0..8 {
        let v = |r: usize| y[r][x];

        // The odd outputs.
        let mut odd0 = mul(B, v(1));
        if has(3) {
            let t13 = mul(D, v(3));
            odd0 = add(t13, odd0);
        }
        if has(5) {
            let mut t14 = mul(E, v(5));
            if has(7) {
                t14 = add(mul(G, v(7)), t14);
            }
            odd0 = add(t14, odd0);
        }

        let mut odd1 = mul(D, v(1));
        if has(3) {
            let mut t14 = mul(G, v(3));
            if has(5) {
                t14 = add(mul(B, v(5)), t14);
            }
            odd1 = sub(odd1, t14);
        }
        if has(7) {
            odd1 = sub(odd1, mul(E, v(7)));
        }

        let mut odd2 = mul(E, v(1));
        if has(3) {
            odd2 = sub(odd2, mul(B, v(3)));
        }
        if has(5) {
            odd2 = add(odd2, mul(G, v(5)));
        }
        if has(7) {
            odd2 = add(odd2, mul(D, v(7)));
        }

        let mut odd3 = mul(G, v(1));
        if has(3) {
            let mut t3 = mul(E, v(3));
            if has(5) {
                odd3 = add(mul(D, v(5)), odd3);
            }
            if has(7) {
                t3 = add(mul(B, v(7)), t3);
            }
            odd3 = sub(odd3, t3);
        }

        // The even outputs.
        let a0 = mul(v(0), A);
        let (p, m) = if has(4) {
            let a4 = mul(v(4), A);
            (add(a0, a4), sub(a0, a4))
        } else {
            (a0, a0)
        };
        let (e0, e3, e1, e2) = if has(2) {
            let mut q = mul(v(2), C);
            if has(6) {
                q = add(q, mul(v(6), F));
            }
            let mut r = mul(v(2), F);
            if has(6) {
                r = sub(r, mul(v(6), C));
            }
            (add(p, q), sub(p, q), add(m, r), sub(m, r))
        } else {
            (p, p, m, m)
        };

        out[0][x] = add(e0, odd0);
        out[1][x] = add(e1, odd1);
        out[2][x] = add(e2, odd2);
        out[3][x] = add(e3, odd3);
        out[7][x] = sub(e0, odd0);
        out[6][x] = sub(e1, odd1);
        out[5][x] = sub(e2, odd2);
        out[4][x] = sub(e3, odd3);
    }
    for (r, row) in out.iter().enumerate() {
        data[8 * r..8 * r + 8].copy_from_slice(row);
    }
}

// ---------------------------------------------------------------------------------------
// The forward DCT.

/// The 1D DCT of `dctForward8x8` (SSE2) down one column of eight values. (Its constants are
/// the original's.)
#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn fdct_column(s: [f32; 8]) -> [f32; 8] {
    let c4 = 0.707_106_78_f32;
    let c4_neg = -0.707_106_78_f32;
    let c1_half = 0.490_392_640_f32;
    let c2_half = 0.461_939_770_f32;
    let c3_half = 0.415_734_810_f32;
    let c5_half = 0.277_785_120_f32;
    let c6_half = 0.191_341_720_f32;
    let c7_half = 0.097_545_161_f32;
    let half = 0.5f32;

    let a0 = add(s[0], s[7]);
    let a1 = add(s[1], s[2]);
    let a3 = add(s[3], s[4]);
    let a5 = add(s[5], s[6]);
    let a7 = sub(s[0], s[7]);
    let a2 = sub(s[1], s[2]);
    let a4 = sub(s[3], s[4]);
    let a6 = sub(s[5], s[6]);

    let mut out = [0f32; 8];
    let k0 = mul(c4, add(a0, a3));
    let k1 = mul(c4, add(a1, a5));
    out[0] = mul(add(k0, k1), half);
    out[4] = mul(sub(k0, k1), half);

    let k0 = sub(a2, a6);
    let k1 = sub(a0, a3);
    out[2] = add(mul(c6_half, k0), mul(c2_half, k1));
    out[6] = sub(mul(c6_half, k1), mul(c2_half, k0));

    let k0 = mul(sub(a1, a5), c4);
    let k1 = mul(add(a2, a6), c4_neg);

    let rot_x = sub(a7, k0);
    let rot_y = add(a4, k1);
    out[3] = sub(mul(c3_half, rot_x), mul(c5_half, rot_y));
    out[5] = add(mul(c5_half, rot_x), mul(c3_half, rot_y));

    let rot_x = add(a7, k0);
    let rot_y = sub(k1, a4);
    out[1] = sub(mul(c1_half, rot_x), mul(c7_half, rot_y));
    out[7] = add(mul(c7_half, rot_x), mul(c1_half, rot_y));
    out
}

/// `dctForward8x8`, the SSE2 one: down the columns, then (after a transpose) down them
/// again, and transposed back.
#[inline]
pub(super) fn dct_forward8x8(data: &mut [f32; 64]) {
    for _ in 0..2 {
        let mut t = [0f32; 64];
        for x in 0..8 {
            let column: [f32; 8] = core::array::from_fn(|y| data[y * 8 + x]);
            let out = fdct_column(column);
            for (y, &value) in out.iter().enumerate() {
                // (Written transposed.)
                t[x * 8 + y] = value;
            }
        }
        *data = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csc709_nan_propagation_follows_x86_operand_order() {
        let nan_a = f32::from_bits(0x7f81_2345); // signalling NaN payload A
        let nan_b = f32::from_bits(0x7f86_789a); // signalling NaN payload B
        let nan_c = f32::from_bits(0x7f8b_cdef); // signalling NaN payload C

        let mut inv = [[0.0f32; 64]; 3];
        inv[0][0] = nan_a;
        inv[1][0] = nan_b;
        inv[2][0] = nan_c;
        csc709_inverse(&mut inv, [0, 1, 2]);
        // First source `src0` (`nan_a`) wins and is quieted in all three outputs.
        let expected_a = 0x7fc1_2345_u32;
        assert_eq!(inv[0][0].to_bits(), expected_a);
        assert_eq!(inv[1][0].to_bits(), expected_a);
        assert_eq!(inv[2][0].to_bits(), expected_a);

        // When src0 is finite and src1, src2 are NaN:
        // R = src0 + 1.5747 * src2 -> quiet(nan_c)
        // G = src0 - 0.1873 * src1 - 0.4682 * src2 -> quiet(nan_b)
        // B = src0 + 1.8556 * src1 -> quiet(nan_b)
        let mut inv2 = [[1.0f32; 64]; 3];
        inv2[1][0] = nan_b;
        inv2[2][0] = nan_c;
        csc709_inverse(&mut inv2, [0, 1, 2]);
        assert_eq!(inv2[0][0].to_bits(), 0x7fcb_cdef);
        assert_eq!(inv2[1][0].to_bits(), 0x7fc6_789a);
        assert_eq!(inv2[2][0].to_bits(), 0x7fc6_789a);

        // Forward CSC with finite src0, NaN src1, NaN src2 -> src1 is first NaN in left-to-right sum.
        let mut fwd = [[1.0f32; 64]; 3];
        fwd[1][0] = nan_b;
        fwd[2][0] = nan_c;
        csc709_forward64(&mut fwd, [0, 1, 2]);
        assert_eq!(fwd[0][0].to_bits(), 0x7fc6_789a);
        assert_eq!(fwd[1][0].to_bits(), 0x7fc6_789a);
        assert_eq!(fwd[2][0].to_bits(), 0x7fc6_789a);

        // Invalid operation (inf - inf) produces x86 DEFAULT_NAN (0xffc0_0000).
        let mut inf_block = [[f32::INFINITY; 64]; 3];
        csc709_forward64(&mut inf_block, [0, 1, 2]);
        assert_eq!(inf_block[1][0].to_bits(), DEFAULT_NAN);
        assert_eq!(inf_block[2][0].to_bits(), DEFAULT_NAN);
    }

    #[test]
    #[ignore = "every float: slow but for an optimised build (cargo test --release -- --ignored)"]
    fn every_float_is_converted_as_openexrcore_and_f16c_convert_it() {
        let (mut ours, mut f16c) = (
            14_695_981_039_346_656_037_u64,
            14_695_981_039_346_656_037_u64,
        );
        let fnv = |hash: &mut u64, bytes: [u8; 2]| {
            for b in bytes {
                *hash ^= u64::from(b);
                *hash = hash.wrapping_mul(1_099_511_628_211);
            }
        };
        for bits in 0..=u32::MAX {
            let f = f32::from_bits(bits);
            fnv(&mut ours, float_to_half(f).to_le_bytes());
            fnv(&mut f16c, f16c_to_half(f).to_le_bytes());
        }
        assert_eq!((ours, f16c), (0x94a8_0fad_4f52_a325, 0xe063_384d_a55e_2325));
    }
}
