//! OpenEXRCore's stateless `ZIP` / `ZIPS` block codec (`internal_zip.c` of OpenEXR v3.5.4)
//! and raw byte-split + `+128` delta-predictor primitives.
//!
//! Before zlib compression (at [`DEFAULT_LEVEL`] = [`Level::L4`], OpenEXRCore's default, or any
//! [`Level`] from `0` through `12` via [`compress_at_level`]), OpenEXR splits a buffer's
//! even-indexed bytes before its odd-indexed bytes and applies a `+128` byte delta predictor
//! ([`predict_and_interleave`], [`encode_predictor_interleave`], [`deconstruct_bytes`]).
//! Decompression inflates the zlib stream and reverses the predictor and split
//! ([`deinterleave_and_reconstruct`], [`reconstruct_bytes`]).
//!
//! Downstream crates that pair OpenEXR's predictor/interleave pass with another deflate
//! implementation (such as `tinyexr_nrp` using `miniz_nrp`, or OpenEXR `RLE` scanline chunks
//! pairing the predictor with [`crate::rle`]) can call [`predict_and_interleave`] /
//! [`encode_predictor_interleave`] and [`deinterleave_and_reconstruct`] directly without
//! allocating scratch buffers on decode.

use alloc::vec;
use alloc::vec::Vec;

pub use libdeflate_nrp::Level;

use crate::Error;
use crate::compression::{
    DEFAULT_LEVEL as INTERNAL_DEFAULT_LEVEL, compress_buffer, uncompress_buffer,
};

/// OpenEXRCore's default zlib compression level for `ZIP` / `ZIPS` blocks ([`Level::L4`]).
///
/// [`compress_at_level`] accepts any [`Level`] from [`Level::L0`] (uncompressed store) through
/// [`Level::L12`] (near-optimal `libdeflate` compression).
pub const DEFAULT_LEVEL: Level = INTERNAL_DEFAULT_LEVEL;

/// Splits `raw` into even-indexed bytes followed by odd-indexed bytes and applies OpenEXR's
/// `+128` byte delta predictor directly into `scratch_out` in a single pass with zero heap
/// allocations (`internal_zip_deconstruct_bytes`).
///
/// # Panics
///
/// Panics if `scratch_out.len() != raw.len()`.
pub fn predict_and_interleave(raw: &[u8], scratch_out: &mut [u8]) {
    assert_eq!(
        scratch_out.len(),
        raw.len(),
        "scratch_out length ({}) must equal raw length ({})",
        scratch_out.len(),
        raw.len()
    );
    let count = raw.len();
    if count == 0 {
        return;
    }
    let half = count.div_ceil(2);
    let (evens, odds) = scratch_out.split_at_mut(half);
    let (pairs, rem) = raw.as_chunks::<2>();
    let mut prev_e = 128u8;
    let mut last_e = raw[0];
    if let &[tail] = rem {
        last_e = tail;
    } else if let Some(&[e, _]) = pairs.last() {
        last_e = e;
    }
    let mut prev_o = last_e;
    for ((dst_e, dst_o), &[e, o]) in evens.iter_mut().zip(odds.iter_mut()).zip(pairs) {
        *dst_e = e.wrapping_sub(prev_e).wrapping_add(128);
        prev_e = e;
        *dst_o = o.wrapping_sub(prev_o).wrapping_add(128);
        prev_o = o;
    }
    if let &[tail] = rem {
        evens[half - 1] = tail.wrapping_sub(prev_e).wrapping_add(128);
    }
}

/// Splits `raw` into even-indexed bytes followed by odd-indexed bytes and applies OpenEXR's
/// `+128` byte delta predictor, returning the encoded buffer (`internal_zip_deconstruct_bytes`).
///
/// Use [`predict_and_interleave`] to write into an existing slice without allocating.
#[must_use]
pub fn encode_predictor_interleave(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    predict_and_interleave(raw, &mut out);
    out
}

/// Splits `raw` into even bytes followed by odd bytes and applies OpenEXR's `+128` byte delta
/// predictor (`internal_zip_deconstruct_bytes`).
///
/// Equivalent to [`encode_predictor_interleave`].
#[must_use]
pub fn deconstruct_bytes(raw: &[u8]) -> Vec<u8> {
    encode_predictor_interleave(raw)
}

/// Reverses OpenEXR's `+128` byte delta predictor on `encoded` and interleaves its even and odd
/// halves into `out` without mutating `encoded` or allocating heap memory
/// (`internal_zip_reconstruct_bytes`).
///
/// # Panics
///
/// Panics if `encoded.len() != out.len()`.
pub fn deinterleave_and_reconstruct(encoded: &[u8], out: &mut [u8]) {
    assert_eq!(
        encoded.len(),
        out.len(),
        "encoded length ({}) must equal out length ({})",
        encoded.len(),
        out.len()
    );
    let count = encoded.len();
    if count == 0 {
        return;
    }
    let half = count.div_ceil(2);
    let (evens, odds) = encoded.split_at(half);
    let even_sum = evens.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    let last_even = if (half - 1) % 2 == 1 {
        even_sum.wrapping_add(128)
    } else {
        even_sum
    };
    let mut e_acc = 128u8;
    let mut o_acc = last_even;
    let (out_pairs, out_rem) = out.as_chunks_mut::<2>();
    for (pair, (&de, &do_)) in out_pairs.iter_mut().zip(evens.iter().zip(odds)) {
        e_acc = e_acc.wrapping_add(de).wrapping_sub(128);
        o_acc = o_acc.wrapping_add(do_).wrapping_sub(128);
        *pair = [e_acc, o_acc];
    }
    if let [tail] = out_rem {
        *tail = last_even;
    }
}

/// Reverses OpenEXR's `+128` delta predictor in `predicted` and interleaves the even and odd
/// halves into `out` (`internal_zip_reconstruct_bytes`).
///
/// Prefer [`deinterleave_and_reconstruct`] when `predicted` is an immutable `&[u8]` slice.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `predicted.len() != out.len()`.
pub fn reconstruct_bytes(predicted: &mut [u8], out: &mut [u8]) -> Result<(), Error> {
    if predicted.len() != out.len() {
        return Err(Error::InvalidArgument);
    }
    reconstruct_in_place_to_slice(predicted, out);
    Ok(())
}

/// Reverses the `+128` predictor in `source` and interleaves `source` into `out` (which must
/// have the same length as `source`).
fn reconstruct_in_place_to_slice(source: &mut [u8], out: &mut [u8]) {
    let count = source.len();
    for i in 1..count {
        source[i] = source[i - 1].wrapping_add(source[i]).wrapping_sub(128);
    }
    let half = count.div_ceil(2);
    let (evens, odds) = source.split_at(half);
    for (pair, (&e, &o)) in out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(evens.iter().zip(odds))
    {
        *pair = [e, o];
    }
    if count % 2 == 1 {
        out[count - 1] = evens[half - 1];
    }
}

/// Compresses `raw` with OpenEXRCore's `ZIP` / `ZIPS` pipeline: even/odd byte split, `+128`
/// delta predictor, and [`libdeflate_nrp`] zlib compression at [`DEFAULT_LEVEL`] (level 4,
/// `internal_exr_apply_zip`).
#[must_use]
pub fn compress(raw: &[u8]) -> Vec<u8> {
    compress_at_level(raw, DEFAULT_LEVEL)
}

/// Compresses `raw` with OpenEXRCore's even/odd byte split + `+128` delta predictor at a
/// chosen [`Level`] (`0` through `12`, i.e., [`Level::L0`] through [`Level::L12`]).
#[must_use]
pub fn compress_at_level(raw: &[u8], level: Level) -> Vec<u8> {
    let predicted = encode_predictor_interleave(raw);
    compress_buffer(level, &predicted)
}

/// Decompresses an OpenEXR `ZIP` / `ZIPS` block `compressed` into `out`
/// (`internal_exr_undo_zip`).
///
/// `out` must have the exact uncompressed byte length of the block. Note that OpenEXR files
/// store incompressible chunks uncompressed (`compressed.len() == out.len()`); this function
/// always expects a zlib-compressed ZIP block.
///
/// # Errors
///
/// - [`Error::CorruptChunk`] if `compressed` is not a valid zlib stream, has trailing bytes, or
///   decompresses to fewer bytes than `out.len()`.
/// - [`Error::OutOfMemory`] if `compressed` decompresses to more bytes than `out` can hold.
pub fn decompress(compressed: &[u8], out: &mut [u8]) -> Result<(), Error> {
    let mut scratch = if out.is_empty() {
        Vec::new()
    } else {
        vec![0u8; out.len()]
    };
    let made = uncompress_buffer(compressed, &mut scratch)?;
    if made != out.len() {
        return Err(Error::CorruptChunk);
    }
    deinterleave_and_reconstruct(&scratch, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference two-step deconstruction (`internal_zip_deconstruct_bytes`) for parity checks.
    fn reference_deconstruct(source: &[u8]) -> Vec<u8> {
        let count = source.len();
        let mut scratch = vec![0u8; count];
        let half = count.div_ceil(2);
        let (evens, odds) = scratch.split_at_mut(half);
        let (pairs, rem) = source.as_chunks::<2>();
        for ((dst_e, dst_o), &[e, o]) in evens.iter_mut().zip(odds.iter_mut()).zip(pairs) {
            *dst_e = e;
            *dst_o = o;
        }
        if let &[last] = rem {
            evens[half - 1] = last;
        }
        for i in (1..count).rev() {
            scratch[i] = scratch[i].wrapping_sub(scratch[i - 1]).wrapping_add(128);
        }
        scratch
    }

    #[test]
    fn predictor_and_zip_round_trip_even_odd_and_empty() {
        for len in [0usize, 1, 2, 3, 4, 5, 7, 16, 127, 255, 256, 4096] {
            let raw: Vec<u8> = (0..len)
                .map(|i| ((i / 2 * 3 + (i % 2) * 0x3c + i.wrapping_mul(17)) & 0xff) as u8)
                .collect();

            let expected_pred = reference_deconstruct(&raw);
            let mut scratch_pred = vec![0xffu8; len];
            predict_and_interleave(&raw, &mut scratch_pred);
            assert_eq!(
                scratch_pred, expected_pred,
                "predict_and_interleave len {len}"
            );

            let encoded = encode_predictor_interleave(&raw);
            assert_eq!(
                encoded, expected_pred,
                "encode_predictor_interleave len {len}"
            );
            assert_eq!(deconstruct_bytes(&raw), expected_pred);

            let mut immutable_rebuilt = vec![0xeeu8; len];
            deinterleave_and_reconstruct(&encoded, &mut immutable_rebuilt);
            assert_eq!(
                immutable_rebuilt, raw,
                "deinterleave_and_reconstruct len {len}"
            );

            let mut pred = encoded;
            let mut rebuilt = vec![0u8; len];
            reconstruct_bytes(&mut pred, &mut rebuilt).unwrap();
            assert_eq!(rebuilt, raw, "reconstruct_bytes len {len}");

            let packed = compress(&raw);
            let mut out = vec![0u8; len];
            decompress(&packed, &mut out).unwrap();
            assert_eq!(out, raw, "zip len {len}");
        }
    }

    #[test]
    fn all_libdeflate_levels_0_through_12_round_trip() {
        let raw: Vec<u8> = (0..2048usize)
            .flat_map(|i| (0x3c00u16 + (i as u16 % 64)).to_le_bytes())
            .collect();
        let levels = [
            Level::L0,
            Level::L1,
            Level::L2,
            Level::L3,
            Level::L4,
            Level::L5,
            Level::L6,
            Level::L7,
            Level::L8,
            Level::L9,
            Level::L10,
            Level::L11,
            Level::L12,
        ];
        let mut l4_len = 0usize;
        let mut l12_len = 0usize;
        for (lvl_num, level) in levels.into_iter().enumerate() {
            assert_eq!(Level::new(lvl_num as u8), Some(level));
            let packed = compress_at_level(&raw, level);
            if level == DEFAULT_LEVEL {
                l4_len = packed.len();
                assert_eq!(packed, compress(&raw));
            }
            if level == Level::L12 {
                l12_len = packed.len();
            }
            let mut out = vec![0u8; raw.len()];
            decompress(&packed, &mut out).unwrap();
            assert_eq!(out, raw, "level {lvl_num}");
        }
        assert!(l12_len <= l4_len);
    }

    #[test]
    #[should_panic(expected = "scratch_out length")]
    fn predict_and_interleave_panics_on_length_mismatch() {
        let mut out = [0u8; 3];
        predict_and_interleave(&[1, 2, 3, 4], &mut out);
    }

    #[test]
    #[should_panic(expected = "encoded length")]
    fn deinterleave_and_reconstruct_panics_on_length_mismatch() {
        let mut out = [0u8; 5];
        deinterleave_and_reconstruct(&[1, 2, 3, 4], &mut out);
    }

    #[test]
    fn zip_errors_match_openexrcore() {
        let raw = [0x00u8, 0x3c, 0x01, 0x3c, 0x02, 0x3c, 0x03, 0x3c];
        let packed = compress(&raw);

        let mut too_small = [0u8; 4];
        assert_eq!(decompress(&packed, &mut too_small), Err(Error::OutOfMemory));

        let mut too_large = [0u8; 12];
        assert_eq!(
            decompress(&packed, &mut too_large),
            Err(Error::CorruptChunk)
        );

        let mut bad = packed.clone();
        bad[2] ^= 0xff;
        let mut out = [0u8; 8];
        assert_eq!(decompress(&bad, &mut out), Err(Error::CorruptChunk));

        let mut mismatch_pred = [0u8; 3];
        assert_eq!(
            reconstruct_bytes(&mut mismatch_pred, &mut out),
            Err(Error::InvalidArgument)
        );
    }
}
