//! OpenEXR's signed PackBits run-length coding (`internal_rle.c` of OpenEXR v3.5.4).
//!
//! A control byte `n` (`i8`) introduces either a run of `n + 1` identical bytes (`n >= 0`, for
//! runs of 3 to 128 equal bytes) or `-n` literal bytes (`n < 0`, for 1 to 128 bytes).
//!
//! - [`crate::dwa`] applies this coding directly to planar alpha channel bytes before zlib.
//! - OpenEXR's `RLE_COMPRESSION` scanline chunks first split and delta-predict the chunk with
//!   [`crate::zip::deconstruct_bytes`] and reconstruct with [`crate::zip::reconstruct_bytes`]
//!   after [`decompress`].

use alloc::vec::Vec;

use crate::Error;

const MIN_RUN_LENGTH: usize = 3;
const MAX_RUN_LENGTH: usize = 127;

/// Compresses `raw` using OpenEXR's signed PackBits run-length encoding
/// (`internal_rle_compress`).
#[must_use]
pub fn compress(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    compress_bounded_into(raw, usize::MAX, &mut out);
    out
}

/// `internal_rle_compress`, appending to `out` and stopping once `out.len() >= out_bytes`.
pub(crate) fn compress_bounded_into(src: &[u8], out_bytes: usize, out: &mut Vec<u8>) {
    let end = src.len();
    let mut runs = 0usize;
    let mut rune = 1usize;
    while runs < end {
        let mut curcount = 0usize;
        while rune < end && src[runs] == src[rune] && curcount < MAX_RUN_LENGTH {
            rune += 1;
            curcount += 1;
        }
        if curcount >= MIN_RUN_LENGTH - 1 {
            out.push(curcount as u8);
            out.push(src[runs]);
            runs = rune;
        } else {
            // incompressible
            curcount += 1;
            while rune < end
                && ((rune + 1 >= end || src[rune] != src[rune + 1])
                    || (rune + 2 >= end || src[rune + 1] != src[rune + 2]))
                && curcount < MAX_RUN_LENGTH
            {
                curcount += 1;
                rune += 1;
            }
            out.push((-(curcount as i32)) as u8);
            out.extend_from_slice(&src[runs..rune]);
            runs = rune;
        }
        rune += 1;
        if out.len() >= out_bytes {
            break;
        }
    }
}

/// Decompresses the OpenEXR signed PackBits stream `compressed` into `out`
/// (`internal_rle_decompress`).
///
/// `out` must have the exact uncompressed byte length of the stream.
///
/// # Errors
///
/// - [`Error::CorruptChunk`] if `compressed` ends mid-packet or decodes to fewer bytes than
///   `out.len()`.
/// - [`Error::OutOfMemory`] if `compressed` decodes to more bytes than `out` can hold.
pub fn decompress(compressed: &[u8], out: &mut [u8]) -> Result<(), Error> {
    let packsz = compressed.len();
    let outsz = out.len();
    let mut at = 0usize;
    let mut unpackbytes = 0usize;
    let mut outbytes = 0usize;
    while unpackbytes < packsz {
        let byte = compressed[at] as i8;
        if byte < 0 {
            let count = (-(i32::from(byte))) as usize;
            at += 1;
            unpackbytes += 1;
            if unpackbytes + count > packsz {
                return Err(Error::CorruptChunk);
            }
            if outbytes + count > outsz {
                return Err(Error::OutOfMemory);
            }
            out[outbytes..outbytes + count].copy_from_slice(&compressed[at..at + count]);
            at += count;
            unpackbytes += count;
            outbytes += count;
        } else {
            let count = byte as usize;
            at += 1;
            if unpackbytes + 2 > packsz {
                return Err(Error::CorruptChunk);
            }
            unpackbytes += 2;
            let count = count + 1;
            if outbytes + count > outsz {
                return Err(Error::OutOfMemory);
            }
            let value = compressed[at];
            out[outbytes..outbytes + count].fill(value);
            outbytes += count;
            at += 1;
        }
    }
    if outbytes != outsz {
        return Err(Error::CorruptChunk);
    }
    Ok(())
}

/// `internal_rle_decompress`: the bytes made, or `0` for a stream that is truncated or does
/// not fit in `out`.
#[cfg(feature = "dwa")]
pub(crate) fn decompress_prefix(out: &mut [u8], src: &[u8]) -> usize {
    let packsz = src.len();
    let outsz = out.len();
    let mut at = 0usize;
    let mut unpackbytes = 0usize;
    let mut outbytes = 0usize;
    while unpackbytes < packsz {
        let byte = src[at] as i8;
        if byte < 0 {
            let count = (-(i32::from(byte))) as usize;
            at += 1;
            unpackbytes += 1;
            if unpackbytes + count > packsz {
                return 0;
            }
            if outbytes + count > outsz {
                return 0;
            }
            out[outbytes..outbytes + count].copy_from_slice(&src[at..at + count]);
            at += count;
            unpackbytes += count;
            outbytes += count;
        } else {
            let count = byte as usize;
            at += 1;
            if unpackbytes + 2 > packsz {
                return 0;
            }
            unpackbytes += 2;
            let count = count + 1;
            if outbytes + count > outsz {
                return 0;
            }
            let value = src[at];
            out[outbytes..outbytes + count].fill(value);
            outbytes += count;
            at += 1;
        }
    }
    outbytes
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn round_trip_runs_literals_and_edges() {
        // Empty input.
        let empty = compress(&[]);
        assert_eq!(empty, [] as [u8; 0]);
        let mut out = [];
        decompress(&empty, &mut out).unwrap();

        // Single byte and pairs (below MIN_RUN_LENGTH = 3).
        for slice in [b"a".as_slice(), b"aa", b"ab", b"aabbaa"] {
            let enc = compress(slice);
            let mut dec = vec![0u8; slice.len()];
            decompress(&enc, &mut dec).unwrap();
            assert_eq!(dec, slice);
        }

        // Long run > 128 bytes + long incompressible > 128 bytes + another run.
        let mut data = vec![0x7fu8; 300];
        for i in 0..300u16 {
            data.push((i.wrapping_mul(37)) as u8);
        }
        data.extend_from_slice(&[0x00; 260]);
        let enc = compress(&data);
        assert!(enc.len() < data.len());
        let mut dec = vec![0u8; data.len()];
        decompress(&enc, &mut dec).unwrap();
        assert_eq!(dec, data);

        // Literal packet with control byte -128 (0x80) followed by 128 bytes.
        let mut packet_128 = vec![0x80u8];
        for i in 0..128u8 {
            packet_128.push(i);
        }
        let mut dec_128 = vec![0u8; 128];
        decompress(&packet_128, &mut dec_128).unwrap();
        assert_eq!(dec_128, (0..128u8).collect::<Vec<_>>());
    }

    #[test]
    fn rejects_truncated_overflowing_and_short_streams() {
        let mut out = [0u8; 4];
        // Truncated run packet (control byte 3 without value byte).
        assert_eq!(decompress(&[3], &mut out), Err(Error::CorruptChunk));
        // Truncated literal packet (-3 = 0xfd with only 2 bytes).
        assert_eq!(
            decompress(&[0xfd, 1, 2], &mut out),
            Err(Error::CorruptChunk)
        );
        // Decodes to 5 bytes into 4-byte buffer -> OutOfMemory.
        assert_eq!(decompress(&[4, 0xaa], &mut out), Err(Error::OutOfMemory));
        // Decodes to 3 bytes into 4-byte buffer -> CorruptChunk.
        assert_eq!(decompress(&[2, 0xaa], &mut out), Err(Error::CorruptChunk));
    }
}
