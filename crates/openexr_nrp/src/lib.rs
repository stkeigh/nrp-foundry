//! OpenEXR's DWAA and DWAB compressions and core stateless codecs in pure, safe `#![no_std]`
//! Rust: a native port of OpenEXRCore, the C core of
//! [OpenEXR](https://github.com/AcademySoftwareFoundation/openexr) v3.5.4.
//!
//! - [`dwa`] *(enabled by default via the `dwa` Cargo feature)* compresses and decompresses
//!   DWAA and DWAB image blocks (including reusable [`dwa::Context`] state, raw-chunk handling
//!   via [`dwa::decompress_chunk`], and per-channel subsampling via
//!   [`dwa::SubsampledChannel`]). The blocks match OpenEXRCore's byte for byte as produced on
//!   an x86-64 machine with AVX and F16C, on every target architecture; damaged blocks
//!   decompress identically or fail with the [`Error`] OpenEXRCore reports.
//! - [`half`] (and its root re-exports [`half_to_float`], [`float_to_half`], [`f16c_to_float`],
//!   [`f16c_to_half`]) converts between IEEE 754 binary16 halves and `f32`.
//! - [`rle`] implements OpenEXR's signed PackBits run-length coder (`internal_rle.c`).
//! - [`zip`] implements OpenEXRCore's even/odd byte-split + `+128` delta predictor primitives
//!   ([`zip::predict_and_interleave`], [`zip::encode_predictor_interleave`],
//!   [`zip::deinterleave_and_reconstruct`]) and zlib block codec (`internal_zip.c`, defaulting
//!   to level 4 and supporting [`libdeflate_nrp`] levels `0..=12` via
//!   [`zip::compress_at_level`]).
//! - [`huf`] implements OpenEXR's 16-bit canonical Huffman + run-length coder (`internal_huf.c`,
//!   used by `PIZ` and `DWAA`/`DWAB`).
//!
//! Downstream crates that only need `half`, `rle`, `zip`, and `huf` can disable default
//! features (`default-features = false`) to omit `dwa` and its perceptual lookup tables.
//!
//! File framing and container I/O are outside this crate's scope;
//! [tinyexr_nrp](https://github.com/stkeights/nrp-foundry/tree/main/crates/tinyexr_nrp) reads and writes `.exr` files
//! using these codecs.

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "dwa"), allow(rustdoc::broken_intra_doc_links))]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(test)]
extern crate std;

mod compression;
#[cfg(feature = "dwa")]
#[cfg_attr(docsrs, doc(cfg(feature = "dwa")))]
pub mod dwa;
pub mod half;
pub mod huf;
pub mod rle;
pub mod zip;

pub use half::{f16c_to_float, f16c_to_half, float_to_half, half_to_float};

use core::fmt;

/// The type of a channel's values, as a `.exr` file records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelType {
    /// 32-bit unsigned integers (`EXR_PIXEL_UINT`).
    Uint = 0,
    /// 16-bit floats, halves (`EXR_PIXEL_HALF`).
    Half = 1,
    /// 32-bit floats (`EXR_PIXEL_FLOAT`).
    Float = 2,
}

impl PixelType {
    /// The pixel type a file records as `code`: 0, 1 or 2.
    #[must_use]
    pub const fn from_code(code: i32) -> Option<PixelType> {
        match code {
            0 => Some(PixelType::Uint),
            1 => Some(PixelType::Half),
            2 => Some(PixelType::Float),
            _ => None,
        }
    }

    /// The number a file records for the pixel type.
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// The bytes of one value.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            PixelType::Half => 2,
            PixelType::Uint | PixelType::Float => 4,
        }
    }
}

/// Why a block could not be compressed or decompressed: the `exr_result_t` OpenEXRCore
/// reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Error {
    /// A part of the block decompresses to more than it may (`EXR_ERR_OUT_OF_MEMORY`).
    OutOfMemory,
    /// The arguments do not describe the block (`EXR_ERR_INVALID_ARGUMENT`).
    InvalidArgument,
    /// A value is outside what the format allows (`EXR_ERR_ARGUMENT_OUT_OF_RANGE`).
    ArgumentOutOfRange,
    /// The block is of a later version of the format than is supported
    /// (`EXR_ERR_BAD_CHUNK_LEADER`).
    BadChunkLeader,
    /// The block is damaged (`EXR_ERR_CORRUPT_CHUNK`).
    CorruptChunk,
}

impl Error {
    /// The [`Error`] OpenEXRCore reports as `code`: 1, 3, 4, 22 or 23.
    #[must_use]
    pub const fn from_code(code: i32) -> Option<Error> {
        match code {
            1 => Some(Error::OutOfMemory),
            3 => Some(Error::InvalidArgument),
            4 => Some(Error::ArgumentOutOfRange),
            22 => Some(Error::BadChunkLeader),
            23 => Some(Error::CorruptChunk),
            _ => None,
        }
    }

    /// OpenEXRCore's number for the error.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Error::OutOfMemory => 1,
            Error::InvalidArgument => 3,
            Error::ArgumentOutOfRange => 4,
            Error::BadChunkLeader => 22,
            Error::CorruptChunk => 23,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::OutOfMemory => "a part of the block decompresses to more than it may",
            Error::InvalidArgument => "the arguments do not describe the block",
            Error::ArgumentOutOfRange => "a value is outside what the format allows",
            Error::BadChunkLeader => "the block is of an unsupported version",
            Error::CorruptChunk => "the block is damaged",
        })
    }
}

impl core::error::Error for Error {}

/// The README's examples, compiled and run as doctests.
#[cfg(all(doctest, feature = "dwa"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// The Guide's examples, compiled and run as doctests.
#[cfg(all(doctest, feature = "dwa"))]
#[doc = include_str!("../docs/guide.md")]
struct GuideDoctests;

/// The Performance document's examples, compiled and run as doctests.
#[cfg(all(doctest, feature = "dwa"))]
#[doc = include_str!("../docs/performance.md")]
struct PerformanceDoctests;

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    #[test]
    fn error_and_pixel_type_codes_round_trip() {
        for err in [
            Error::OutOfMemory,
            Error::InvalidArgument,
            Error::ArgumentOutOfRange,
            Error::BadChunkLeader,
            Error::CorruptChunk,
        ] {
            assert_eq!(Error::from_code(err.code()), Some(err));
            assert_ne!(err.to_string(), "");
        }
        assert_eq!(Error::from_code(0), None);
        assert_eq!(Error::from_code(-1), None);
        assert_eq!(Error::from_code(99), None);

        for (pt, code, bytes) in [
            (PixelType::Uint, 0, 4),
            (PixelType::Half, 1, 2),
            (PixelType::Float, 2, 4),
        ] {
            assert_eq!(pt.code(), code);
            assert_eq!(PixelType::from_code(code), Some(pt));
            assert_eq!(pt.bytes(), bytes);
        }
        assert_eq!(PixelType::from_code(3), None);
    }
}
