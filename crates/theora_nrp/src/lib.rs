//! A Theora video decoder, ported to Rust from libtheora 1.1.1 by the Xiph.Org
//! Foundation (<https://github.com/xiph/theora>): the library's decoder,
//! `libtheoradec`, with its `th_` functions.
//!
//! The functions keep the C library's names without their `th_` prefix and
//! return what it returns; a packet is the port of libogg's
//! ([`ogg_nrp::Packet`]). The pictures are the same as the C library's to the
//! byte.
//!
//! A stream begins with three header packets, which [`decode_headerin`] reads
//! into an [`Info`], a [`Comment`] and a [`SetupInfo`]. A [`DecCtx`] made from
//! those takes the video packets one by one and has a picture after each:
//!
//! ```no_run
//! use theora_nrp::{decode_headerin, Comment, DecCtx, Info, Packet};
//!
//! fn frames(packets: &[Vec<u8>]) -> Option<usize> {
//!     let mut info = Info::new();
//!     let mut comment = Comment::new();
//!     let mut setup = None;
//!     let mut decoder: Option<DecCtx> = None;
//!     let mut frames = 0;
//!     for (number, bytes) in packets.iter().enumerate() {
//!         let packet = Packet {
//!             packet: bytes,
//!             b_o_s: i64::from(number == 0),
//!             packetno: number as i64,
//!             ..Packet::default()
//!         };
//!         if decoder.is_none() {
//!             let read = decode_headerin(
//!                 &mut info,
//!                 &mut comment,
//!                 &mut setup,
//!                 &packet,
//!             );
//!             if read < 0 {
//!                 return None; // Not a Theora stream.
//!             }
//!             if read > 0 {
//!                 continue; // A header.
//!             }
//!             // The first video packet: the headers are complete.
//!             decoder = Some(DecCtx::alloc(&info, setup.as_ref()?)?);
//!         }
//!         let decoder = decoder.as_mut()?;
//!         if decoder.packetin(&packet, None) >= 0 {
//!             let [y, cb, cr] = decoder.ycbcr_out();
//!             // y.data[row * y.stride + column], and so on.
//!             let _ = (y, cb, cr);
//!             frames += 1;
//!         }
//!     }
//!     Some(frames)
//! }
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]
// Loops over several tables by one index, and arithmetic, are kept as the C
// library has them.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    clippy::explicit_counter_loop
)]

extern crate alloc;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctest {}

#[cfg(doctest)]
#[doc = include_str!("../docs/guide.md")]
mod guide_doctest {}

mod bitpack;
mod color;
mod decode;
mod huffdec;
mod idct;
mod info;
mod internal;
mod ogv;
mod quant;
mod state;

pub use color::{
    ColorMatrix, ycbcr_to_bgra, ycbcr_to_bgra_matrix, ycbcr_to_rgb, ycbcr_to_rgb_matrix,
    ycbcr_to_rgba, ycbcr_to_rgba_matrix,
};
pub use decode::{DecCtx, StripeCallback};
pub use info::{
    Comment, Info, PixelFmt, SetupInfo, TH_CS_ITU_REC_470BG, TH_CS_ITU_REC_470M, TH_CS_NSPACES,
    TH_CS_UNSPECIFIED, decode_headerin, packet_isheader, packet_iskeyframe, version_number,
    version_string,
};
pub use ogg_nrp::Packet;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use ogv::{DecodedFrame, OgvReadError, OgvReader};
pub use ogv::{OgvDecoder, OgvEvent};
pub use quant::{QuantInfo, QuantRanges};

// Error codes.
/// An invalid pointer or memory allocation failure (`TH_EFAULT`).
pub const TH_EFAULT: i32 = -1;
/// An invalid argument was provided.
pub const TH_EINVAL: i32 = -10;
/// The contents of the header were incomplete, invalid, or unexpected.
pub const TH_EBADHEADER: i32 = -20;
/// The header does not belong to a Theora stream.
pub const TH_ENOTFORMAT: i32 = -21;
/// The bitstream version is too high.
pub const TH_EVERSION: i32 = -22;
/// The specified function is not implemented.
pub const TH_EIMPL: i32 = -23;
/// There were errors in the video data packet.
pub const TH_EBADPACKET: i32 = -24;
/// The decoded packet represented a dropped frame. The player can continue to
/// display the current frame, as the contents of the decoded frame buffer have
/// not changed.
pub const TH_DUPFRAME: i32 = 1;

/// Typed representation of libtheora's negative `TH_E*` error codes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TheoraError {
    /// Memory allocation or buffer capacity overflow ([`TH_EFAULT`]).
    Fault,
    /// An invalid argument or parameter was provided ([`TH_EINVAL`]).
    InvalidArgument,
    /// Header contents were incomplete, invalid, or out of order ([`TH_EBADHEADER`]).
    BadHeader,
    /// The packet is not a Theora header ([`TH_ENOTFORMAT`]).
    NotFormat,
    /// The bitstream version is not supported by this decoder ([`TH_EVERSION`]).
    Version,
    /// The bitstream uses an unimplemented feature ([`TH_EIMPL`]).
    NotImplemented,
    /// The video data packet is malformed or is a header packet ([`TH_EBADPACKET`]).
    BadPacket,
}

impl TheoraError {
    /// Returns the negative `TH_E*` error code corresponding to `self`.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Fault => TH_EFAULT,
            Self::InvalidArgument => TH_EINVAL,
            Self::BadHeader => TH_EBADHEADER,
            Self::NotFormat => TH_ENOTFORMAT,
            Self::Version => TH_EVERSION,
            Self::NotImplemented => TH_EIMPL,
            Self::BadPacket => TH_EBADPACKET,
        }
    }

    /// Converts a `TH_E*` return code into a [`TheoraError`], returning `None`
    /// if `code` is non-negative (`0`, [`TH_DUPFRAME`], or a positive header
    /// count) or is not a recognized `TH_E*` constant.
    #[must_use]
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            TH_EFAULT => Some(Self::Fault),
            TH_EINVAL => Some(Self::InvalidArgument),
            TH_EBADHEADER => Some(Self::BadHeader),
            TH_ENOTFORMAT => Some(Self::NotFormat),
            TH_EVERSION => Some(Self::Version),
            TH_EIMPL => Some(Self::NotImplemented),
            TH_EBADPACKET => Some(Self::BadPacket),
            _ => None,
        }
    }
}

impl core::fmt::Display for TheoraError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let msg = match self {
            Self::Fault => "allocation failure or capacity overflow (TH_EFAULT)",
            Self::InvalidArgument => "invalid argument (TH_EINVAL)",
            Self::BadHeader => "invalid or out-of-order Theora header (TH_EBADHEADER)",
            Self::NotFormat => "not a Theora stream header (TH_ENOTFORMAT)",
            Self::Version => "unsupported Theora bitstream version (TH_EVERSION)",
            Self::NotImplemented => "unimplemented Theora bitstream feature (TH_EIMPL)",
            Self::BadPacket => "invalid Theora video data packet (TH_EBADPACKET)",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for TheoraError {}

impl From<TheoraError> for i32 {
    fn from(err: TheoraError) -> Self {
        err.code()
    }
}

impl TryFrom<i32> for TheoraError {
    type Error = i32;

    fn try_from(code: i32) -> Result<Self, Self::Error> {
        Self::from_code(code).ok_or(code)
    }
}

/// The number of Huffman tables used by Theora.
pub const TH_NHUFFMAN_TABLES: usize = 80;
/// The number of DCT token values in each table.
pub const TH_NDCT_TOKENS: usize = 32;

/// One plane of a picture (`th_img_plane`): `height` rows of `width` pixels, a
/// byte each, the rows `stride` bytes apart in `data`, top row first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImgPlane<'a> {
    /// The width of this plane.
    pub width: i32,
    /// The height of this plane.
    pub height: i32,
    /// The offset in bytes between successive rows.
    pub stride: i32,
    /// The pixels, from the beginning of the first row.
    pub data: &'a [u8],
}

impl<'a> ImgPlane<'a> {
    /// Returns an iterator over the `height` pixel rows from top to bottom,
    /// yielding a slice of `width` bytes per row without any inter-row `stride`
    /// padding.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [u8]> + DoubleEndedIterator + use<'a> {
        let data = self.data;
        let (nrows, width, stride) = if self.height <= 0 || self.width < 0 {
            (0, 0, 0)
        } else if self.width == 0 {
            (self.height as usize, 0, 0)
        } else {
            let w = self.width as usize;
            let h = self.height as usize;
            if data.len() < w {
                (0, 0, 0)
            } else if self.stride < 0 {
                (usize::from(h >= 1), w, 0)
            } else {
                let s = self.stride as usize;
                let max_rows = (data.len() - w)
                    .checked_div(s)
                    .map_or(h, |q| q.saturating_add(1));
                (h.min(max_rows), w, s)
            }
        };
        (0..nrows).map(move |y| {
            let start = y * stride;
            &data[start..start + width]
        })
    }
}

/// A picture (`th_ycbcr_buffer`): the Y', Cb and Cr planes, in that order. The
/// Y' plane is the size of the encoded frame; the two chroma planes are half as
/// wide, or half as wide and high, as the [`PixelFmt`] says. Cb and Cr are
/// sited as in the stream's color space.
pub type YCbCrBuffer<'a> = [ImgPlane<'a>; 3];
