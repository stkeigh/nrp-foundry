//! DWAA and DWAB, DreamWorks Animation's lossy compressions for `.exr` files, a block at a
//! time: a port of OpenEXRCore's (`internal_dwa*.{c,h}` of OpenEXR v3.5.4).
//!
//! - [`compress`] compresses a block of an image's lines as a `.exr` file stores it (at
//!   [`DEFAULT_LEVEL`] = `45.0` unless overridden). When a block does not shrink, [`compress`]
//!   returns `raw` unchanged (`packed.len() == raw.len()`), matching OpenEXR's uncompressed
//!   chunk fallback.
//! - [`decompress`] decodes a DWA-encoded stream into `out`, or reports the [`Error`]
//!   OpenEXRCore gives ([`Error::CorruptChunk`] for most damage).
//! - [`decompress_chunk`] handles both compressed DWA chunks and uncompressed fallback chunks
//!   (`data.len() == out.len()`).
//! - [`Context`] reuses [`libdeflate_nrp`] and Huffman scratch buffers across scanline or tile
//!   blocks (`compress_into`, `decompress_chunk`).
//! - [`SubsampledChannel`], [`compress_subsampled`], [`decompress_subsampled`], and
//!   [`decompress_subsampled_chunk`] support per-channel horizontal and vertical subsampling
//!   (`x_samples`, `y_samples`).
//!
//! The blocks and pixels are those of OpenEXRCore on an x86-64 machine with AVX and F16C (any
//! from about 2011 on), whatever machine this runs on: its arithmetic there is in `simd.rs`,
//! and its lookup tables, which it makes with the C library's `powf` and `logf`, are those
//! glibc makes (`to_linear.bin`, `to_nonlinear.bin`).

mod lossy;
mod simd;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use libdeflate_nrp::{Compressor, Decompressor, Level};

use crate::compression::{
    DEFAULT_LEVEL as DEFAULT_ZLIB_LEVEL, compress_append, compress_max_buffer_size, uncompress_with,
};
use crate::huf;
use crate::{Error, PixelType};

/// OpenEXR's default `dwaCompressionLevel` (`45.0`).
pub const DEFAULT_LEVEL: f32 = 45.0;

/// Maximum valid OpenEXR block dimension (`i32::MAX as usize`).
const MAX_DIM: usize = i32::MAX as usize;

/// A table of a half for each half, from its little-endian bytes.
// (Run only at compile time, to build the two tables, so its large array is no burden.)
#[allow(clippy::large_stack_arrays)]
const fn table(bytes: &[u8; 131_072]) -> [u16; 65536] {
    let mut table = [0; 65536];
    let mut i = 0;
    while i < 65536 {
        table[i] = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        i += 1;
    }
    table
}

/// `exrcore_dwaToLinearTable` and `exrcore_dwaToNonLinearTable`.
static TO_LINEAR: [u16; 65536] = table(include_bytes!("to_linear.bin"));
static TO_NONLINEAR: [u16; 65536] = table(include_bytes!("to_nonlinear.bin"));

fn to_linear(h: u16) -> u16 {
    TO_LINEAR[usize::from(h)]
}

fn to_nonlinear(h: u16) -> u16 {
    TO_NONLINEAR[usize::from(h)]
}

/// A full-resolution (`1 × 1` sampled) channel of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Channel<'a> {
    /// The channel's name, which decides how it is compressed.
    pub name: &'a str,
    /// The type of its values.
    pub pixel_type: PixelType,
    /// Whether the file marks the channel's values as perceptually linear (`pLinear`).
    ///
    /// Standalone lossy DCT channels (`Y`, `BY`, `RY`, or an isolated `R`, `G` or `B` without
    /// a complete `R`/`G`/`B` triplet in the same layer) skip the perceptual scale conversion
    /// when `linear` is `true`. Note that OpenEXRCore **always** applies the perceptual scale
    /// to `R`, `G` and `B` channels compressed together as Y'CbCr, ignoring `linear` on them.
    pub linear: bool,
}

impl<'a> Channel<'a> {
    /// Pairs this channel with horizontal and vertical subsampling intervals (`x_samples` and
    /// `y_samples`, each at least `1`) for [`compress_subsampled`] and
    /// [`decompress_subsampled`].
    #[must_use]
    pub const fn with_sampling(self, x_samples: usize, y_samples: usize) -> SubsampledChannel<'a> {
        SubsampledChannel {
            name: self.name,
            pixel_type: self.pixel_type,
            linear: self.linear,
            x_samples,
            y_samples,
        }
    }
}

/// A channel of the block with per-channel horizontal and vertical subsampling intervals
/// (`xSampling` and `ySampling` of an OpenEXR channel header).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubsampledChannel<'a> {
    /// The channel's name, which decides how it is compressed.
    pub name: &'a str,
    /// The type of its values.
    pub pixel_type: PixelType,
    /// Whether the file marks the channel's values as perceptually linear (`pLinear`).
    ///
    /// As on [`Channel::linear`](field@Channel::linear), this affects standalone lossy DCT
    /// channels (`Y`, `BY`, `RY`, or an isolated `R`/`G`/`B`); matched `R`/`G`/`B` triplets
    /// sharing the same sampling rates always use the perceptual scale during Y'CbCr
    /// conversion.
    pub linear: bool,
    /// Horizontal sampling interval (`1..=i32::MAX`): `width.div_ceil(x_samples)` samples per
    /// sampled line.
    pub x_samples: usize,
    /// Vertical sampling interval (`1..=i32::MAX`): a line `y` in `0..lines` includes this
    /// channel when `y % y_samples == 0` (`lines.div_ceil(y_samples)` lines in the block).
    pub y_samples: usize,
}

impl<'a> From<Channel<'a>> for SubsampledChannel<'a> {
    fn from(channel: Channel<'a>) -> Self {
        channel.with_sampling(1, 1)
    }
}

trait ChannelSpec {
    fn name(&self) -> &str;
    fn pixel_type(&self) -> PixelType;
    fn linear(&self) -> bool;
    fn x_samples(&self) -> usize;
    fn y_samples(&self) -> usize;

    fn bytes_per_element(&self) -> usize {
        self.pixel_type().bytes()
    }
}

impl ChannelSpec for Channel<'_> {
    fn name(&self) -> &str {
        self.name
    }
    fn pixel_type(&self) -> PixelType {
        self.pixel_type
    }
    fn linear(&self) -> bool {
        self.linear
    }
    fn x_samples(&self) -> usize {
        1
    }
    fn y_samples(&self) -> usize {
        1
    }
}

impl ChannelSpec for SubsampledChannel<'_> {
    fn name(&self) -> &str {
        self.name
    }
    fn pixel_type(&self) -> PixelType {
        self.pixel_type
    }
    fn linear(&self) -> bool {
        self.linear
    }
    fn x_samples(&self) -> usize {
        self.x_samples
    }
    fn y_samples(&self) -> usize {
        self.y_samples
    }
}

/// How a block's AC coefficients are compressed, after run-length encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AcCompression {
    /// Huffman coding, as PIZ codes (`STATIC_HUFFMAN`): OpenEXR's choice for every block
    /// but the tiles of DWAA.
    #[default]
    Huffman,
    /// zlib (`DEFLATE`): OpenEXR's choice for the tiles of DWAA.
    Deflate,
}

// ---------------------------------------------------------------------------------------
// The rules for a channel's compression (`internal_dwa_classifier.h`).

/// How a channel is compressed (`CompressorScheme`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scheme {
    /// ZIP, as it is: the channels no rule matches.
    Unknown = 0,
    LossyDct = 1,
    Rle = 2,
}

impl Scheme {
    fn from_code(code: u8) -> Option<Scheme> {
        [Scheme::Unknown, Scheme::LossyDct, Scheme::Rle]
            .get(usize::from(code))
            .copied()
    }
}

/// `Classifier`: a suffix of a channel's name, and how such channels are compressed.
#[derive(Clone, Debug)]
struct Rule {
    suffix: Vec<u8>,
    scheme: Scheme,
    pixel_type: PixelType,
    /// Which of red, green and blue such a channel is, for the conversion to Y'CbCr.
    csc_idx: Option<usize>,
    case_insensitive: bool,
}

/// The rules of `sDefaultChannelRules` or `sLegacyChannelRules`.
fn rules(legacy: bool) -> Vec<Rule> {
    let rule = |suffix: &str, scheme: Scheme, pixel_type: PixelType, csc_idx: Option<usize>| Rule {
        suffix: suffix.as_bytes().to_vec(),
        scheme,
        pixel_type,
        csc_idx,
        case_insensitive: legacy,
    };
    let mut out = Vec::new();
    let mut lossy = |suffix: &str, csc_idx: Option<usize>| {
        out.push(rule(suffix, Scheme::LossyDct, PixelType::Half, csc_idx));
        out.push(rule(suffix, Scheme::LossyDct, PixelType::Float, csc_idx));
    };
    if legacy {
        for (suffix, csc_idx) in [
            ("r", Some(0)),
            ("red", Some(0)),
            ("g", Some(1)),
            ("grn", Some(1)),
            ("green", Some(1)),
            ("b", Some(2)),
            ("blu", Some(2)),
            ("blue", Some(2)),
            ("y", None),
            ("by", None),
            ("ry", None),
        ] {
            lossy(suffix, csc_idx);
        }
    } else {
        for (suffix, csc_idx) in [
            ("R", Some(0)),
            ("G", Some(1)),
            ("B", Some(2)),
            ("Y", None),
            ("BY", None),
            ("RY", None),
        ] {
            lossy(suffix, csc_idx);
        }
    }
    let alpha = if legacy { "a" } else { "A" };
    for pixel_type in [PixelType::Uint, PixelType::Half, PixelType::Float] {
        out.push(rule(alpha, Scheme::Rle, pixel_type, None));
    }
    out
}

/// `Classifier_find_suffix`: what follows the last `.` of the name, or all of it.
fn find_suffix(name: &[u8]) -> &[u8] {
    match name.iter().rposition(|&byte| byte == b'.') {
        Some(at) => &name[at + 1..],
        None => name,
    }
}

/// `Classifier_match`.
fn rule_matches(rule: &Rule, suffix: &[u8], pixel_type: PixelType) -> bool {
    if rule.pixel_type != pixel_type {
        return false;
    }
    if rule.case_insensitive {
        return suffix.eq_ignore_ascii_case(&rule.suffix);
    }
    suffix == rule.suffix.as_slice()
}

/// `Classifier_size`.
fn rule_size(rule: &Rule) -> usize {
    rule.suffix.len() + 1 + 2
}

/// `Classifier_write`.
fn write_rule(rule: &Rule, out: &mut Vec<u8>) {
    out.extend_from_slice(&rule.suffix);
    out.push(0);
    let csc = rule.csc_idx.map_or(0, |i| i as u8 + 1);
    out.push((csc & 15) << 4 | (rule.scheme as u8 & 3) << 2 | u8::from(rule.case_insensitive));
    out.push(rule.pixel_type as u8);
}

/// `Classifier_read`: a rule from the start of `data`, and how many bytes it took.
fn read_rule(data: &[u8]) -> Result<(Rule, usize), Error> {
    let size = data.len();
    if size <= 3 {
        return Err(Error::CorruptChunk);
    }
    // (The suffix is no more than 128 bytes and its nil.)
    let mut len = 0usize;
    while len < 128 + 1 {
        if len > size - 3 {
            return Err(Error::CorruptChunk);
        }
        if data[len] == 0 {
            break;
        }
        len += 1;
    }
    if len == 128 + 1 {
        return Err(Error::CorruptChunk);
    }
    let suffix = data[..len].to_vec();
    len += 1;
    if size < len + 2 {
        return Err(Error::CorruptChunk);
    }
    let value = data[len];
    let pixel_type = data[len + 1];

    let csc_idx = match value >> 4 {
        0 => None,
        n @ 1..=3 => Some(usize::from(n) - 1),
        _ => return Err(Error::CorruptChunk),
    };
    let scheme = Scheme::from_code((value >> 2) & 3).ok_or(Error::CorruptChunk)?;
    let case_insensitive = value & 1 != 0;
    let pixel_type = PixelType::from_code(i32::from(pixel_type)).ok_or(Error::CorruptChunk)?;
    Ok((
        Rule {
            suffix,
            scheme,
            pixel_type,
            csc_idx,
            case_insensitive,
        },
        len + 2,
    ))
}

// ---------------------------------------------------------------------------------------
// The compressor (`internal_dwa_compressor.h`).

/// What `DwaCompressor_classifyChannels` and `DwaCompressor_initializeBuffers` find of the
/// channels and the buffers they need.
struct Layout {
    /// Each channel's compression.
    compression: Vec<Scheme>,
    /// The channels converted to Y'CbCr together, red, green, blue.
    csc_sets: Vec<[usize; 3]>,
    out_buffer_size: usize,
    packed_ac_size: usize,
    packed_dc_size: usize,
    rle_buffer_size: usize,
    planar_size: [usize; 3],
    /// The bytes of the channels kept whole by ZIP.
    unknown_size: usize,
    /// Where each channel's data starts in its scheme's planar buffer.
    planar_at: Vec<usize>,
}

fn classify<C: ChannelSpec>(channels: &[C], rules: &[Rule]) -> (Vec<Scheme>, Vec<[usize; 3]>) {
    let mut compression = vec![Scheme::Unknown; channels.len()];
    // (prefix, the channels of each of its colours)
    let mut prefix_map: Vec<(&[u8], [Option<usize>; 3])> = Vec::new();
    for (c, channel) in channels.iter().enumerate() {
        let name = channel.name().as_bytes();
        let suffix = find_suffix(name);
        let prefix = &name[..name.len() - suffix.len()];
        let at = if let Some(at) = prefix_map.iter().position(|(p, _)| *p == prefix) {
            at
        } else {
            prefix_map.push((prefix, [None; 3]));
            prefix_map.len() - 1
        };
        for rule in rules {
            if rule_matches(rule, suffix, channel.pixel_type()) {
                compression[c] = rule.scheme;
                if let Some(idx) = rule.csc_idx {
                    prefix_map[at].1[idx] = Some(c);
                }
            }
        }
    }
    let csc_sets = prefix_map
        .iter()
        .filter_map(|&(_, [r, g, b])| {
            let (r, g, b) = (r?, g?, b?);
            let (rx, ry) = (channels[r].x_samples(), channels[r].y_samples());
            if channels[g].x_samples() == rx
                && channels[b].x_samples() == rx
                && channels[g].y_samples() == ry
                && channels[b].y_samples() == ry
            {
                Some([r, g, b])
            } else {
                None
            }
        })
        .collect();
    (compression, csc_sets)
}

/// Number of 8-wide / 8-tall DCT blocks covering `n` samples.
#[inline]
const fn blocks_of(n: usize) -> usize {
    n.div_ceil(8)
}

fn setup_planar_offsets<C: ChannelSpec>(
    channels: &[C],
    compression: &[Scheme],
    width: usize,
    lines: usize,
) -> Result<Vec<usize>, Error> {
    let mut next = [0usize; 3];
    let mut planar_at = Vec::with_capacity(channels.len());
    for (c, channel) in channels.iter().enumerate() {
        let scheme = compression[c] as usize;
        planar_at.push(next[scheme]);
        if compression[c] != Scheme::LossyDct {
            let cw = width.div_ceil(channel.x_samples());
            let ch = lines.div_ceil(channel.y_samples());
            let chan_bytes = cw
                .checked_mul(ch)
                .and_then(|p| p.checked_mul(channel.bytes_per_element()))
                .ok_or(Error::InvalidArgument)?;
            next[scheme] = next[scheme]
                .checked_add(chan_bytes)
                .ok_or(Error::InvalidArgument)?;
        }
    }
    Ok(planar_at)
}

fn try_layout<C: ChannelSpec>(
    channels: &[C],
    rules: &[Rule],
    width: usize,
    lines: usize,
) -> Result<Layout, Error> {
    if width > MAX_DIM || lines > MAX_DIM {
        return Err(Error::InvalidArgument);
    }
    let (compression, csc_sets) = classify(channels, rules);
    let blocks = blocks_of(lines)
        .checked_mul(blocks_of(width))
        .ok_or(Error::InvalidArgument)?;
    let max_ac = blocks.checked_mul(63 * 2).ok_or(Error::InvalidArgument)?;
    let max_dc = blocks.checked_mul(2).ok_or(Error::InvalidArgument)?;

    let mut out_buffer_size = 0usize;
    for rule in rules {
        out_buffer_size = out_buffer_size
            .checked_add(rule_size(rule))
            .ok_or(Error::InvalidArgument)?;
    }
    let mut num_lossy = 0usize;
    let mut rle_buffer_size = 0usize;
    let mut unknown_buffer_size = 0usize;
    let mut planar_size = [0usize; 3];
    for (c, channel) in channels.iter().enumerate() {
        let cw = width.div_ceil(channel.x_samples());
        let ch = lines.div_ceil(channel.y_samples());
        let chan_bytes = ch
            .checked_mul(cw)
            .and_then(|p| p.checked_mul(channel.bytes_per_element()))
            .ok_or(Error::InvalidArgument)?;
        match compression[c] {
            Scheme::LossyDct => {
                let ac_pad = max_ac
                    .checked_mul(2)
                    .and_then(|v| v.checked_add(65536))
                    .ok_or(Error::InvalidArgument)?;
                out_buffer_size = out_buffer_size
                    .checked_add(ac_pad.max(compress_max_buffer_size(max_ac)))
                    .ok_or(Error::InvalidArgument)?;
                num_lossy += 1;
            }
            Scheme::Rle => {
                let rle_room = chan_bytes.checked_mul(2).ok_or(Error::InvalidArgument)?;
                rle_buffer_size = rle_buffer_size
                    .checked_add(rle_room)
                    .ok_or(Error::InvalidArgument)?;
                planar_size[Scheme::Rle as usize] = planar_size[Scheme::Rle as usize]
                    .checked_add(rle_room)
                    .ok_or(Error::InvalidArgument)?;
            }
            Scheme::Unknown => {
                unknown_buffer_size = unknown_buffer_size
                    .checked_add(chan_bytes)
                    .ok_or(Error::InvalidArgument)?;
                planar_size[Scheme::Unknown as usize] = planar_size[Scheme::Unknown as usize]
                    .checked_add(chan_bytes)
                    .ok_or(Error::InvalidArgument)?;
            }
        }
    }

    let packed_ac_size = max_ac
        .checked_mul(num_lossy)
        .ok_or(Error::InvalidArgument)?;
    let packed_dc_size = max_dc
        .checked_mul(num_lossy)
        .ok_or(Error::InvalidArgument)?;
    out_buffer_size = out_buffer_size
        .checked_add(compress_max_buffer_size(rle_buffer_size))
        .and_then(|s| s.checked_add(compress_max_buffer_size(unknown_buffer_size)))
        .and_then(|s| s.checked_add(compress_max_buffer_size(packed_dc_size)))
        .and_then(|s| s.checked_add(Counters::SIZE))
        .ok_or(Error::InvalidArgument)?;

    if planar_size[Scheme::Unknown as usize] > 0 {
        let unk_max = compress_max_buffer_size(planar_size[Scheme::Unknown as usize]);
        if unk_max == usize::MAX {
            return Err(Error::InvalidArgument);
        }
        planar_size[Scheme::Unknown as usize] = unk_max;
    }
    let planar_at = setup_planar_offsets(channels, &compression, width, lines)?;

    Ok(Layout {
        compression,
        csc_sets,
        out_buffer_size,
        packed_ac_size,
        packed_dc_size,
        rle_buffer_size,
        planar_size,
        unknown_size: unknown_buffer_size,
        planar_at,
    })
}

/// The counters at the start of a block, in the order it stores them, as little-endian
/// 64-bit values.
#[derive(Clone, Copy, Default)]
struct Counters {
    version: u64,
    unknown_uncompressed_size: u64,
    unknown_compressed_size: u64,
    ac_compressed_size: u64,
    dc_compressed_size: u64,
    rle_compressed_size: u64,
    rle_uncompressed_size: u64,
    rle_raw_size: u64,
    ac_uncompressed_count: u64,
    dc_uncompressed_count: u64,
    /// How the AC coefficients are compressed: [`STATIC_HUFFMAN`] or [`DEFLATE`].
    ac_compression: u64,
}

/// How the AC coefficients are compressed.
const STATIC_HUFFMAN: u64 = 0;
const DEFLATE: u64 = 1;

impl Counters {
    /// The bytes the counters take.
    const SIZE: usize = 11 * 8;

    fn to_array(self) -> [u64; 11] {
        [
            self.version,
            self.unknown_uncompressed_size,
            self.unknown_compressed_size,
            self.ac_compressed_size,
            self.dc_compressed_size,
            self.rle_compressed_size,
            self.rle_uncompressed_size,
            self.rle_raw_size,
            self.ac_uncompressed_count,
            self.dc_uncompressed_count,
            self.ac_compression,
        ]
    }

    fn read(header: &[u8; Self::SIZE]) -> Self {
        let [
            version,
            unknown_uncompressed_size,
            unknown_compressed_size,
            ac_compressed_size,
            dc_compressed_size,
            rle_compressed_size,
            rle_uncompressed_size,
            rle_raw_size,
            ac_uncompressed_count,
            dc_uncompressed_count,
            ac_compression,
        ] = {
            let (words, _) = header.as_chunks::<8>();
            core::array::from_fn(|i| u64::from_le_bytes(words[i]))
        };
        Self {
            version,
            unknown_uncompressed_size,
            unknown_compressed_size,
            ac_compressed_size,
            dc_compressed_size,
            rle_compressed_size,
            rle_uncompressed_size,
            rle_raw_size,
            ac_uncompressed_count,
            dc_uncompressed_count,
            ac_compression,
        }
    }

    fn write(self, out: &mut [u8]) {
        for (bytes, value) in out.as_chunks_mut::<8>().0.iter_mut().zip(self.to_array()) {
            *bytes = value.to_le_bytes();
        }
    }

    /// The checks OpenEXRCore makes of the counters of a block of `block_size` bytes that
    /// decompresses to `uncompressed_size`.
    fn check(&self, block_size: u64, uncompressed_size: u64) -> Result<(), Error> {
        let compressed_size = self
            .unknown_compressed_size
            .wrapping_add(self.ac_compressed_size)
            .wrapping_add(self.dc_compressed_size)
            .wrapping_add(self.rle_compressed_size);
        // Both the sum and individual sizes are checked in case of overflow.
        if block_size < (Self::SIZE as u64).wrapping_add(compressed_size)
            || block_size < self.unknown_compressed_size
            || block_size < self.ac_compressed_size
            || block_size < self.dc_compressed_size
            || block_size < self.rle_compressed_size
        {
            return Err(Error::CorruptChunk);
        }
        if self.unknown_uncompressed_size > uncompressed_size
            || self.rle_raw_size > uncompressed_size
            || self
                .unknown_uncompressed_size
                .wrapping_add(self.rle_raw_size)
                > uncompressed_size
        {
            return Err(Error::CorruptChunk);
        }
        // (All but the version and the AC compression must be below 2^63.)
        if self.to_array()[1..10].iter().any(|&size| (size as i64) < 0) {
            return Err(Error::CorruptChunk);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Line layout & zero-allocation row offsets.

/// Lightweight `Copy` descriptor for the byte offsets of a channel's sampled lines within a
/// block.
#[derive(Clone, Copy)]
pub(super) enum RowOffsets<'a> {
    /// Uniform line stride (`y * stride + base`), used whenever all channels have
    /// `y_samples == 1`.
    Strided {
        base: usize,
        stride: usize,
        count: usize,
    },
    /// Explicit per-line byte offsets, used when vertical subsampling varies line sizes.
    Slice(&'a [usize]),
}

impl<'a> RowOffsets<'a> {
    #[inline]
    pub(super) fn len(self) -> usize {
        match self {
            RowOffsets::Strided { count, .. } => count,
            RowOffsets::Slice(slice) => slice.len(),
        }
    }

    #[inline]
    pub(super) fn slice(self, start: usize, len: usize) -> RowOffsets<'a> {
        match self {
            RowOffsets::Strided {
                base,
                stride,
                count,
            } => {
                debug_assert!(start + len <= count);
                RowOffsets::Strided {
                    base: base + start * stride,
                    stride,
                    count: len,
                }
            }
            RowOffsets::Slice(slice) => RowOffsets::Slice(&slice[start..start + len]),
        }
    }
}

impl<'a> IntoIterator for RowOffsets<'a> {
    type Item = usize;
    type IntoIter = RowOffsetsIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        RowOffsetsIter {
            rows: self,
            index: 0,
        }
    }
}

pub(super) struct RowOffsetsIter<'a> {
    rows: RowOffsets<'a>,
    index: usize,
}

impl Iterator for RowOffsetsIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        let i = self.index;
        let row = match self.rows {
            RowOffsets::Strided {
                base,
                stride,
                count,
            } => {
                if i >= count {
                    return None;
                }
                base + i * stride
            }
            RowOffsets::Slice(slice) => *slice.get(i)?,
        };
        self.index = i + 1;
        Some(row)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.rows.len() - self.index;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for RowOffsetsIter<'_> {}

/// Where a block's channels lie: each line holds every sampled channel's values for that line,
/// one channel after another.
enum LineStorage {
    Uniform {
        line_size: usize,
        channel_at: Vec<usize>,
        lines: usize,
    },
    Subsampled {
        row_offsets: Vec<usize>,
        ranges: Vec<(usize, usize)>,
    },
}

struct LineLayout {
    width: usize,
    total_bytes: usize,
    storage: LineStorage,
}

impl LineLayout {
    /// Validates `channels`, `width`, `lines`, and `expected_len` upfront without allocating
    /// if the dimensions overflow or `total_bytes != expected_len`.
    fn try_new_sized<C: ChannelSpec>(
        channels: &[C],
        width: usize,
        lines: usize,
        expected_len: usize,
    ) -> Result<Self, Error> {
        if width > MAX_DIM || lines > MAX_DIM {
            return Err(Error::InvalidArgument);
        }
        let mut uniform_y = true;
        for ch in channels {
            let (xs, ys) = (ch.x_samples(), ch.y_samples());
            if xs == 0 || ys == 0 || xs > MAX_DIM || ys > MAX_DIM {
                return Err(Error::InvalidArgument);
            }
            if ys != 1 {
                uniform_y = false;
            }
        }

        if uniform_y {
            let mut line_size = 0usize;
            for ch in channels {
                let cw = width.div_ceil(ch.x_samples());
                let row_bytes = cw
                    .checked_mul(ch.bytes_per_element())
                    .ok_or(Error::InvalidArgument)?;
                line_size = line_size
                    .checked_add(row_bytes)
                    .ok_or(Error::InvalidArgument)?;
            }
            let total_bytes = line_size.checked_mul(lines).ok_or(Error::InvalidArgument)?;
            if total_bytes != expected_len {
                return Err(Error::InvalidArgument);
            }
            let mut channel_at = Vec::with_capacity(channels.len());
            let mut at = 0usize;
            for ch in channels {
                channel_at.push(at);
                at += width.div_ceil(ch.x_samples()) * ch.bytes_per_element();
            }
            Ok(Self {
                width,
                total_bytes,
                storage: LineStorage::Uniform {
                    line_size,
                    channel_at,
                    lines,
                },
            })
        } else {
            let mut total_bytes = 0usize;
            let mut total_rows = 0usize;
            for ch in channels {
                let cw = width.div_ceil(ch.x_samples());
                let cl = lines.div_ceil(ch.y_samples());
                let chan_bytes = cw
                    .checked_mul(ch.bytes_per_element())
                    .and_then(|r| r.checked_mul(cl))
                    .ok_or(Error::InvalidArgument)?;
                total_bytes = total_bytes
                    .checked_add(chan_bytes)
                    .ok_or(Error::InvalidArgument)?;
                total_rows = total_rows.checked_add(cl).ok_or(Error::InvalidArgument)?;
            }
            if total_bytes != expected_len {
                return Err(Error::InvalidArgument);
            }

            let mut ranges = Vec::with_capacity(channels.len());
            let mut cursor = 0usize;
            for ch in channels {
                let cl = lines.div_ceil(ch.y_samples());
                ranges.push((cursor, cl));
                cursor += cl;
            }
            let mut row_offsets = vec![0usize; total_rows];
            let mut write_idx: Vec<usize> = ranges.iter().map(|&(start, _)| start).collect();
            let mut byte_at = 0usize;
            for y in 0..lines {
                for (c, ch) in channels.iter().enumerate() {
                    if y % ch.y_samples() == 0 {
                        row_offsets[write_idx[c]] = byte_at;
                        write_idx[c] += 1;
                        byte_at += width.div_ceil(ch.x_samples()) * ch.bytes_per_element();
                    }
                }
            }
            debug_assert_eq!(byte_at, total_bytes);
            Ok(Self {
                width,
                total_bytes,
                storage: LineStorage::Subsampled {
                    row_offsets,
                    ranges,
                },
            })
        }
    }

    #[inline]
    fn rows(&self, c: usize) -> RowOffsets<'_> {
        match &self.storage {
            LineStorage::Uniform {
                line_size,
                channel_at,
                lines,
            } => RowOffsets::Strided {
                base: channel_at[c],
                stride: *line_size,
                count: *lines,
            },
            LineStorage::Subsampled {
                row_offsets,
                ranges,
            } => {
                let (start, len) = ranges[c];
                RowOffsets::Slice(&row_offsets[start..start + len])
            }
        }
    }

    #[inline]
    fn channel_dims<C: ChannelSpec>(&self, channels: &[C], c: usize) -> (usize, usize) {
        let cw = self.width.div_ceil(channels[c].x_samples());
        let ch = self.rows(c).len();
        (cw, ch)
    }
}

// ---------------------------------------------------------------------------------------
// Reusable DWA Context & core encode/decode implementation.

/// The channels' data, rearranged for the schemes that are not lossy.
#[derive(Default)]
struct Planar {
    /// The channels kept whole (UNKNOWN), one after another.
    unknown: Vec<u8>,
    /// The channels run-length coded, each as the planes of its values' bytes.
    rle: Vec<u8>,
}

/// A block's parts, decompressed.
#[derive(Default)]
struct Unpacked {
    unknown: Vec<u8>,
    ac: Vec<u16>,
    dc: Vec<u16>,
    rle: Vec<u8>,
}

/// Reusable encoder and decoder state for DWAA and DWAB blocks.
///
/// Reusing a `Context` across the scanline or tile blocks of an image avoids reallocating
/// [`libdeflate_nrp::Compressor`] matchfinder tables, 16-bit Huffman encode/decode tables, and
/// per-block planar and DCT coefficient buffers. All scratch allocations are created lazily on
/// first use.
#[derive(Default)]
pub struct Context {
    zlib_compressor: Option<Compressor>,
    zlib_decompressor: Option<Decompressor>,
    huf_enc: huf::EncodeScratch,
    huf_dec: huf::DecodeScratch,
    coefficients: lossy::Coefficients,
    planar: Planar,
    unpacked: Unpacked,
    dct_decoder: lossy::Decoder,
    scratch_bytes: Vec<u8>,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("has_zlib_compressor", &self.zlib_compressor.is_some())
            .field("has_zlib_decompressor", &self.zlib_decompressor.is_some())
            .finish_non_exhaustive()
    }
}

impl Context {
    /// Creates an empty `Context` with zero upfront heap allocations.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compresses `raw` into a newly allocated `Vec<u8>`, reusing this context's scratch
    /// buffers.
    ///
    /// When the block does not shrink, returns a copy of `raw` (`packed.len() == raw.len()`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `raw` is not the length `channels`, `width` and `lines`
    /// describe, or when `width` or `lines` exceeds `i32::MAX as usize`.
    #[must_use = "returns the compressed block without modifying `raw`"]
    pub fn compress(
        &mut self,
        raw: &[u8],
        channels: &[Channel],
        width: usize,
        lines: usize,
        level: f32,
        ac_compression: AcCompression,
    ) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        self.compress_into(raw, channels, width, lines, level, ac_compression, &mut out)?;
        Ok(out)
    }

    /// Compresses `raw` into `out` (clearing `out` first), reusing this context's scratch
    /// buffers and `out`'s capacity.
    ///
    /// When the block does not shrink, `out` receives `raw` unchanged (`out.len() == raw.len()`),
    /// matching OpenEXR's uncompressed chunk fallback. If validation fails, `out` is left
    /// untouched.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `raw` is not the length `channels`, `width` and `lines`
    /// describe, or when `width` or `lines` exceeds `i32::MAX as usize`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_into(
        &mut self,
        raw: &[u8],
        channels: &[Channel],
        width: usize,
        lines: usize,
        level: f32,
        ac_compression: AcCompression,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        self.compress_generic(raw, channels, width, lines, level, ac_compression, out)
    }

    /// Compresses a subsampled block `raw` into `out`, reusing this context's scratch buffers.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `raw` does not match the subsampled byte size, when any
    /// channel has `x_samples == 0` or `y_samples == 0`, or when dimensions exceed
    /// `i32::MAX as usize`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_subsampled_into(
        &mut self,
        raw: &[u8],
        channels: &[SubsampledChannel],
        width: usize,
        lines: usize,
        level: f32,
        ac_compression: AcCompression,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        self.compress_generic(raw, channels, width, lines, level, ac_compression, out)
    }

    /// Decompresses the DWA-encoded block `data` into `out`, reusing this context's scratch
    /// buffers.
    ///
    /// Note that `decompress` expects a DWA stream (not an uncompressed fallback chunk where
    /// `data.len() == out.len()`); use [`Context::decompress_chunk`] when reading `.exr` file
    /// chunks that may have been stored uncompressed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `out` is not the byte size `channels`, `width` and
    /// `lines` describe (leaving `out` untouched), or the [`Error`] OpenEXRCore reports for a
    /// damaged or unsupported block.
    pub fn decompress(
        &mut self,
        data: &[u8],
        channels: &[Channel],
        width: usize,
        lines: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        self.decompress_generic(data, channels, width, lines, out)
    }

    /// Decompresses an OpenEXR DWAA or DWAB chunk `data` into `out`, copying `data` directly
    /// into `out` when `data.len() == out.len()` (an incompressible chunk stored verbatim) and
    /// calling [`Context::decompress`] otherwise.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `out` is not the byte size `channels`, `width` and
    /// `lines` describe (leaving `out` untouched), or the [`Error`] [`Context::decompress`]
    /// reports for a damaged or unsupported DWA block.
    pub fn decompress_chunk(
        &mut self,
        data: &[u8],
        channels: &[Channel],
        width: usize,
        lines: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        self.decompress_chunk_generic(data, channels, width, lines, out)
    }

    /// Decompresses a subsampled DWA-encoded block `data` into `out`, reusing this context's
    /// scratch buffers.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `out` does not match the subsampled byte size or
    /// sampling factors are invalid, or the [`Error`] OpenEXRCore reports for a damaged block.
    pub fn decompress_subsampled(
        &mut self,
        data: &[u8],
        channels: &[SubsampledChannel],
        width: usize,
        lines: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        self.decompress_generic(data, channels, width, lines, out)
    }

    /// Decompresses a subsampled OpenEXR DWAA or DWAB chunk `data` into `out`, copying `data`
    /// verbatim when `data.len() == out.len()` and calling [`Context::decompress_subsampled`]
    /// otherwise.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `out` does not match the subsampled byte size or
    /// sampling factors are invalid, or the [`Error`] OpenEXRCore reports for a damaged block.
    pub fn decompress_subsampled_chunk(
        &mut self,
        data: &[u8],
        channels: &[SubsampledChannel],
        width: usize,
        lines: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        self.decompress_chunk_generic(data, channels, width, lines, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn compress_generic<C: ChannelSpec>(
        &mut self,
        raw: &[u8],
        channels: &[C],
        width: usize,
        lines: usize,
        level: f32,
        ac_compression: AcCompression,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let rows = LineLayout::try_new_sized(channels, width, lines, raw.len())?;
        let rules = rules(false);
        let layout = try_layout(channels, &rules, width, lines)?;
        let ac_tag = match ac_compression {
            AcCompression::Huffman => STATIC_HUFFMAN,
            AcCompression::Deflate => DEFLATE,
        };
        let mut counters = Counters {
            version: 2,
            ac_compression: ac_tag,
            ..Counters::default()
        };

        out.clear();
        out.resize(Counters::SIZE, 0);
        write_rules(out, &rules, channels);

        self.coefficients.clear();
        let encoder = Encoder {
            raw,
            channels,
            rows: &rows,
            layout: &layout,
            quant_base_error: level / 100_000.0,
        };
        let processed = encoder.encode_csc_sets(&mut self.coefficients);
        encoder.split_channels(
            &processed,
            &mut self.coefficients,
            &mut self.planar,
            &mut counters,
        );
        counters.ac_uncompressed_count = self.coefficients.ac.len() as u64;
        counters.dc_uncompressed_count = self.coefficients.dc.len() as u64;

        if !self.pack_streams(ac_compression, &layout, &mut counters, out) {
            // (Stored as it is, the block too large for the coder.)
            out.clear();
            out.extend_from_slice(raw);
            return Ok(());
        }

        counters.write(&mut out[..Counters::SIZE]);
        if out.len() >= raw.len() {
            out.clear();
            out.extend_from_slice(raw);
        }
        Ok(())
    }

    /// Appends the compressed UNKNOWN, AC, DC and RLE streams to `out`, or returns `false`
    /// when Huffman AC overflows `layout.out_buffer_size`.
    fn pack_streams(
        &mut self,
        ac_compression: AcCompression,
        layout: &Layout,
        counters: &mut Counters,
        out: &mut Vec<u8>,
    ) -> bool {
        if counters.unknown_uncompressed_size > 0 {
            let size = counters.unknown_uncompressed_size as usize;
            let written = compress_append(
                &mut self.zlib_compressor,
                Level::L9,
                &self.planar.unknown[..size],
                out,
            );
            counters.unknown_compressed_size = written as u64;
        }
        if !self.coefficients.ac.is_empty() {
            let written = match ac_compression {
                AcCompression::Deflate => {
                    u16_slice_to_le_bytes(&self.coefficients.ac, &mut self.scratch_bytes);
                    compress_append(
                        &mut self.zlib_compressor,
                        Level::L9,
                        &self.scratch_bytes,
                        out,
                    )
                }
                AcCompression::Huffman => {
                    let room = layout.out_buffer_size.saturating_sub(out.len());
                    let Ok(written) = huf::compress_into_with_scratch(
                        &self.coefficients.ac,
                        room,
                        out,
                        &mut self.huf_enc,
                    ) else {
                        return false;
                    };
                    written
                }
            };
            counters.ac_compressed_size = written as u64;
        }
        if !self.coefficients.dc.is_empty() {
            deconstruct_u16_le(&self.coefficients.dc, &mut self.scratch_bytes);
            let written = compress_append(
                &mut self.zlib_compressor,
                DEFAULT_ZLIB_LEVEL,
                &self.scratch_bytes,
                out,
            );
            counters.dc_compressed_size = written as u64;
        }
        if counters.rle_raw_size > 0 {
            let size = counters.rle_raw_size as usize;
            self.scratch_bytes.clear();
            crate::rle::compress_bounded_into(
                &self.planar.rle[..size],
                layout.rle_buffer_size,
                &mut self.scratch_bytes,
            );
            counters.rle_uncompressed_size = self.scratch_bytes.len() as u64;
            let written = compress_append(
                &mut self.zlib_compressor,
                Level::L9,
                &self.scratch_bytes,
                out,
            );
            counters.rle_compressed_size = written as u64;
        }
        true
    }

    fn decompress_chunk_generic<C: ChannelSpec>(
        &mut self,
        data: &[u8],
        channels: &[C],
        width: usize,
        lines: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        let rows = LineLayout::try_new_sized(channels, width, lines, out.len())?;
        if data.len() == rows.total_bytes {
            out.copy_from_slice(data);
            return Ok(());
        }
        self.decompress_with_rows(data, channels, width, lines, &rows, out)
    }

    fn decompress_generic<C: ChannelSpec>(
        &mut self,
        data: &[u8],
        channels: &[C],
        width: usize,
        lines: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        let rows = LineLayout::try_new_sized(channels, width, lines, out.len())?;
        self.decompress_with_rows(data, channels, width, lines, &rows, out)
    }

    fn decompress_with_rows<C: ChannelSpec>(
        &mut self,
        data: &[u8],
        channels: &[C],
        width: usize,
        lines: usize,
        rows: &LineLayout,
        out: &mut [u8],
    ) -> Result<(), Error> {
        let Some(header) = data.first_chunk::<{ Counters::SIZE }>() else {
            return Err(Error::CorruptChunk);
        };
        out.fill(0);
        let counters = Counters::read(header);
        counters.check(data.len() as u64, out.len() as u64)?;

        let mut data_at = Counters::SIZE;
        let rules = if counters.version < 2 {
            rules(true)
        } else {
            let (rules, size) = read_rules(&data[data_at..])?;
            data_at += size;
            rules
        };
        let layout = try_layout(channels, &rules, width, lines)?;
        let parts = Parts::locate(data, data_at, &counters)?;
        if counters.version > 2 {
            return Err(Error::BadChunkLeader);
        }
        let required = |scheme: Scheme| -> u64 {
            channels
                .iter()
                .enumerate()
                .filter(|&(c, _)| layout.compression[c] == scheme)
                .map(|(c, channel)| {
                    let (cw, ch) = rows.channel_dims(channels, c);
                    (cw * ch * channel.bytes_per_element()) as u64
                })
                .sum()
        };
        validate_size(
            required(Scheme::Unknown),
            counters.unknown_compressed_size,
            counters.unknown_uncompressed_size,
            0,
        )?;
        validate_size(
            required(Scheme::Rle),
            counters.rle_compressed_size,
            counters.rle_raw_size,
            counters.rle_uncompressed_size,
        )?;

        let decompressor = self.zlib_decompressor.get_or_insert_with(Decompressor::new);
        parts.unpack_unknown(&counters, &layout, decompressor, &mut self.unpacked.unknown)?;
        parts.unpack_ac(
            &counters,
            &layout,
            decompressor,
            &mut self.huf_dec,
            &mut self.scratch_bytes,
            &mut self.unpacked.ac,
        )?;
        parts.unpack_dc(
            &counters,
            &layout,
            decompressor,
            &mut self.scratch_bytes,
            &mut self.unpacked.dc,
        )?;
        parts.unpack_rle(
            &counters,
            &layout,
            decompressor,
            &mut self.scratch_bytes,
            &mut self.unpacked.rle,
        )?;

        decode_channels(
            channels,
            rows,
            &layout,
            &mut self.dct_decoder,
            &self.unpacked,
            &counters,
            out,
        )
    }
}

fn u16_slice_to_le_bytes(src: &[u16], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len() * 2);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

/// Equivalent to converting `src` to little-endian bytes and running `zip::deconstruct_bytes`,
/// without allocating an intermediate byte vector.
fn deconstruct_u16_le(src: &[u16], scratch: &mut Vec<u8>) {
    let half = src.len();
    let count = half * 2;
    scratch.clear();
    scratch.resize(count, 0);
    let (evens, odds) = scratch.split_at_mut(half);
    for ((dst_e, dst_o), &val) in evens.iter_mut().zip(odds.iter_mut()).zip(src) {
        let [lo, hi] = val.to_le_bytes();
        *dst_e = lo;
        *dst_o = hi;
    }
    for i in (1..count).rev() {
        scratch[i] = scratch[i].wrapping_sub(scratch[i - 1]).wrapping_add(128);
    }
}

/// Reverses `zip::deconstruct_bytes` directly from `scratch` (`2 * count` bytes) into `count`
/// little-endian `u16` values in `dst`.
fn reconstruct_u16_le(scratch: &mut [u8], dst: &mut Vec<u16>) {
    let total = scratch.len();
    for i in 1..total {
        scratch[i] = scratch[i - 1].wrapping_add(scratch[i]).wrapping_sub(128);
    }
    let count = total / 2;
    dst.clear();
    dst.resize(count, 0);
    let (evens, odds) = scratch.split_at(count);
    for (out, (&lo, &hi)) in dst.iter_mut().zip(evens.iter().zip(odds)) {
        *out = u16::from_le_bytes([lo, hi]);
    }
}

// ---------------------------------------------------------------------------------------
// Top-level stateless functions.

/// Compresses the block `raw` of `width` pixels and `lines` lines with DWAA or DWAB
/// (`DwaCompressor_compress`).
///
/// `raw` holds the lines one after the other, each with its channels one after the other, in
/// the order of `channels`, as little-endian values. `level` is the file's
/// `dwaCompressionLevel` (OpenEXR's default is [`DEFAULT_LEVEL`], `45.0`): higher is smaller
/// and lossier.
///
/// When the compressed representation is not strictly smaller than `raw`, `raw` is returned
/// unchanged (`packed.len() == raw.len()`), matching how OpenEXR stores incompressible chunks
/// verbatim. Use [`decompress_chunk`] when reading chunks back if they may be uncompressed, or
/// [`Context`] to reuse scratch buffers across multiple blocks.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `raw` is not the byte length `channels`, `width` and
/// `lines` make, or when `width` or `lines` exceeds `i32::MAX as usize`.
#[must_use = "returns the compressed block without modifying `raw`"]
pub fn compress(
    raw: &[u8],
    channels: &[Channel],
    width: usize,
    lines: usize,
    level: f32,
    ac_compression: AcCompression,
) -> Result<Vec<u8>, Error> {
    Context::new().compress(raw, channels, width, lines, level, ac_compression)
}

/// Compresses a block `raw` whose channels carry per-channel subsampling factors
/// (`x_samples`, `y_samples`).
///
/// When the compressed block is not strictly smaller than `raw`, a copy of `raw` is returned
/// (`packed.len() == raw.len()`).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `raw` is not the byte length `channels`, `width` and
/// `lines` describe, when any `x_samples` or `y_samples` is `0`, or when dimensions exceed
/// `i32::MAX as usize`.
#[must_use = "returns the compressed block without modifying `raw`"]
pub fn compress_subsampled(
    raw: &[u8],
    channels: &[SubsampledChannel],
    width: usize,
    lines: usize,
    level: f32,
    ac_compression: AcCompression,
) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    Context::new().compress_subsampled_into(
        raw,
        channels,
        width,
        lines,
        level,
        ac_compression,
        &mut out,
    )?;
    Ok(out)
}

/// Decompresses the DWAA or DWAB stream `data` of `width` pixels and `lines` lines into `out`
/// (`DwaCompressor_uncompress`).
///
/// `out` must have the block's exact uncompressed byte size, and receives its lines in the
/// layout [`compress`] expects. Note that `decompress` decodes a DWA stream (starting with the
/// 88-byte DWA header); to automatically pass through uncompressed fallback chunks where
/// `data.len() == out.len()`, call [`decompress_chunk`].
///
/// # Errors
///
/// - [`Error::InvalidArgument`] if `out.len()` does not match the byte length `channels`,
///   `width` and `lines` describe, or if `width` or `lines` exceeds `i32::MAX as usize` (checked
///   before modifying `out` or allocating).
/// - For a damaged or unsupported DWA block, the [`Error`] OpenEXRCore reports, most often
///   [`Error::CorruptChunk`].
pub fn decompress(
    data: &[u8],
    channels: &[Channel],
    width: usize,
    lines: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    Context::new().decompress(data, channels, width, lines, out)
}

/// Decompresses an OpenEXR DWAA or DWAB chunk `data` of `width` pixels and `lines` lines into
/// `out`.
///
/// When `data.len() == out.len()` (an incompressible chunk stored uncompressed, as [`compress`]
/// returns), `data` is copied directly into `out`; otherwise [`decompress`] decodes the DWA
/// stream.
///
/// # Errors
///
/// - [`Error::InvalidArgument`] if `out.len()` does not match the byte length `channels`,
///   `width` and `lines` describe, or if `width` or `lines` exceeds `i32::MAX as usize` (checked
///   before modifying `out` or allocating).
/// - Otherwise, the [`Error`] [`decompress`] reports for a damaged or unsupported DWA stream.
pub fn decompress_chunk(
    data: &[u8],
    channels: &[Channel],
    width: usize,
    lines: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    Context::new().decompress_chunk(data, channels, width, lines, out)
}

/// Decompresses a subsampled DWA-encoded stream `data` into `out`.
///
/// # Errors
///
/// - [`Error::InvalidArgument`] if `out.len()` does not match the subsampled byte length, if
///   any `x_samples` or `y_samples` is `0`, or if dimensions exceed `i32::MAX as usize`.
/// - Otherwise, the [`Error`] OpenEXRCore reports for a damaged or unsupported DWA block.
pub fn decompress_subsampled(
    data: &[u8],
    channels: &[SubsampledChannel],
    width: usize,
    lines: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    Context::new().decompress_subsampled(data, channels, width, lines, out)
}

/// Decompresses a subsampled OpenEXR DWAA or DWAB chunk `data` into `out`, copying `data`
/// verbatim when `data.len() == out.len()` and calling [`decompress_subsampled`] otherwise.
///
/// # Errors
///
/// - [`Error::InvalidArgument`] if `out.len()` does not match the subsampled byte length, if
///   any `x_samples` or `y_samples` is `0`, or if dimensions exceed `i32::MAX as usize`.
/// - Otherwise, the [`Error`] [`decompress_subsampled`] reports for a damaged or unsupported
///   DWA block.
pub fn decompress_subsampled_chunk(
    data: &[u8],
    channels: &[SubsampledChannel],
    width: usize,
    lines: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    Context::new().decompress_subsampled_chunk(data, channels, width, lines, out)
}

/// Writes the rules that match one of `channels` or more, after their size in bytes.
fn write_rules<C: ChannelSpec>(out: &mut Vec<u8>, rules: &[Rule], channels: &[C]) {
    let rules_at = out.len();
    out.extend_from_slice(&[0, 0]);
    for rule in rules {
        let matches = |channel: &C| {
            let suffix = find_suffix(channel.name().as_bytes());
            rule_matches(rule, suffix, channel.pixel_type())
        };
        if channels.iter().any(matches) {
            write_rule(rule, out);
        }
    }
    let rule_size = (out.len() - rules_at) as u16;
    out[rules_at..rules_at + 2].copy_from_slice(&rule_size.to_le_bytes());
}

/// A block being compressed, and what is known of its channels.
struct Encoder<'a, C> {
    raw: &'a [u8],
    channels: &'a [C],
    rows: &'a LineLayout,
    layout: &'a Layout,
    quant_base_error: f32,
}

impl<C: ChannelSpec> Encoder<'_, C> {
    /// Codes each set of red, green and blue channels into `coefficients` as Y'CbCr, and
    /// returns which channels those are.
    fn encode_csc_sets(&self, coefficients: &mut lossy::Coefficients) -> Vec<bool> {
        let mut processed = vec![false; self.channels.len()];
        for set in &self.layout.csc_sets {
            let (cw, ch) = self.rows.channel_dims(self.channels, set[0]);
            if cw > 0 && ch > 0 {
                let sources = set.map(|c| lossy::Source {
                    rows: self.rows.rows(c),
                    pixel_type: self.channels[c].pixel_type(),
                });
                lossy::encode(
                    self.raw,
                    &sources,
                    self.quant_base_error,
                    true,
                    cw,
                    ch,
                    coefficients,
                );
            }
            for &c in set {
                processed[c] = true;
            }
        }
        processed
    }

    /// Codes each channel not yet `processed` by its scheme: lossy ones into `coefficients`,
    /// the others into `planar`, counting their bytes in `counters`.
    fn split_channels(
        &self,
        processed: &[bool],
        coefficients: &mut lossy::Coefficients,
        planar: &mut Planar,
        counters: &mut Counters,
    ) {
        let raw = self.raw;
        // (Only the bytes the channels fill: OpenEXRCore's buffers are larger.)
        planar.unknown.clear();
        planar.unknown.resize(self.layout.unknown_size, 0);
        planar.rle.clear();
        planar
            .rle
            .resize(self.layout.planar_size[Scheme::Rle as usize], 0);

        for (c, channel) in self.channels.iter().enumerate() {
            if processed[c] {
                continue;
            }
            let (cw, ch) = self.rows.channel_dims(self.channels, c);
            if cw == 0 || ch == 0 {
                continue;
            }
            let bpe = channel.bytes_per_element();
            let row_bytes = cw * bpe;
            let base = self.layout.planar_at[c];
            match self.layout.compression[c] {
                Scheme::LossyDct => {
                    let source = lossy::Source {
                        rows: self.rows.rows(c),
                        pixel_type: channel.pixel_type(),
                    };
                    let nonlinear = !channel.linear();
                    lossy::encode(
                        raw,
                        &[source],
                        self.quant_base_error,
                        nonlinear,
                        cw,
                        ch,
                        coefficients,
                    );
                }
                Scheme::Rle => {
                    // The first bytes of each value together, then the second, and so on.
                    let plane = cw * ch;
                    let mut end = [0usize; 4];
                    for row in self.rows.rows(c) {
                        for x in 0..cw {
                            for (byte, e) in end.iter_mut().enumerate().take(bpe) {
                                planar.rle[base + byte * plane + *e] = raw[row + x * bpe + byte];
                                *e += 1;
                            }
                        }
                        counters.rle_raw_size += row_bytes as u64;
                    }
                }
                Scheme::Unknown => {
                    for (y, row) in self.rows.rows(c).into_iter().enumerate() {
                        planar.unknown[base + y * row_bytes..base + (y + 1) * row_bytes]
                            .copy_from_slice(&raw[row..row + row_bytes]);
                    }
                    counters.unknown_uncompressed_size += (cw * ch * bpe) as u64;
                }
            }
        }
    }
}

/// `DwaCompressor_readChannelRules`: the rules at the start of `data`, and the bytes they
/// take.
fn read_rules(data: &[u8]) -> Result<(Vec<Rule>, usize), Error> {
    if data.len() <= 2 {
        return Err(Error::CorruptChunk);
    }
    let rule_size = usize::from(u16::from_le_bytes([data[0], data[1]]));
    if rule_size < 2 || data.len() < rule_size {
        return Err(Error::CorruptChunk);
    }
    let mut rule_data = &data[2..rule_size];
    let mut rules = Vec::new();
    while !rule_data.is_empty() {
        let (rule, taken) = read_rule(rule_data)?;
        rules.push(rule);
        rule_data = &rule_data[taken..];
    }
    Ok((rules, rule_size))
}

/// `validate_size`: a scheme's sizes agree with the bytes its channels need, `required`.
fn validate_size(
    required: u64,
    compressed: u64,
    uncompressed: u64,
    extra: u64,
) -> Result<(), Error> {
    let agree = if required > 0 {
        uncompressed >= required && compressed > 0
    } else {
        uncompressed == 0 && compressed == 0 && extra == 0
    };
    if agree {
        Ok(())
    } else {
        Err(Error::CorruptChunk)
    }
}

/// The compressed parts of a block, in the order it stores them.
struct Parts<'a> {
    unknown: &'a [u8],
    ac: &'a [u8],
    dc: &'a [u8],
    rle: &'a [u8],
}

impl<'a> Parts<'a> {
    /// The parts of `data` from `at`, as its counters size them.
    fn locate(data: &'a [u8], at: usize, counters: &Counters) -> Result<Self, Error> {
        let block_size = data.len() as u64;
        let unknown_at = at as u64;
        let ac_at = unknown_at + counters.unknown_compressed_size;
        let dc_at = ac_at + counters.ac_compressed_size;
        let rle_at = dc_at + counters.dc_compressed_size;
        let rle_end = rle_at + counters.rle_compressed_size;
        if ac_at > block_size || dc_at > block_size || rle_at > block_size || rle_end > block_size {
            return Err(Error::CorruptChunk);
        }
        let part = |from: u64, to: u64| &data[from as usize..to as usize];
        Ok(Self {
            unknown: part(unknown_at, ac_at),
            ac: part(ac_at, dc_at),
            dc: part(dc_at, rle_at),
            rle: part(rle_at, rle_end),
        })
    }

    /// The channels kept whole, after ZIP.
    fn unpack_unknown(
        &self,
        counters: &Counters,
        layout: &Layout,
        decompressor: &mut Decompressor,
        planar: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let size = counters.unknown_uncompressed_size;
        // (Only the bytes the stream holds or the channels read: OpenEXRCore's buffer is
        // larger.)
        if size > layout.planar_size[Scheme::Unknown as usize] as u64 {
            return Err(Error::CorruptChunk);
        }
        planar.clear();
        let needed = layout.unknown_size.max(size as usize);
        if needed == 0 {
            return Ok(());
        }
        planar.resize(needed, 0);
        if counters.unknown_compressed_size > 0 {
            let made = uncompress_with(decompressor, self.unknown, &mut planar[..size as usize])
                .map_err(|_| Error::CorruptChunk)?;
            if made as u64 != size {
                return Err(Error::CorruptChunk);
            }
        }
        Ok(())
    }

    /// The AC coefficients, after Huffman coding or ZIP. Lazy-allocated so zero-sized streams
    /// allocate nothing.
    fn unpack_ac(
        &self,
        counters: &Counters,
        layout: &Layout,
        decompressor: &mut Decompressor,
        huf_dec: &mut huf::DecodeScratch,
        scratch_bytes: &mut Vec<u8>,
        packed: &mut Vec<u16>,
    ) -> Result<(), Error> {
        packed.clear();
        if counters.ac_compressed_size == 0 {
            if counters.ac_uncompressed_count > 0 && layout.packed_ac_size > 0 {
                // Match OpenEXRCore on damaged blocks where `ac_compressed_size == 0` while
                // `ac_uncompressed_count > 0`: zeros up to `packed_ac_size / 2` are readable.
                let zero_count =
                    (counters.ac_uncompressed_count as usize).min(layout.packed_ac_size / 2);
                packed.resize(zero_count, 0);
            }
            return Ok(());
        }
        let count = counters.ac_uncompressed_count;
        let Some(byte_size) = count.checked_mul(2) else {
            return Err(Error::CorruptChunk);
        };
        if layout.packed_ac_size == 0 || byte_size > layout.packed_ac_size as u64 {
            return Err(Error::CorruptChunk);
        }
        let count = count as usize;
        packed.resize(count, 0);
        match counters.ac_compression {
            STATIC_HUFFMAN => huf::decompress_with_scratch(self.ac, &mut packed[..count], huf_dec)?,
            DEFLATE => {
                scratch_bytes.clear();
                scratch_bytes.resize(count * 2, 0);
                let made = uncompress_with(decompressor, self.ac, scratch_bytes)?;
                if made != count * 2 {
                    return Err(Error::CorruptChunk);
                }
                for (value, pair) in packed.iter_mut().zip(scratch_bytes.as_chunks::<2>().0) {
                    *value = u16::from_le_bytes(*pair);
                }
            }
            _ => return Err(Error::CorruptChunk),
        }
        Ok(())
    }

    /// The DC values, after ZIP of their reordered bytes. Lazy-allocated so zero-sized streams
    /// allocate nothing.
    fn unpack_dc(
        &self,
        counters: &Counters,
        layout: &Layout,
        decompressor: &mut Decompressor,
        scratch_bytes: &mut Vec<u8>,
        packed: &mut Vec<u16>,
    ) -> Result<(), Error> {
        packed.clear();
        if counters.dc_compressed_size == 0 {
            // If the compressed size is 0, then the uncompressed size must also be zero.
            return if counters.dc_uncompressed_count == 0 {
                Ok(())
            } else {
                Err(Error::CorruptChunk)
            };
        }
        let Some(size) = counters.dc_uncompressed_count.checked_mul(2) else {
            return Err(Error::CorruptChunk);
        };
        if size > layout.packed_dc_size as u64 {
            return Err(Error::CorruptChunk);
        }
        let size = size as usize;
        scratch_bytes.clear();
        scratch_bytes.resize(size, 0);
        match uncompress_with(decompressor, self.dc, scratch_bytes) {
            Ok(made) if made == size => {}
            _ => return Err(Error::CorruptChunk),
        }
        reconstruct_u16_le(scratch_bytes, packed);
        Ok(())
    }

    /// The run-length coded channels, after ZIP and run-length decoding. Lazy-allocated so
    /// zero-sized streams allocate nothing.
    fn unpack_rle(
        &self,
        counters: &Counters,
        layout: &Layout,
        decompressor: &mut Decompressor,
        scratch_bytes: &mut Vec<u8>,
        planar: &mut Vec<u8>,
    ) -> Result<(), Error> {
        planar.clear();
        let raw_size = counters.rle_raw_size;
        if raw_size == 0 {
            return Ok(());
        }
        let size = counters.rle_uncompressed_size;
        let max_planar = layout.planar_size[Scheme::Rle as usize] as u64;
        if size > layout.rle_buffer_size as u64 || raw_size > max_planar {
            return Err(Error::CorruptChunk);
        }
        scratch_bytes.clear();
        scratch_bytes.resize(size as usize, 0);
        match uncompress_with(decompressor, self.rle, scratch_bytes) {
            Ok(made) if made as u64 == size => {}
            _ => return Err(Error::CorruptChunk),
        }
        planar.resize(raw_size as usize, 0);
        if crate::rle::decompress_prefix(&mut planar[..raw_size as usize], scratch_bytes) as u64
            != raw_size
        {
            return Err(Error::CorruptChunk);
        }
        Ok(())
    }
}

/// Decodes every channel into `out`: the sets of red, green and blue first, from Y'CbCr,
/// then the others in order, each by its scheme.
fn decode_channels<C: ChannelSpec>(
    channels: &[C],
    rows: &LineLayout,
    layout: &Layout,
    decoder: &mut lossy::Decoder,
    unpacked: &Unpacked,
    counters: &Counters,
    out: &mut [u8],
) -> Result<(), Error> {
    decoder.prepare(channels.len());
    let mut packed = lossy::Packed {
        ac: &unpacked.ac,
        ac_at: 0,
        ac_left: counters.ac_uncompressed_count,
        dc: &unpacked.dc,
        dc_at: 0,
        dc_left: counters.dc_uncompressed_count,
    };
    let mut processed = vec![false; channels.len()];

    for set in &layout.csc_sets {
        if set
            .iter()
            .any(|&c| layout.compression[c] != Scheme::LossyDct)
        {
            return Err(Error::CorruptChunk);
        }
        let (cw, ch) = rows.channel_dims(channels, set[0]);
        let result = if cw > 0 && ch > 0 {
            let targets = set.map(|c| lossy::Target {
                channel: c,
                rows: rows.rows(c),
                pixel_type: channels[c].pixel_type(),
            });
            decoder.decode(out, &targets, &mut packed, true, cw, ch)
        } else {
            Ok(())
        };
        for &c in set {
            processed[c] = true;
        }
        result?;
    }

    for (c, channel) in channels.iter().enumerate() {
        let (cw, ch) = rows.channel_dims(channels, c);
        if processed[c] || cw == 0 || ch == 0 {
            continue;
        }
        let bpe = channel.bytes_per_element();
        match layout.compression[c] {
            Scheme::LossyDct => {
                let target = lossy::Target {
                    channel: c,
                    rows: rows.rows(c),
                    pixel_type: channel.pixel_type(),
                };
                let nonlinear = !channel.linear();
                decoder.decode(out, &[target], &mut packed, nonlinear, cw, ch)?;
            }
            Scheme::Rle => {
                let plane = cw * ch;
                let base = layout.planar_at[c];
                let mut end = [0usize; 4];
                for row in rows.rows(c) {
                    for x in 0..cw {
                        for (byte, e) in end.iter_mut().enumerate().take(bpe) {
                            out[row + x * bpe + byte] = unpacked.rle[base + byte * plane + *e];
                            *e += 1;
                        }
                    }
                }
            }
            Scheme::Unknown => {
                let row_bytes = cw * bpe;
                let mut at = layout.planar_at[c];
                for row in rows.rows(c) {
                    // (A sanity check that the data lies within range.)
                    let Some(source) = unpacked.unknown.get(at..at + row_bytes) else {
                        return Err(Error::CorruptChunk);
                    };
                    out[row..row + row_bytes].copy_from_slice(source);
                    at += row_bytes;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::format;

    use super::*;

    fn block(
        width: usize,
        lines: usize,
        channels: &[Channel],
        value: impl Fn(usize, usize, usize) -> u32,
    ) -> Vec<u8> {
        let mut raw = Vec::new();
        for y in 0..lines {
            for (c, channel) in channels.iter().enumerate() {
                for x in 0..width {
                    let v = value(c, x, y);
                    if channel.pixel_type == PixelType::Half {
                        raw.extend_from_slice(&(v as u16).to_le_bytes());
                    } else {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        raw
    }

    #[test]
    fn what_is_kept_whole_comes_back_whole() {
        let channels = [
            Channel {
                name: "A",
                pixel_type: PixelType::Half,
                linear: false,
            },
            Channel {
                name: "id",
                pixel_type: PixelType::Uint,
                linear: false,
            },
        ];
        let raw = block(37, 32, &channels, |c, x, y| {
            if c == 0 {
                0x3c00
            } else {
                (x / 5 + y / 3) as u32
            }
        });
        let packed = compress(
            &raw,
            &channels,
            37,
            32,
            DEFAULT_LEVEL,
            AcCompression::Huffman,
        )
        .unwrap();
        assert!(packed.len() < raw.len() / 4);
        let mut out = vec![0u8; raw.len()];
        decompress(&packed, &channels, 37, 32, &mut out).unwrap();
        assert_eq!(out, raw);
    }

    #[test]
    fn colour_comes_back_near() {
        let channels: Vec<Channel> = ["B", "G", "R"]
            .iter()
            .map(|name| Channel {
                name,
                pixel_type: PixelType::Half,
                linear: false,
            })
            .collect();
        let half = |f: f32| u32::from(simd::float_to_half(f));
        let raw = block(64, 40, &channels, |c, x, y| {
            half(0.25 + (x + 2 * y + 9 * c) as f32 / 200.0)
        });
        for ac in [AcCompression::Huffman, AcCompression::Deflate] {
            let packed = compress(&raw, &channels, 64, 40, DEFAULT_LEVEL, ac).unwrap();
            assert!(packed.len() < raw.len() / 3);
            let mut out = vec![0u8; raw.len()];
            decompress(&packed, &channels, 64, 40, &mut out).unwrap();
            for (a, b) in raw
                .as_chunks::<2>()
                .0
                .iter()
                .zip(out.as_chunks::<2>().0.iter())
            {
                let (a, b) = (
                    simd::half_to_float(u16::from_le_bytes([a[0], a[1]])),
                    simd::half_to_float(u16::from_le_bytes([b[0], b[1]])),
                );
                assert!((a - b).abs() < 0.01, "{a} {b}");
            }
        }
    }

    #[test]
    fn damage_is_refused() {
        let channels = [Channel {
            name: "Y",
            pixel_type: PixelType::Float,
            linear: false,
        }];
        let raw = block(16, 16, &channels, |_, x, y| {
            (0.5 + (x * y) as f32 / 512.0).to_bits()
        });
        let mut packed = compress(
            &raw,
            &channels,
            16,
            16,
            DEFAULT_LEVEL,
            AcCompression::Huffman,
        )
        .unwrap();
        assert_eq!(
            compress(
                &raw[1..],
                &channels,
                16,
                16,
                DEFAULT_LEVEL,
                AcCompression::Huffman
            ),
            Err(Error::InvalidArgument)
        );
        let mut out = vec![0u8; raw.len()];
        assert_eq!(
            decompress(&packed[..40], &channels, 16, 16, &mut out),
            Err(Error::CorruptChunk)
        );
        packed[0] = 3;
        assert_eq!(
            decompress(&packed, &channels, 16, 16, &mut out),
            Err(Error::BadChunkLeader)
        );
    }

    #[test]
    fn decompress_validates_out_len_before_modifying_out() {
        let channels = [Channel {
            name: "Y",
            pixel_type: PixelType::Half,
            linear: false,
        }];
        let raw = block(8, 8, &channels, |_, _, _| 0x3c00);
        let packed =
            compress(&raw, &channels, 8, 8, DEFAULT_LEVEL, AcCompression::Huffman).unwrap();

        // Smaller `out` previously panicked out-of-bounds; must return InvalidArgument
        // without zeroing `out`.
        let mut smaller = [0xaau8; 16];
        assert_eq!(
            decompress(&packed, &channels, 8, 8, &mut smaller),
            Err(Error::InvalidArgument)
        );
        assert_eq!(smaller, [0xaau8; 16]);

        // Larger `out` must also return InvalidArgument without modifying `out`.
        let mut larger = [0xbbu8; 200];
        assert_eq!(
            decompress(&packed, &channels, 8, 8, &mut larger),
            Err(Error::InvalidArgument)
        );
        assert_eq!(larger, [0xbbu8; 200]);

        // `decompress_chunk` also validates `out.len()` even when `data.len() == out.len()`.
        let mut bad_chunk_out = [0xccu8; 16];
        assert_eq!(
            decompress_chunk(&[0xdd; 16], &channels, 8, 8, &mut bad_chunk_out),
            Err(Error::InvalidArgument)
        );
        assert_eq!(bad_chunk_out, [0xccu8; 16]);
    }

    #[test]
    fn dimension_overflow_and_i32_max_bounds_return_invalid_argument() {
        let channels = [Channel {
            name: "R",
            pixel_type: PixelType::Float,
            linear: false,
        }];
        let mut out = [];
        for (w, h) in [
            (MAX_DIM + 1, 1),
            (1, MAX_DIM + 1),
            (usize::MAX, 2),
            (MAX_DIM, MAX_DIM),
        ] {
            assert_eq!(
                compress(&[], &channels, w, h, DEFAULT_LEVEL, AcCompression::Huffman),
                Err(Error::InvalidArgument)
            );
            assert_eq!(
                decompress(&[], &channels, w, h, &mut out),
                Err(Error::InvalidArgument)
            );
        }
    }

    #[test]
    fn decompress_chunk_handles_incompressible_raw_fallback_and_context_reuse() {
        // Tiny 1x1 Half channel: 2-byte `raw` cannot compress below 88-byte DWA header, so
        // `compress` returns `raw` unchanged (`packed.len() == raw.len()`).
        let channels = [Channel {
            name: "Y",
            pixel_type: PixelType::Half,
            linear: true,
        }];
        let raw = 0x3c00u16.to_le_bytes();
        let mut ctx = Context::new();
        assert!(format!("{ctx:?}").contains("Context"));

        let mut packed = Vec::new();
        ctx.compress_into(
            &raw,
            &channels,
            1,
            1,
            DEFAULT_LEVEL,
            AcCompression::Huffman,
            &mut packed,
        )
        .unwrap();
        assert_eq!(packed.as_slice(), &raw);

        // `decompress` rejects a raw 2-byte fallback chunk as CorruptChunk, whereas
        // `decompress_chunk` copies it directly into `out`.
        let mut out = [0u8; 2];
        assert_eq!(
            ctx.decompress(&packed, &channels, 1, 1, &mut out),
            Err(Error::CorruptChunk)
        );
        ctx.decompress_chunk(&packed, &channels, 1, 1, &mut out)
            .unwrap();
        assert_eq!(out, raw);

        // Reuse the same `Context` on a multi-stream compressible block and verify bit-identity
        // with one-shot `compress` / `decompress_chunk`.
        let multi_channels = [
            Channel {
                name: "A",
                pixel_type: PixelType::Half,
                linear: false,
            },
            Channel {
                name: "B",
                pixel_type: PixelType::Half,
                linear: false,
            },
            Channel {
                name: "G",
                pixel_type: PixelType::Half,
                linear: false,
            },
            Channel {
                name: "R",
                pixel_type: PixelType::Half,
                linear: false,
            },
            Channel {
                name: "Z",
                pixel_type: PixelType::Float,
                linear: false,
            },
        ];
        for b in 0..4usize {
            let block_raw = block(32, 16, &multi_channels, |c, x, y| {
                if c == 4 {
                    (1.0 + (x + y + b) as f32 * 0.05).to_bits()
                } else {
                    0x3800 + ((x * 3 + y * 5 + c * 7 + b) as u32 % 256)
                }
            });
            let oneshot = compress(
                &block_raw,
                &multi_channels,
                32,
                16,
                DEFAULT_LEVEL,
                AcCompression::Huffman,
            )
            .unwrap();
            ctx.compress_into(
                &block_raw,
                &multi_channels,
                32,
                16,
                DEFAULT_LEVEL,
                AcCompression::Huffman,
                &mut packed,
            )
            .unwrap();
            assert_eq!(packed, oneshot);

            let mut out_ctx = vec![0u8; block_raw.len()];
            let mut out_one = vec![0u8; block_raw.len()];
            ctx.decompress_chunk(&packed, &multi_channels, 32, 16, &mut out_ctx)
                .unwrap();
            decompress_chunk(&oneshot, &multi_channels, 32, 16, &mut out_one).unwrap();
            assert_eq!(out_ctx, out_one);
        }
    }

    #[test]
    fn subsampled_channels_round_trip_yc_420_and_mixed_schemes() {
        let half_ch = |name| Channel {
            name,
            pixel_type: PixelType::Half,
            linear: false,
        };
        // OpenEXR YC 4:2:0 layout (`BY` and `RY` at 2x2, `Y` and `A` at 1x1, `Z` at 2x2).
        let channels = [
            half_ch("A").with_sampling(1, 1),
            half_ch("BY").with_sampling(2, 2),
            half_ch("RY").with_sampling(2, 2),
            SubsampledChannel::from(half_ch("Y")),
            Channel {
                name: "Z",
                pixel_type: PixelType::Uint,
                linear: false,
            }
            .with_sampling(2, 2),
        ];

        let (width, lines) = (32usize, 16usize);
        let mut raw = Vec::new();
        for y in 0..lines {
            for (c, ch) in channels.iter().enumerate() {
                if y % ch.y_samples != 0 {
                    continue;
                }
                for x in 0..width.div_ceil(ch.x_samples) {
                    match c {
                        0 => raw.extend_from_slice(&0x3c00u16.to_le_bytes()),
                        1..=3 => {
                            let h = simd::float_to_half(0.3 + (x + y + c * 4) as f32 * 0.01);
                            raw.extend_from_slice(&h.to_le_bytes());
                        }
                        _ => raw.extend_from_slice(&((x * 100 + y) as u32).to_le_bytes()),
                    }
                }
            }
        }

        let packed = compress_subsampled(
            &raw,
            &channels,
            width,
            lines,
            DEFAULT_LEVEL,
            AcCompression::Huffman,
        )
        .unwrap();
        assert!(packed.len() < raw.len());

        let mut out = vec![0u8; raw.len()];
        decompress_subsampled_chunk(&packed, &channels, width, lines, &mut out).unwrap();

        let mut at = 0usize;
        for y in 0..lines {
            for (c, ch) in channels.iter().enumerate() {
                if y % ch.y_samples != 0 {
                    continue;
                }
                let row_bytes = width.div_ceil(ch.x_samples) * ch.pixel_type.bytes();
                if c == 0 || c == 4 {
                    assert_eq!(&out[at..at + row_bytes], &raw[at..at + row_bytes]);
                } else {
                    for (orig, dec) in raw[at..at + row_bytes]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(out[at..at + row_bytes].as_chunks::<2>().0)
                    {
                        let a = simd::half_to_float(u16::from_le_bytes(*orig));
                        let b = simd::half_to_float(u16::from_le_bytes(*dec));
                        assert!((a - b).abs() < 0.02, "{a} vs {b}");
                    }
                }
                at += row_bytes;
            }
        }
        assert_eq!(at, raw.len());
        assert_eq!(
            compress_subsampled(
                &[],
                &[half_ch("A").with_sampling(0, 1)],
                8,
                8,
                DEFAULT_LEVEL,
                AcCompression::Huffman,
            ),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn mismatched_rgb_subsampling_skips_csc_grouping() {
        // When R has (1, 1) and G, B have (2, 2), they cannot be grouped into a single 8x8
        // Y'CbCr CSC set; each channel is compressed at its own resolution by LossyDct.
        let channels = [
            Channel {
                name: "B",
                pixel_type: PixelType::Half,
                linear: false,
            }
            .with_sampling(2, 2),
            Channel {
                name: "G",
                pixel_type: PixelType::Half,
                linear: false,
            }
            .with_sampling(2, 2),
            Channel {
                name: "R",
                pixel_type: PixelType::Half,
                linear: false,
            }
            .with_sampling(1, 1),
        ];
        let (width, lines) = (16usize, 16usize);
        let mut raw = Vec::new();
        for y in 0..lines {
            for ch in &channels {
                if y % ch.y_samples == 0 {
                    for _ in 0..width.div_ceil(ch.x_samples) {
                        raw.extend_from_slice(&simd::float_to_half(0.5).to_le_bytes());
                    }
                }
            }
        }
        let packed = compress_subsampled(
            &raw,
            &channels,
            width,
            lines,
            DEFAULT_LEVEL,
            AcCompression::Huffman,
        )
        .unwrap();
        let mut out = vec![0u8; raw.len()];
        decompress_subsampled(&packed, &channels, width, lines, &mut out).unwrap();
        for (orig, dec) in raw.as_chunks::<2>().0.iter().zip(out.as_chunks::<2>().0) {
            let a = simd::half_to_float(u16::from_le_bytes(*orig));
            let b = simd::half_to_float(u16::from_le_bytes(*dec));
            assert!((a - b).abs() < 0.02);
        }
    }
}
