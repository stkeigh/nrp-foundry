//! Bounded-window incremental Zstandard frame streaming (`#![no_std]` + `alloc`).
//!
//! - [`StreamCompressor`] encodes an arbitrarily long stream into a single RFC 8878 Zstandard
//!   frame in bounded `O(window_size)` RAM, emitting the frame header on first write, flushing
//!   compressed blocks (`<= 128 KiB` raw block size) incrementally as input arrives, preserving
//!   cross-block LZ77 matches and entropy state across blocks, and writing `Last_Block = 1`
//!   plus an optional 32-bit `XXH64` content checksum on [`StreamCompressor::finish`].
//! - [`StreamDecompressor`] decodes Zstandard frames, concatenated multi-frame streams, and
//!   skippable frames (`0x184D2A50..=0x184D2A5F`) incrementally in bounded `O(window_size)` RAM
//!   using a circular history ring buffer capped by [`DecompressOptions::max_window_log`],
//!   verifying incremental `XXH64` checksums and declared `Frame_Content_Size` values.
//!
//! ```
//! use zstd_nrp::stream::{StreamCompressor, StreamDecompressor};
//! use zstd_nrp::{CompressOptions, Level};
//!
//! let mut enc = StreamCompressor::with_options(
//!     CompressOptions::new(Level::DEFAULT).with_checksum(true),
//! );
//! let mut compressed = Vec::new();
//! for i in 0..50u32 {
//!     let line = format!("record #{i}: streaming zstandard in no_std + alloc!\n");
//!     enc.update(line.as_bytes(), &mut compressed).unwrap();
//! }
//! enc.finish(&mut compressed).unwrap();
//!
//! let mut dec = StreamDecompressor::new();
//! let mut restored = Vec::new();
//! for chunk in compressed.chunks(19) {
//!     dec.decompress_chunk(chunk, &mut restored).unwrap();
//! }
//! dec.finish().unwrap();
//! assert!(restored.starts_with(b"record #0:"));
//! ```

use alloc::vec::Vec;
use core::fmt;

use super::common::{write_le24, write_le32};
use super::zstd_compress::{
    BT_RAW, CCtx, CompressOptions, ZSTD_BLOCK_HEADER_SIZE, ZSTD_BLOCKSIZE_MAX,
    ZSTD_FRAMEHEADERSIZE_MAX, compress_bound,
};
use super::zstd_decompress::{
    DecompressError, DecompressOptions, Dictionary, RawBlock, RingWindow, SKIPPABLE_MAGIC_HIGH,
    SKIPPABLE_MAGIC_LOW, StreamFrameDecoder, ZSTD_BLOCK_SIZE_MAX, ZSTD_MAGIC_NUMBER,
    parse_frame_header_from_slice,
};
use super::zstd_ldm::Xxh64State;
use super::{CompressError, Level};

/// Incremental bounded-window Zstandard frame compressor (`no_std` + `alloc`).
///
/// Maintains a sliding history buffer of at most `O(window_size)` bytes alongside a reusable
/// compressor workspace, emitting Zstandard blocks (`<= 128 KiB` raw size) as input arrives
/// without buffering the entire stream in memory.
pub struct StreamCompressor {
    options: CompressOptions,
    max_window_log: Option<u32>,
    dict: Option<Dictionary>,
    cctx: CCtx,
    window_buf: Vec<u8>,
    uncompressed_pos: usize,
    scratch_out: Vec<u8>,
    xxh64: Xxh64State,
    header_written: bool,
    finished: bool,
}

impl fmt::Debug for StreamCompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamCompressor")
            .field("options", &self.options)
            .field("window_log", &self.cctx.window_log())
            .field(
                "pending_bytes",
                &(self.window_buf.len() - self.uncompressed_pos),
            )
            .field("header_written", &self.header_written)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl Default for StreamCompressor {
    fn default() -> Self {
        Self::new(Level::DEFAULT)
    }
}

impl StreamCompressor {
    /// Creates a new [`StreamCompressor`] at `level` (with `checksum: false` by default, or use
    /// [`StreamCompressor::with_options`] to enable the 32-bit `XXH64` content checksum).
    #[must_use]
    pub fn new(level: Level) -> Self {
        Self::with_options(CompressOptions::new(level))
    }

    /// Creates a new [`StreamCompressor`] with custom [`CompressOptions`].
    ///
    /// Note: in incremental streaming mode the total uncompressed size is not known when the
    /// frame header is emitted on the first write, so `Frame_Content_Size` is omitted unless the
    /// stream is empty on [`Self::finish`].
    #[must_use]
    pub fn with_options(options: CompressOptions) -> Self {
        let cctx = CCtx::new_streaming(options.level, None, 0);
        StreamCompressor {
            options,
            max_window_log: None,
            dict: None,
            cctx,
            window_buf: Vec::new(),
            uncompressed_pos: 0,
            scratch_out: Vec::new(),
            xxh64: Xxh64State::new(0),
            header_written: false,
            finished: false,
        }
    }

    /// Creates a new [`StreamCompressor`] at `level` initialized with `dictionary`.
    #[must_use]
    pub fn with_dictionary(level: Level, dictionary: &Dictionary) -> Self {
        Self::with_options_and_dictionary(CompressOptions::new(level), dictionary)
    }

    /// Creates a new [`StreamCompressor`] with custom [`CompressOptions`] and `dictionary`.
    #[must_use]
    pub fn with_options_and_dictionary(options: CompressOptions, dictionary: &Dictionary) -> Self {
        let dict_len = dictionary.as_content().len();
        let mut cctx = CCtx::new_streaming(options.level, None, dict_len);
        let mut window_buf = Vec::new();
        if dict_len > 0 {
            window_buf.extend_from_slice(dictionary.as_content());
        }
        cctx.load_dictionary(dictionary, &window_buf);
        StreamCompressor {
            options,
            max_window_log: None,
            dict: Some(dictionary.clone()),
            cctx,
            window_buf,
            uncompressed_pos: dict_len,
            scratch_out: Vec::new(),
            xxh64: Xxh64State::new(0),
            header_written: false,
            finished: false,
        }
    }

    /// Caps the sliding window logarithm (`10..=27`) used by this [`StreamCompressor`], reducing
    /// peak RAM on memory-constrained `no_std` targets.
    ///
    /// Must be called before the first [`Self::update`], [`Self::flush_block`], or
    /// [`Self::finish`] call (or takes effect on [`Self::reset`]).
    #[must_use]
    pub fn with_max_window_log(mut self, max_window_log: u32) -> Self {
        self.max_window_log = Some(max_window_log);
        if !self.header_written {
            self.reset();
        }
        self
    }

    /// Resets this [`StreamCompressor`] to begin encoding a fresh Zstandard frame while reusing
    /// its allocated window buffer and match-finding tables.
    pub fn reset(&mut self) {
        let dict_len = self.dict.as_ref().map_or(0, |d| d.as_content().len());
        self.cctx
            .reset_streaming(self.options.level, self.max_window_log, dict_len);
        self.window_buf.clear();
        if let Some(dict) = &self.dict {
            if dict_len > 0 {
                self.window_buf.extend_from_slice(dict.as_content());
            }
            self.cctx.load_dictionary(dict, &self.window_buf);
        }
        self.uncompressed_pos = dict_len;
        self.xxh64 = Xxh64State::new(0);
        self.header_written = false;
        self.finished = false;
    }

    /// Whether [`Self::finish`] has completed the current Zstandard frame.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    fn dict_id(&self) -> u32 {
        self.dict.as_ref().map_or(0, Dictionary::id)
    }

    fn ensure_header_written(
        &mut self,
        out: &mut Vec<u8>,
        pledged: Option<u64>,
    ) -> Result<usize, CompressError> {
        if self.header_written {
            return Ok(0);
        }
        let mut hdr = [0u8; ZSTD_FRAMEHEADERSIZE_MAX];
        let written = self
            .cctx
            .write_frame_header_with_dict(&mut hdr, pledged, self.options.checksum, self.dict_id())
            .map_err(|_| CompressError::Internal)?;
        out.extend_from_slice(&hdr[..written]);
        self.header_written = true;
        Ok(written)
    }

    fn compact_sliding_window_if_needed(&mut self) {
        let window_size = 1usize << self.cctx.window_log();
        // Keep up to `window_size` of history; compact once history exceeds `window_size` by at
        // least `min(window_size, 2 MiB)` (and at least two blocks) for O(1) amortized copies.
        let slack = window_size.clamp(ZSTD_BLOCKSIZE_MAX * 2, 2 * 1024 * 1024);
        if self.uncompressed_pos >= window_size.saturating_add(slack) {
            let drop_len = self.uncompressed_pos - window_size;
            let new_len = self.window_buf.len() - drop_len;
            self.window_buf.copy_within(drop_len.., 0);
            self.window_buf.truncate(new_len);
            self.uncompressed_pos -= drop_len;
            self.cctx.advance_window_base(drop_len);
        }
    }

    fn emit_pending_chunk(
        &mut self,
        chunk_len: usize,
        is_final: bool,
        header_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), CompressError> {
        let end = self.uncompressed_pos + chunk_len;
        if self.options.checksum && chunk_len > 0 {
            self.xxh64
                .update(&self.window_buf[self.uncompressed_pos..end]);
        }
        let bound = compress_bound(chunk_len) + 16;
        if self.scratch_out.len() < bound {
            self.scratch_out.resize(bound, 0);
        }
        let c_size = self
            .cctx
            .compress_frame_chunk_from(
                &mut self.scratch_out[..bound],
                &self.window_buf[..end],
                self.uncompressed_pos,
                is_final,
            )
            .map_err(|_| CompressError::Internal)?;
        self.cctx.record_chunk(chunk_len, c_size + header_bytes);
        out.extend_from_slice(&self.scratch_out[..c_size]);
        self.uncompressed_pos = end;
        self.compact_sliding_window_if_needed();
        Ok(())
    }

    /// Feeds `input` into the streaming encoder and appends any newly completed frame header
    /// and compressed blocks (`<= 128 KiB` raw size each) to `out`.
    ///
    /// Emits the Zstandard frame header on the first write and flushes compressed blocks as
    /// soon as `block_size_max` (`<= 128 KiB`) uncompressed bytes have accumulated, keeping RAM
    /// strictly bounded by the configured sliding window.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::AlreadyFinished`] if called after [`Self::finish`] without an
    /// intervening [`Self::reset`].
    pub fn update(&mut self, mut input: &[u8], out: &mut Vec<u8>) -> Result<(), CompressError> {
        if self.finished {
            return Err(CompressError::AlreadyFinished);
        }
        if input.is_empty() {
            return Ok(());
        }
        let mut hdr_bytes = self.ensure_header_written(out, None)?;
        let block_max = self.cctx.block_size_max();

        while !input.is_empty() {
            let pending = self.window_buf.len() - self.uncompressed_pos;
            let space = block_max - pending;
            let take = input.len().min(space);
            self.window_buf.extend_from_slice(&input[..take]);
            input = &input[take..];

            if self.window_buf.len() - self.uncompressed_pos == block_max {
                self.emit_pending_chunk(block_max, false, hdr_bytes, out)?;
                hdr_bytes = 0;
            }
        }
        Ok(())
    }

    /// Immediately compresses and appends any buffered pending bytes (`< 128 KiB`) as a
    /// non-final Zstandard block (`Last_Block = 0`) into `out` so a downstream streaming
    /// decoder can read all bytes written so far without closing the frame.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::AlreadyFinished`] if called after [`Self::finish`] without an
    /// intervening [`Self::reset`].
    pub fn flush_block(&mut self, out: &mut Vec<u8>) -> Result<(), CompressError> {
        if self.finished {
            return Err(CompressError::AlreadyFinished);
        }
        let pending = self.window_buf.len() - self.uncompressed_pos;
        if pending == 0 {
            return Ok(());
        }
        let hdr_bytes = self.ensure_header_written(out, None)?;
        self.emit_pending_chunk(pending, false, hdr_bytes, out)
    }

    /// Finalizes the Zstandard frame, emitting any remaining buffered input with
    /// `Last_Block = 1` (or a 3-byte empty final block if all input was already flushed) plus
    /// the 32-bit `XXH64` content checksum when `options.checksum` is enabled.
    ///
    /// Calling `finish` on an already-finished [`StreamCompressor`] is a no-op (`Ok(())`). Call
    /// [`Self::reset`] to encode another frame with the same instance.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::Internal`] only if an internal invariant fails.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), CompressError> {
        if self.finished {
            return Ok(());
        }
        let pending = self.window_buf.len() - self.uncompressed_pos;
        let pledged = if !self.header_written && self.options.include_content_size {
            Some(pending as u64)
        } else {
            None
        };
        let hdr_bytes = self.ensure_header_written(out, pledged)?;

        if pending > 0 {
            self.emit_pending_chunk(pending, true, hdr_bytes, out)?;
        } else {
            let mut epilogue = [0u8; ZSTD_BLOCK_HEADER_SIZE];
            write_le24(&mut epilogue, 0, 1 + (BT_RAW << 1));
            out.extend_from_slice(&epilogue);
        }

        if self.options.checksum {
            let mut trailer = [0u8; 4];
            write_le32(&mut trailer, 0, self.xxh64.finish() as u32);
            out.extend_from_slice(&trailer);
        }

        self.finished = true;
        Ok(())
    }
}

/// Progress reported by a single [`StreamDecompressor::decompress_step`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StreamProgress {
    /// Number of compressed input bytes consumed from `input`.
    pub bytes_read: usize,
    /// Number of uncompressed output bytes appended to `out`.
    pub bytes_written: usize,
    /// Whether a complete frame (data or skippable) finished during this step.
    pub frame_finished: bool,
}

#[derive(Clone, Copy)]
enum DecState {
    Magic {
        buf: [u8; 4],
        len: usize,
    },
    FrameHeader {
        buf: [u8; 14],
        len: usize,
        needed: usize,
    },
    SkipHeader {
        buf: [u8; 4],
        len: usize,
    },
    SkipPayload {
        remaining: u64,
    },
    BlockHeader {
        buf: [u8; 3],
        len: usize,
    },
    BlockPayload {
        last_block: bool,
        block_type: u8,
        block_len: usize,
        payload_len: usize,
    },
    Checksum {
        buf: [u8; 4],
        len: usize,
    },
    Done,
}

/// Incremental bounded-window Zstandard frame decompressor (`no_std` + `alloc`).
///
/// Parses frame headers, 3-byte block headers, `<= 128 KiB` blocks, concatenated frames, and
/// skippable frames (`0x184D2A50..=0x184D2A5F`) via a pull-push state machine while retaining at
/// most `O(window_size)` bytes in a circular history ring buffer capped by
/// [`DecompressOptions::max_window_log`] (or [`Self::set_max_window_bytes`]).
pub struct StreamDecompressor {
    options: DecompressOptions,
    max_window_bytes: usize,
    dict: Dictionary,
    frame: StreamFrameDecoder,
    ring: RingWindow,
    state: DecState,
    block_buf: Vec<u8>,
    xxh64: Xxh64State,
    frames_decoded: u64,
}

impl fmt::Debug for StreamDecompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamDecompressor")
            .field("options", &self.options)
            .field("max_window_bytes", &self.max_window_bytes)
            .field("window_buffered", &self.ring.len())
            .field("frames_decoded", &self.frames_decoded)
            .field("is_finished", &self.is_finished())
            .finish_non_exhaustive()
    }
}

impl Default for StreamDecompressor {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamDecompressor {
    /// Creates a new incremental [`StreamDecompressor`] enabling `XXH64` checksum verification,
    /// `Frame_Content_Size` validation, concatenated multi-frame streams, skippable frames, and
    /// a `128 MiB` (`1 << 27`) default window cap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(DecompressOptions::new().with_multi_frame(true))
    }

    /// Creates a new incremental [`StreamDecompressor`] with custom [`DecompressOptions`].
    #[must_use]
    pub fn with_options(options: DecompressOptions) -> Self {
        Self::with_options_and_dictionary(options, &Dictionary::default())
    }

    /// Creates a new incremental [`StreamDecompressor`] using `dictionary` (with multi-frame,
    /// checksum verification, and skippable frames enabled by default).
    #[must_use]
    pub fn with_dictionary(dictionary: &Dictionary) -> Self {
        Self::with_options_and_dictionary(
            DecompressOptions::new().with_multi_frame(true),
            dictionary,
        )
    }

    /// Creates a new incremental [`StreamDecompressor`] with custom [`DecompressOptions`] and
    /// `dictionary`.
    #[must_use]
    pub fn with_options_and_dictionary(
        options: DecompressOptions,
        dictionary: &Dictionary,
    ) -> Self {
        Self::from_owned_dictionary(options, dictionary.clone())
    }

    pub(crate) fn from_owned_dictionary(options: DecompressOptions, dict: Dictionary) -> Self {
        StreamDecompressor {
            max_window_bytes: options.max_window_bytes(),
            options,
            dict,
            frame: StreamFrameDecoder::default(),
            ring: RingWindow::default(),
            state: DecState::Magic {
                buf: [0; 4],
                len: 0,
            },
            block_buf: Vec::new(),
            xxh64: Xxh64State::new(0),
            frames_decoded: 0,
        }
    }

    /// Sets the maximum history window size (in bytes) that a frame header may request before
    /// [`StreamDecompressor`] refuses it.
    pub fn set_max_window_bytes(&mut self, max_window_bytes: usize) {
        self.max_window_bytes = max_window_bytes;
    }

    /// Builder-style setter for [`Self::set_max_window_bytes`].
    #[must_use]
    pub const fn with_max_window_bytes(mut self, max_window_bytes: usize) -> Self {
        self.max_window_bytes = max_window_bytes;
        self
    }

    /// Configured upper bound (in bytes) on the circular history window.
    #[must_use]
    pub const fn max_window_bytes(&self) -> usize {
        self.max_window_bytes
    }

    /// Resets the state machine to decode a new stream while keeping allocated scratch buffers.
    pub fn reset(&mut self) {
        self.ring.reset_for_frame(0);
        self.block_buf.clear();
        self.xxh64 = Xxh64State::new(0);
        self.state = DecState::Magic {
            buf: [0; 4],
            len: 0,
        };
        self.frames_decoded = 0;
    }

    /// Returns `true` when `options.multi_frame == false` and the single frame has completed.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self.state, DecState::Done)
    }

    /// Returns `true` if the decoder is cleanly at a frame boundary (no partial header, block,
    /// skippable payload, or checksum trailer is pending).
    #[must_use]
    pub const fn is_at_frame_boundary(&self) -> bool {
        matches!(self.state, DecState::Magic { len: 0, .. } | DecState::Done)
    }

    fn complete_frame(&mut self) {
        self.frames_decoded += 1;
        self.ring.reset_for_frame(0);
        self.state = if self.options.multi_frame {
            DecState::Magic {
                buf: [0; 4],
                len: 0,
            }
        } else {
            DecState::Done
        };
    }

    fn execute_ready_block(
        &mut self,
        last_block: bool,
        block_type: u8,
        block_len: usize,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<bool, DecompressError> {
        let out_before = out.len();
        self.frame.decode_block_into_ring(
            RawBlock {
                block_type,
                block_len,
                payload,
            },
            out,
            out_before,
            &mut self.ring,
            &self.dict,
            self.options.strict,
        )?;

        if self.frame.header().content_checksum_flag && self.options.verify_checksum {
            self.xxh64.update(&out[out_before..]);
        }

        if last_block {
            self.frame.finish_frame()?;
            if self.frame.header().content_checksum_flag {
                self.state = DecState::Checksum {
                    buf: [0; 4],
                    len: 0,
                };
                Ok(false)
            } else {
                self.complete_frame();
                Ok(true)
            }
        } else {
            self.state = DecState::BlockHeader {
                buf: [0; 3],
                len: 0,
            };
            Ok(false)
        }
    }

    /// Advances the pull-push state machine by at most one block (appending at most one block's
    /// worth of uncompressed output to `out`) so callers such as `io::Decoder` can bound output
    /// buffer growth per read.
    ///
    /// # Errors
    ///
    /// Returns a [`DecompressError`] if a frame header, block, `Frame_Content_Size`, dictionary
    /// ID, window limit, or `XXH64` content checksum is invalid.
    #[allow(clippy::too_many_lines)]
    pub fn decompress_step(
        &mut self,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<StreamProgress, DecompressError> {
        let mut pos = 0usize;
        let out_start = out.len();
        let mut frame_finished = false;

        while pos < input.len() && out.len() == out_start && !frame_finished {
            match self.state {
                DecState::Done => break,
                DecState::Magic { mut buf, mut len } => {
                    let take = (4 - len).min(input.len() - pos);
                    buf[len..len + take].copy_from_slice(&input[pos..pos + take]);
                    pos += take;
                    len += take;
                    if len < 4 {
                        self.state = DecState::Magic { buf, len };
                        break;
                    }
                    let magic = u32::from_le_bytes(buf);
                    if magic == ZSTD_MAGIC_NUMBER {
                        self.state = DecState::FrameHeader {
                            buf: [0; 14],
                            len: 0,
                            needed: 1,
                        };
                    } else if self.options.allow_skippable
                        && (SKIPPABLE_MAGIC_LOW..=SKIPPABLE_MAGIC_HIGH).contains(&magic)
                    {
                        self.state = DecState::SkipHeader {
                            buf: [0; 4],
                            len: 0,
                        };
                    } else {
                        return Err(DecompressError::from_invalid_magic());
                    }
                }
                DecState::FrameHeader {
                    mut buf,
                    mut len,
                    mut needed,
                } => {
                    if len == 0 {
                        buf[0] = input[pos];
                        pos += 1;
                        len = 1;
                        let desc = buf[0];
                        let fcs_flag = (desc >> 6) as usize;
                        let single_segment = (desc >> 5) & 1 != 0;
                        let dict_flag = (desc & 3) as usize;
                        let window_bytes = usize::from(!single_segment);
                        let dict_bytes = [0usize, 1, 2, 4][dict_flag];
                        let fcs_bytes = if single_segment || fcs_flag != 0 {
                            [1usize, 2, 4, 8][fcs_flag]
                        } else {
                            0
                        };
                        needed = 1 + window_bytes + dict_bytes + fcs_bytes;
                    }
                    if len < needed {
                        let take = (needed - len).min(input.len() - pos);
                        buf[len..len + take].copy_from_slice(&input[pos..pos + take]);
                        pos += take;
                        len += take;
                    }
                    if len < needed {
                        self.state = DecState::FrameHeader { buf, len, needed };
                        break;
                    }
                    let header = parse_frame_header_from_slice(&buf[..needed])?;
                    if header.window_size > self.max_window_bytes as u64 {
                        return Err(DecompressError::from_window_too_large());
                    }
                    let win_cap = if self.dict.as_content().is_empty() {
                        header.window_size as usize
                    } else {
                        (header.window_size as usize).saturating_add(self.dict.as_content().len())
                    };
                    self.ring.reset_for_frame(win_cap);
                    self.frame.start_frame(header, &self.dict)?;
                    self.xxh64 = Xxh64State::new(0);
                    self.state = DecState::BlockHeader {
                        buf: [0; 3],
                        len: 0,
                    };
                }
                DecState::SkipHeader { mut buf, mut len } => {
                    let take = (4 - len).min(input.len() - pos);
                    buf[len..len + take].copy_from_slice(&input[pos..pos + take]);
                    pos += take;
                    len += take;
                    if len < 4 {
                        self.state = DecState::SkipHeader { buf, len };
                        break;
                    }
                    let skip_len = u64::from(u32::from_le_bytes(buf));
                    if skip_len == 0 {
                        self.complete_frame();
                        frame_finished = true;
                    } else {
                        self.state = DecState::SkipPayload {
                            remaining: skip_len,
                        };
                    }
                }
                DecState::SkipPayload { mut remaining } => {
                    let avail = (input.len() - pos) as u64;
                    let drop_n = remaining.min(avail);
                    pos += drop_n as usize;
                    remaining -= drop_n;
                    if remaining == 0 {
                        self.complete_frame();
                        frame_finished = true;
                    } else {
                        self.state = DecState::SkipPayload { remaining };
                        break;
                    }
                }
                DecState::BlockHeader { mut buf, mut len } => {
                    let take = (3 - len).min(input.len() - pos);
                    buf[len..len + take].copy_from_slice(&input[pos..pos + take]);
                    pos += take;
                    len += take;
                    if len < 3 {
                        self.state = DecState::BlockHeader { buf, len };
                        break;
                    }
                    let hdr =
                        u32::from(buf[0]) | (u32::from(buf[1]) << 8) | (u32::from(buf[2]) << 16);
                    let last_block = (hdr & 1) != 0;
                    let block_type = ((hdr >> 1) & 3) as u8;
                    let block_len = (hdr >> 3) as usize;
                    let payload_len = match block_type {
                        0 | 2 => block_len,
                        1 => 1,
                        _ => return Err(DecompressError::from_corrupted()),
                    };
                    if payload_len > ZSTD_BLOCK_SIZE_MAX
                        || (self.options.strict && block_len > ZSTD_BLOCK_SIZE_MAX)
                    {
                        return Err(DecompressError::from_corrupted());
                    }
                    self.block_buf.clear();
                    if payload_len == 0 {
                        frame_finished =
                            self.execute_ready_block(last_block, block_type, block_len, &[], out)?;
                    } else {
                        self.state = DecState::BlockPayload {
                            last_block,
                            block_type,
                            block_len,
                            payload_len,
                        };
                    }
                }
                DecState::BlockPayload {
                    last_block,
                    block_type,
                    block_len,
                    payload_len,
                } => {
                    if self.block_buf.is_empty() && input.len() - pos >= payload_len {
                        let slice = &input[pos..pos + payload_len];
                        pos += payload_len;
                        frame_finished = self
                            .execute_ready_block(last_block, block_type, block_len, slice, out)?;
                    } else {
                        let need = payload_len - self.block_buf.len();
                        let take = need.min(input.len() - pos);
                        if self.block_buf.capacity() < payload_len {
                            self.block_buf.reserve(payload_len - self.block_buf.len());
                        }
                        self.block_buf.extend_from_slice(&input[pos..pos + take]);
                        pos += take;
                        if self.block_buf.len() == payload_len {
                            let payload = core::mem::take(&mut self.block_buf);
                            let res = self.execute_ready_block(
                                last_block, block_type, block_len, &payload, out,
                            );
                            self.block_buf = payload;
                            self.block_buf.clear();
                            frame_finished = res?;
                        }
                    }
                }
                DecState::Checksum { mut buf, mut len } => {
                    let take = (4 - len).min(input.len() - pos);
                    buf[len..len + take].copy_from_slice(&input[pos..pos + take]);
                    pos += take;
                    len += take;
                    if len < 4 {
                        self.state = DecState::Checksum { buf, len };
                        break;
                    }
                    if self.options.verify_checksum {
                        let expected = u32::from_le_bytes(buf);
                        let actual = self.xxh64.finish() as u32;
                        if actual != expected {
                            return Err(DecompressError::from_checksum_mismatch());
                        }
                    }
                    self.complete_frame();
                    frame_finished = true;
                }
            }
        }

        Ok(StreamProgress {
            bytes_read: pos,
            bytes_written: out.len() - out_start,
            frame_finished,
        })
    }

    /// Feeds a compressed `input` chunk into the streaming decoder, appending all decoded
    /// uncompressed bytes to `out` and returning the number of uncompressed bytes appended.
    ///
    /// Call [`Self::finish`] once the end of the compressed stream is reached to verify that
    /// no frame or checksum trailer was truncated.
    ///
    /// # Errors
    ///
    /// Returns a [`DecompressError`] if any header, block, dictionary ID, `Frame_Content_Size`,
    /// window size limit, or `XXH64` content checksum is invalid.
    pub fn decompress_chunk(
        &mut self,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<usize, DecompressError> {
        let mut pos = 0usize;
        let out_start = out.len();
        while pos < input.len() && !self.is_finished() {
            let step = self.decompress_step(&input[pos..], out)?;
            pos += step.bytes_read;
            if step.bytes_read == 0 && step.bytes_written == 0 && !step.frame_finished {
                break;
            }
        }
        Ok(out.len() - out_start)
    }

    /// Verifies at end-of-stream that no Zstandard or skippable frame was truncated mid-stream.
    ///
    /// # Errors
    ///
    /// Returns [`DecompressError`] with [`DecompressErrorKind::UnexpectedEof`](crate::DecompressErrorKind::UnexpectedEof)
    /// if the stream ended in the middle of a frame header, block, checksum trailer, or
    /// skippable frame (or if `options.multi_frame == false` and zero frames were decoded).
    pub fn finish(&mut self) -> Result<(), DecompressError> {
        match self.state {
            DecState::Done => Ok(()),
            DecState::Magic { len: 0, .. }
                if self.options.multi_frame || self.frames_decoded > 0 =>
            {
                Ok(())
            }
            _ => Err(DecompressError::from_unexpected_eof()),
        }
    }
}
