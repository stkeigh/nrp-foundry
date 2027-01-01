//! Streaming `std::io::{Read, Write}` adapters for Zstandard compression and decompression,
//! wired directly onto [`StreamCompressor`] and [`StreamDecompressor`].
//!
//! - [`Encoder`] wraps any [`Write`] sink and flushes Zstandard compressed blocks (`<= 128 KiB`
//!   raw size) incrementally as [`Write::write`] is called, keeping memory strictly bounded by
//!   the active sliding window. Call [`Encoder::finish`] when all data has been written to emit
//!   `Last_Block = 1` (and optional `XXH64` content checksum) and recover the inner writer.
//! - [`Decoder`] wraps any [`Read`] source and streams arbitrarily large multi-block and
//!   multi-frame Zstandard inputs (including skippable frames) in constant `O(window_size)` RAM.
//!
//! ```
//! use std::io::{Read, Write};
//! use zstd_nrp::Level;
//! use zstd_nrp::io::{Decoder, Encoder};
//!
//! let input = b"streaming zstandard compression in pure safe Rust! ".repeat(200);
//!
//! let mut encoder = Encoder::new(Vec::new(), Level::DEFAULT);
//! encoder.write_all(&input).unwrap();
//! let compressed = encoder.finish().unwrap();
//!
//! let mut decoder = Decoder::new(&compressed[..]);
//! let mut output = Vec::new();
//! decoder.read_to_end(&mut output).unwrap();
//! assert_eq!(output, input);
//! ```

use core::fmt;
use std::io::{self, Read, Write};

use super::Level;
use super::stream::{StreamCompressor, StreamDecompressor};
use super::zstd_compress::CompressOptions;
use super::zstd_decompress::{DecompressOptions, Dictionary};

/// Fixed compressed read-ahead buffer size in [`Decoder`] (8 KiB).
const DECODER_READ_BUF_SIZE: usize = 8 * 1024;

/// Streaming Zstandard compressor implementing [`std::io::Write`], backed by
/// [`StreamCompressor`].
///
/// Emits the Zstandard frame header on the first write and flushes compressed blocks
/// (`<= 128 KiB` raw size) incrementally as [`Write::write`] is called so multi-megabyte or
/// multi-gigabyte streams use constant `O(window_size)` RAM.
pub struct Encoder<W: Write> {
    writer: Option<W>,
    options: CompressOptions,
    compressor: StreamCompressor,
    out_buf: Vec<u8>,
    finished: bool,
}

impl<W: Write + fmt::Debug> fmt::Debug for Encoder<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("writer", &self.writer)
            .field("options", &self.options)
            .field("compressor", &self.compressor)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<W: Write> Encoder<W> {
    /// Creates a new [`Encoder`] writing a Zstandard frame at `level` to `writer` (customize
    /// checksums via [`Encoder::with_options`]).
    #[must_use]
    pub fn new(writer: W, level: Level) -> Self {
        Self::with_options(writer, CompressOptions::new(level))
    }

    /// Creates a new [`Encoder`] with custom [`CompressOptions`].
    #[must_use]
    pub fn with_options(writer: W, options: CompressOptions) -> Self {
        Encoder {
            writer: Some(writer),
            options,
            compressor: StreamCompressor::with_options(options),
            out_buf: Vec::new(),
            finished: false,
        }
    }

    /// Creates a new [`Encoder`] at `level` initialized with `dictionary`.
    #[must_use]
    pub fn with_dictionary(writer: W, level: Level, dictionary: &Dictionary) -> Self {
        Self::with_options_and_dictionary(writer, CompressOptions::new(level), dictionary)
    }

    /// Creates a new [`Encoder`] with custom [`CompressOptions`] and `dictionary`.
    #[must_use]
    pub fn with_options_and_dictionary(
        writer: W,
        options: CompressOptions,
        dictionary: &Dictionary,
    ) -> Self {
        Encoder {
            writer: Some(writer),
            options,
            compressor: StreamCompressor::with_options_and_dictionary(options, dictionary),
            out_buf: Vec::new(),
            finished: false,
        }
    }

    /// Shared reference to the underlying writer.
    ///
    /// # Panics
    ///
    /// Panics only if called after [`Encoder::finish`] has already taken the writer (which
    /// consumes `self`).
    #[must_use]
    pub fn get_ref(&self) -> &W {
        self.writer
            .as_ref()
            .expect("writer is present until finish")
    }

    /// Mutable reference to the underlying writer.
    ///
    /// # Panics
    ///
    /// Panics only if called after [`Encoder::finish`] has already taken the writer (which
    /// consumes `self`).
    pub fn get_mut(&mut self) -> &mut W {
        self.writer
            .as_mut()
            .expect("writer is present until finish")
    }

    /// Finishes the Zstandard frame without consuming `self`. Subsequent writes after
    /// `try_finish` return [`io::ErrorKind::BrokenPipe`].
    ///
    /// # Errors
    ///
    /// Propagates any [`io::Error`] from writing the final block or checksum to the inner
    /// writer.
    pub fn try_finish(&mut self) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        let Some(writer) = self.writer.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot finish a zstd Encoder whose writer was already taken",
            ));
        };
        self.out_buf.clear();
        self.compressor
            .finish(&mut self.out_buf)
            .map_err(io::Error::from)?;
        if !self.out_buf.is_empty() {
            writer.write_all(&self.out_buf)?;
            self.out_buf.clear();
        }
        self.finished = true;
        Ok(())
    }

    /// Completes the Zstandard frame, writes all remaining compressed blocks and any
    /// configured checksum, and returns the underlying writer.
    ///
    /// # Errors
    ///
    /// Propagates any [`io::Error`] encountered while writing the final frame bytes.
    pub fn finish(mut self) -> io::Result<W> {
        self.try_finish()?;
        self.writer
            .take()
            .ok_or_else(|| io::Error::other("zstd Encoder writer already taken"))
    }

    /// Finishes the Zstandard frame and returns the underlying writer (alias for
    /// [`Encoder::finish`]).
    ///
    /// # Errors
    ///
    /// Propagates any [`io::Error`] encountered while finishing the frame.
    pub fn into_inner(self) -> io::Result<W> {
        self.finish()
    }
}

impl<W: Write> Write for Encoder<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot write to a finished zstd Encoder",
            ));
        }
        let Some(writer) = self.writer.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot write to a finished zstd Encoder",
            ));
        };
        self.out_buf.clear();
        self.compressor
            .update(data, &mut self.out_buf)
            .map_err(io::Error::from)?;
        if !self.out_buf.is_empty() {
            writer.write_all(&self.out_buf)?;
            self.out_buf.clear();
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot flush a finished zstd Encoder",
            ));
        }
        let Some(writer) = self.writer.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot flush a finished zstd Encoder",
            ));
        };
        self.out_buf.clear();
        self.compressor
            .flush_block(&mut self.out_buf)
            .map_err(io::Error::from)?;
        if !self.out_buf.is_empty() {
            writer.write_all(&self.out_buf)?;
            self.out_buf.clear();
        }
        writer.flush()
    }
}

impl<W: Write> Drop for Encoder<W> {
    fn drop(&mut self) {
        if !self.finished && self.writer.is_some() {
            let _ = self.try_finish();
        }
    }
}

/// Streaming Zstandard decompressor implementing [`std::io::Read`], backed by
/// [`StreamDecompressor`].
///
/// Decodes Zstandard frames block by block on demand in bounded `O(window_size)` RAM, verifying
/// `XXH64` content checksums and `Frame_Content_Size` headers, concatenating multi-frame
/// streams, and skipping skippable frames (`0x184D2A50..=0x184D2A5F`).
pub struct Decoder<R: Read> {
    reader: R,
    options: DecompressOptions,
    decompressor: StreamDecompressor,
    in_buf: Box<[u8; DECODER_READ_BUF_SIZE]>,
    in_pos: usize,
    in_len: usize,
    out_buf: Vec<u8>,
    out_pos: usize,
    eof_reached: bool,
}

impl<R: Read + fmt::Debug> fmt::Debug for Decoder<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("reader", &self.reader)
            .field("options", &self.options)
            .field("buffered_output", &(self.out_buf.len() - self.out_pos))
            .field("max_window_size", &self.decompressor.max_window_bytes())
            .finish_non_exhaustive()
    }
}

impl<R: Read> Decoder<R> {
    /// Creates a new streaming [`Decoder`] over `reader`, enabling `XXH64` checksum
    /// verification, concatenated multi-frame decoding, and skippable frames by default.
    #[must_use]
    pub fn new(reader: R) -> Self {
        Self::with_options(reader, DecompressOptions::new().with_multi_frame(true))
    }

    /// Creates a new streaming [`Decoder`] with custom [`DecompressOptions`].
    #[must_use]
    pub fn with_options(reader: R, options: DecompressOptions) -> Self {
        Self::with_options_and_dictionary(reader, options, Dictionary::default())
    }

    /// Creates a new streaming [`Decoder`] using a parsed [`Dictionary`].
    #[must_use]
    pub fn with_dictionary(reader: R, dictionary: Dictionary) -> Self {
        Self::with_options_and_dictionary(
            reader,
            DecompressOptions::new().with_multi_frame(true),
            dictionary,
        )
    }

    /// Creates a new streaming [`Decoder`] with custom [`DecompressOptions`] and a parsed
    /// [`Dictionary`].
    #[must_use]
    pub fn with_options_and_dictionary(
        reader: R,
        options: DecompressOptions,
        dictionary: Dictionary,
    ) -> Self {
        Decoder {
            reader,
            options,
            decompressor: StreamDecompressor::from_owned_dictionary(options, dictionary),
            in_buf: Box::new([0u8; DECODER_READ_BUF_SIZE]),
            in_pos: 0,
            in_len: 0,
            out_buf: Vec::new(),
            out_pos: 0,
            eof_reached: false,
        }
    }

    /// Sets the maximum window size (in bytes) that a frame header may request before
    /// [`Decoder`] refuses it with [`io::ErrorKind::InvalidData`] (defaults to `128 MiB`, or
    /// `1 << options.max_window_log`).
    pub fn set_max_window_size(&mut self, max_window_size: usize) {
        self.decompressor.set_max_window_bytes(max_window_size);
    }

    /// Shared reference to the underlying reader.
    #[must_use]
    pub fn get_ref(&self) -> &R {
        &self.reader
    }

    /// Mutable reference to the underlying reader.
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.reader
    }

    /// Consumes the [`Decoder`] and returns the underlying reader.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<R: Read> Read for Decoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.out_pos < self.out_buf.len() {
                let avail = &self.out_buf[self.out_pos..];
                let n = avail.len().min(buf.len());
                buf[..n].copy_from_slice(&avail[..n]);
                self.out_pos += n;
                if self.out_pos == self.out_buf.len() {
                    self.out_buf.clear();
                    self.out_pos = 0;
                }
                return Ok(n);
            }

            if self.eof_reached || self.decompressor.is_finished() {
                return Ok(0);
            }

            if self.in_pos == self.in_len {
                let n = loop {
                    match self.reader.read(&mut self.in_buf[..]) {
                        Ok(n) => break n,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                        Err(err) => return Err(err),
                    }
                };
                if n == 0 {
                    self.eof_reached = true;
                    if self.decompressor.is_at_frame_boundary() {
                        return Ok(0);
                    }
                    self.decompressor.finish().map_err(io::Error::from)?;
                    return Ok(0);
                }
                self.in_pos = 0;
                self.in_len = n;
            }

            let step = self
                .decompressor
                .decompress_step(&self.in_buf[self.in_pos..self.in_len], &mut self.out_buf)
                .map_err(io::Error::from)?;
            self.in_pos += step.bytes_read;
        }
    }
}
