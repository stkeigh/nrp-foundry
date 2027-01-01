# Guide

[Overview](../README.md) · **Guide** · [Verification](verification.md) · [Performance](performance.md)

---

- [Cargo features](#cargo-features)
- [Blocks](#blocks)
- [How channels are compressed](#how-channels-are-compressed)
- [Compressing](#compressing)
- [Decompressing](#decompressing)
- [Reusing state and subsampling](#reusing-state-and-subsampling)
- [Core building-block codecs](#core-building-block-codecs)
- [Correspondence with OpenEXRCore](#correspondence-with-openexrcore)
- [Differences from OpenEXRCore](#differences-from-openexrcore)

## Cargo features

| Feature | Default | Description |
|---|---|---|
| `dwa` | Yes | Enables `openexr_nrp::dwa` (`DWAA` / `DWAB` block codecs and perceptual lookup tables) |

Every build configuration is `#![no_std]` (`core` + `alloc`). Downstream crates that only need
`half`, `rle`, `zip` (including raw predictor/interleave primitives), and `huf` can disable
default features (`default-features = false`) to omit `dwa` and its embedded 256 KiB perceptual
lookup tables.

## Blocks

A `.exr` file compressed with DWAA stores its image in blocks of 32 lines, and with DWAB in
blocks of 256; the last block of an image, or a tile, may be shorter. Both use the same
coding. A block's uncompressed form, which `compress` takes and `decompress` produces, holds
its lines one after another, and each line holds each sampled channel's values in turn, in
the order of `channels` (a file's order: sorted by name). Values are little-endian, of each
channel's `PixelType`: 16-bit halves, 32-bit floats or 32-bit unsigned integers.

## How channels are compressed

A channel's name, after its last `.`, and its type decide how it is compressed:

| Suffix | Types | Compression |
|---|---|---|
| `R`, `G` and `B` of one layer (same sampling) | Half or float | Converted to Y'CbCr together, then a lossy DCT |
| `R`, `G` or `B` alone, `Y`, `BY`, `RY` | Half or float | A lossy DCT |
| `A` | Any | Run-length coding, then zlib: lossless |
| Anything else | Any | zlib: lossless |

Standalone lossy DCT channels (`Y`, `BY`, `RY`, or an isolated `R`, `G` or `B` without a
matching `R`/`G`/`B` triplet) are converted to a perceptual scale before the DCT unless the
file marks them as linear (`Channel::linear`). Note that OpenEXRCore **always** applies the
perceptual scale to `R`, `G` and `B` channels converted to Y'CbCr together, ignoring
`Channel::linear` on them. Quantised DCT coefficients are run-length coded; the AC
coefficients are then Huffman coded, or, as OpenEXR does for the tiles of DWAA, compressed
with zlib (`AcCompression::Deflate`).

A block records the rules it was compressed with, so a block written by another
implementation with other rules decompresses as that implementation intended. Blocks of
version 1 of the format, which record none, use OpenEXR's older, case-insensitive rules.

## Compressing

`compress` takes the level of the file's `dwaCompressionLevel` attribute,
`dwa::DEFAULT_LEVEL` (`45.0`) by default: higher levels quantise more coarsely, making
smaller and lossier blocks.

When a block does not shrink (`packed.len() == raw.len()`), `compress` returns a byte-for-byte
copy of `raw` unchanged, matching how OpenEXR stores an incompressible chunk verbatim in the
file.

```rust
use openexr_nrp::{Error, PixelType};
use openexr_nrp::dwa::{AcCompression, Channel, DEFAULT_LEVEL, compress};

let channels = [Channel { name: "Y", pixel_type: PixelType::Float, linear: false }];
let raw = vec![0u8; 8 * 8 * 4];
let block = compress(&raw, &channels, 8, 8, DEFAULT_LEVEL, AcCompression::Huffman).unwrap();

// The raw block must be the size the channels, width and lines make.
assert_eq!(
    compress(&raw[1..], &channels, 8, 8, DEFAULT_LEVEL, AcCompression::Huffman),
    Err(Error::InvalidArgument)
);
```

## Decompressing

`decompress` writes a DWA-encoded block's lines into a buffer of its exact uncompressed size
(`Error::InvalidArgument` is returned upfront if `out` has any other length). A block that
OpenEXRCore refuses fails with the `Error` it reports: `Error::CorruptChunk` for most damage,
`Error::BadChunkLeader` for a later version of the format, and `Error::OutOfMemory` or
`Error::ArgumentOutOfRange` where OpenEXRCore gives those. `Error::code` and
`Error::from_code` convert to and from OpenEXRCore's `exr_result_t` numbers.

Because OpenEXR stores incompressible chunks uncompressed (`data.len() == out.len()`),
`dwa::decompress_chunk` automatically copies `data` into `out` when `data.len() == out.len()`
and delegates to `dwa::decompress` otherwise.

## Reusing state and subsampling

`dwa::Context` reuses `libdeflate_nrp` and Huffman scratch buffers across scanline or tile
blocks (`Context::compress_into`, `Context::decompress_chunk`). Per-channel horizontal and
vertical subsampling (`xSampling`, `ySampling`) is supported via `Channel::with_sampling` /
`dwa::SubsampledChannel` with `compress_subsampled` and `decompress_subsampled_chunk`:

```rust
use openexr_nrp::PixelType;
use openexr_nrp::dwa::{
    AcCompression, Channel, Context, DEFAULT_LEVEL, compress_subsampled,
    decompress_subsampled_chunk,
};

let mut ctx = Context::new();
let channels = [Channel { name: "Y", pixel_type: PixelType::Half, linear: false }];
let raw = vec![0u8; 16 * 16 * 2];
let mut packed = Vec::new();
ctx.compress_into(&raw, &channels, 16, 16, DEFAULT_LEVEL, AcCompression::Huffman, &mut packed)
    .unwrap();
let mut out = vec![0u8; raw.len()];
ctx.decompress_chunk(&packed, &channels, 16, 16, &mut out).unwrap();

// 4:2:0 subsampled chroma channels alongside full-resolution luma.
let yc = [
    Channel { name: "BY", pixel_type: PixelType::Half, linear: false }.with_sampling(2, 2),
    Channel { name: "RY", pixel_type: PixelType::Half, linear: false }.with_sampling(2, 2),
    Channel { name: "Y", pixel_type: PixelType::Half, linear: false }.with_sampling(1, 1),
];
let yc_raw = vec![0u8; 16 * 16 * 2 + 2 * (8 * 8 * 2)];
let yc_packed =
    compress_subsampled(&yc_raw, &yc, 16, 16, DEFAULT_LEVEL, AcCompression::Huffman).unwrap();
let mut yc_out = vec![0u8; yc_raw.len()];
decompress_subsampled_chunk(&yc_packed, &yc, 16, 16, &mut yc_out).unwrap();
```

## Core building-block codecs

OpenEXRCore's stateless building-block codecs are always available (with or without `dwa`):

- `openexr_nrp::half` (`half_to_float`, `float_to_half`, `f16c_to_float`, `f16c_to_half`)
- `openexr_nrp::rle` (`compress`, `decompress` — OpenEXR signed PackBits RLE)
- `openexr_nrp::zip`:
  - `predict_and_interleave`, `encode_predictor_interleave`, `deinterleave_and_reconstruct`
    (and `deconstruct_bytes` / `reconstruct_bytes`): OpenEXR's even/odd byte split and `+128`
    delta predictor, usable standalone with `rle` or an external zlib coder such as
    `miniz_nrp` in `tinyexr_nrp`.
  - `compress` (`zip::DEFAULT_LEVEL` = `zip::Level::L4`), `compress_at_level` (`zip::Level::L0`
    through `zip::Level::L12`), and `decompress`.
- `openexr_nrp::huf` (`compress`, `decompress` — OpenEXR 16-bit PIZ/DWA Huffman coder)

```rust
use openexr_nrp::{float_to_half, half_to_float, huf, rle, zip};

assert_eq!(half_to_float(float_to_half(1.5)), 1.5);

let bytes = b"OpenEXR lossless building blocks! ".repeat(8);

// Raw predictor + byte-split primitives (zero-allocation into caller-provided slices).
let mut predicted = vec![0u8; bytes.len()];
zip::predict_and_interleave(&bytes, &mut predicted);
assert_eq!(predicted, zip::encode_predictor_interleave(&bytes));
let mut reconstructed = vec![0u8; bytes.len()];
zip::deinterleave_and_reconstruct(&predicted, &mut reconstructed);
assert_eq!(reconstructed, bytes);

let rle_stream = rle::compress(&predicted);
let mut rle_pred = vec![0u8; bytes.len()];
rle::decompress(&rle_stream, &mut rle_pred).unwrap();
zip::deinterleave_and_reconstruct(&rle_pred, &mut reconstructed);
assert_eq!(reconstructed, bytes);

// Default level 4 or any libdeflate_nrp level from 0 through 12.
let zip_stream = zip::compress_at_level(&bytes, zip::Level::L12);
let mut zip_out = vec![0u8; bytes.len()];
zip::decompress(&zip_stream, &mut zip_out).unwrap();
assert_eq!(zip_out, bytes);

let symbols: Vec<u16> = (0..256).map(|i| i % 17).collect();
let huf_stream = huf::compress(&symbols).unwrap();
let mut huf_out = vec![0u16; symbols.len()];
huf::decompress(&huf_stream, &mut huf_out).unwrap();
assert_eq!(huf_out, symbols);
```

## Correspondence with OpenEXRCore

| OpenEXRCore | openexr_nrp |
|---|---|
| `DwaCompressor_compress` (through `internal_exr_apply_dwaa` and `_dwab`) | `dwa::compress` / `dwa::Context::compress_into` |
| `DwaCompressor_uncompress` (through `internal_exr_undo_dwaa` and `_dwab`) | `dwa::decompress` / `dwa::decompress_chunk` |
| `exr_attr_chlist_entry_t` | `dwa::Channel` / `dwa::SubsampledChannel` |
| `imath_half_to_float`, `imath_float_to_half`, F16C conversions | `half::{half_to_float, float_to_half, f16c_to_float, f16c_to_half}` |
| `internal_rle_compress`, `internal_rle_decompress` | `rle::{compress, decompress}` |
| `internal_zip_deconstruct_bytes`, `internal_zip_reconstruct_bytes` | `zip::{predict_and_interleave, encode_predictor_interleave, deinterleave_and_reconstruct}` |
| `internal_exr_apply_zip`, `internal_exr_undo_zip` | `zip::{compress, compress_at_level, decompress}` |
| `internal_huf_compress`, `internal_huf_decompress` | `huf::{compress, decompress}` |
| `EXR_PIXEL_UINT`, `EXR_PIXEL_HALF`, `EXR_PIXEL_FLOAT` | `PixelType::Uint`, `Half`, `Float` |
| `STATIC_HUFFMAN`, `DEFLATE` | `AcCompression::Huffman`, `AcCompression::Deflate` |
| `exr_result_t` | `Error` (`Error::code`, `Error::from_code`) |

## Differences from OpenEXRCore

- **A block at a time.** Blocks are given as bytes with a list of channels, rather than
  through OpenEXRCore's encode and decode pipelines and its chunk tables.

- **The same arithmetic everywhere.** OpenEXRCore chooses its code by the processor: with
  AVX and F16C it uses SIMD conversions and transforms whose rounding and NaN handling differ
  from its scalar code. This crate always reproduces the x86-64 AVX and F16C results.

- **Fixed lookup tables.** OpenEXRCore builds its tables for the perceptual scale with the C
  library's `powf` and `logf`; this crate embeds the tables glibc's functions produce
  (`src/dwa/to_linear.bin` and `src/dwa/to_nonlinear.bin`).
