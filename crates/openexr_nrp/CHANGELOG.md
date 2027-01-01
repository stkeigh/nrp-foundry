# Changelog

## 0.4.1

- Consolidated into the [nrp-foundry](https://github.com/stkeights/nrp-foundry) monorepo, with
  documentation at <https://stkeights.github.io/nrp-foundry/crates/openexr_nrp/>.

## 0.4.0

- **Leaner builds and levels 10 to 12.** `dwa` is now a default feature, so crates that only
  need `half`, `rle`, `zip` and `huf` can turn default features off. Added zero-allocation
  `zip::predict_and_interleave` and `zip::deinterleave_and_reconstruct`, ZIP compression at
  libdeflate_nrp levels 10 to 12, fixes in the RLE and ZIP codecs, and the `codecs` example.
  Now uses libdeflate_nrp 0.4.

- **`#![no_std]` targets checked in CI, and fuzzing.** CI now builds with default features
  off for `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`. Added `cargo fuzz` targets
  (`fuzz/`) and a `fuzz_smoke` test, and docs.rs now builds with every feature.

- The repository moved to <https://github.com/stkeights/nrp-foundry/tree/main/crates/openexr_nrp>.

## 0.3.0

- **OpenEXRCore stateless codecs and channel subsampling.** Exposed OpenEXRCore's `half`
  (`f16_to_f32`, `f32_to_f16` and slice helpers), `rle`, `zip` (ZIP/ZIPS byte predictor,
  interleave and zlib), and `huf` (`compress`, `decompress` and `compress_bound`) codecs, and
  added per-channel `x_samples` / `y_samples` subsampling (`Channel::with_subsampling`)
  alongside `dwa::Context` (`compress_into`, `decompress_chunk`) and `dwa::DEFAULT_LEVEL`.

- **`#![no_std]` and reusable contexts.** The crate is now `#![no_std]` (using `core`, `alloc`
  and `libdeflate_nrp` 0.3), reuses `libdeflate_nrp`'s `Compressor` and zero-allocation
  `Decompressor`, and replaces per-channel `Vec` row layouts with stack `Copy` offsets.

- **Checked layout arithmetic and portable NaNs.** Validated `out.len()` upfront in
  `dwa::decompress`, replaced unchecked layout multiplications and `f32` block rounding with
  checked integer arithmetic, lazily allocated zero-length unpacked streams, and made `csc709`
  NaN handling portable across architectures.

- Output is unchanged, checked against OpenEXRCore on 400,000 blocks written and 400,000
  damaged blocks read.

## 0.2.1

- **Stricter lints, enforced in CI.** `Cargo.toml` turns on clippy's pedantic group for every
  target, and forbids `unsafe` code in the tests, examples and benchmarks as well as the
  library. Functions that return a `Result` document their errors.

- **Idiomatic internals.** The DWA block's eleven counters are a `Counters` struct that reads,
  writes and checks itself, in place of indexes into an array; the parts of a compressed
  block, the layout of its lines and the encoder's state are structs of their own. The
  Huffman decoders keep their position in `HufReader`, `BitCursor` and `FastBits` in place of
  long lists of arguments, and nothing in the library calls `expect`.

- Output is unchanged, checked against OpenEXRCore on 400,000 blocks written and 400,000
  damaged blocks read, and the codec runs 0.26% fewer instructions.

## 0.2.0

- **Breaking: an idiomatic API.** A channel's type is a `PixelType` (`Uint`, `Half`,
  `Float`) in place of OpenEXR's numbers, and `Channel::p_linear` is `Channel::linear`.
  Errors are an `Error` enum (`OutOfMemory`, `InvalidArgument`, `ArgumentOutOfRange`,
  `BadChunkLeader`, `CorruptChunk`), whose `code()` gives OpenEXRCore's number, in place of
  integer codes. `dwa::compress` takes an `AcCompression` (`Huffman` or `Deflate`) in place
  of a `bool`, and returns a `Result`, refusing a raw block of the wrong size;
  `dwa::uncompress` is `dwa::decompress`. The `compression` module is no longer public.

- **Faster.** Compression is 15% to 17% faster and decompression 34% to 39% (see
  [Performance](docs/performance.md)). Output is unchanged, checked against OpenEXRCore on
  400,000 blocks written and 400,000 damaged blocks read.

- **Rewritten as idiomatic Rust.** The code no longer mirrors the original's C line by line.

- **Documentation.** Every public item is documented, the README is a short overview, and
  the detail is in [Guide](docs/guide.md), [Verification](docs/verification.md) and
  [Performance](docs/performance.md).

## 0.1.0

- First release: the port of OpenEXRCore's DWAA and DWAB compressions, with its zlib streams, moved out of [rustbcx](https://github.com/stkeights/nrp-foundry/tree/main/crates/rustbcx), where
  it was `rustbcx::dwa` and the OpenEXR side of `rustbcx::libdeflate`.
