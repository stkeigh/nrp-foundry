# Changelog

## 0.3.1

- Consolidated into the [nrp-foundry](https://github.com/stkeights/nrp-foundry) monorepo, with
  documentation at <https://stkeights.github.io/nrp-foundry/crates/theora_nrp/>.

## 0.3.0

- **`OgvReader`: `.ogv` file playback and seeking.** Added `OgvReader` (with `std`), which
  reads `.ogv` files frame by frame, reports duration and frame count, and seeks to any frame
  or time by two-pass Ogg bisection, with `DecodedFrame` and `OgvReadError`. Added
  `ColorMatrix` (BT.601 and BT.709, chosen with `ColorMatrix::for_info`) and the `*_matrix`
  conversions to RGB, RGBA and BGRA, and the `ogv_seek` example. Now uses ogg_nrp 0.3.

- **`#![no_std]` targets checked in CI, and fuzzing.** CI now builds with default features
  off for `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`. Added `cargo fuzz` targets
  (`fuzz/`) and a `fuzz_smoke` test, and docs.rs now builds with every feature.

- The repository moved to <https://github.com/stkeights/nrp-foundry/tree/main/crates/theora_nrp>.

## 0.2.0

- **High-level `.ogv` decoder and Y'CbCr colour conversion.** Added `OgvDecoder` for demuxing
  and decoding `.ogv` streams (finding the Theora bitstream alongside Vorbis or other tracks,
  handling skeleton headers and 0-byte frame packets), cropped BT.601 full- and studio-range
  4:2:0 / 4:2:2 / 4:4:4 Y'CbCr-to-RGB, RGBA and BGRA conversion (`ycbcr_to_rgb`,
  `ycbcr_to_rgba`, `ycbcr_to_bgra`), `DecCtx::alloc_with_max_pixels`,
  `Info::granule_keyframe`, `ImgPlane::rows`, and typed `TheoraError`.

- **`#![no_std]` support and updated `ogg_nrp` 0.2.** Disabling default features builds with
  `#![no_std]` and `alloc`.

- **Faster frame decoding and 32-bit safety fixes.** Stored the decode `Pipeline` inline on
  `DecCtx` (eliminating per-frame buffer allocations), flattened `HuffTree` nodes into
  contiguous arrays, added a DC-only `frag_recon_dc` fast path and slice-based vertical loop
  filter, guarded 32-bit superblock/macroblock/plane dimension overflows, and guarded
  `i64::MAX` / zero-FPS edge cases in `granule_time` and `set_granpos`.

- Output is unchanged, checked against `libtheoradec` 1.1.1 across all post-processing levels.

## 0.1.0

- First release: a native port of the decoder of [libtheora](https://github.com/xiph/theora)
  1.1.1 by the Xiph.Org Foundation, `libtheoradec`, moved out of Noolith (a game of the
  author's), where it was `theora-rs`: `decode_headerin` with `Info`, `Comment` and
  `SetupInfo` for the headers, `DecCtx` for the frames, post-processing at levels 0 to 7, and
  `th_decode_ctl`'s other requests as methods. Its packets come from
  [ogg_nrp](https://github.com/stkeights/nrp-foundry/tree/main/crates/ogg_nrp), the port of libogg.

- **Checked against libtheora.** Every plane of every frame matches libtheora's, at every
  post-processing level, on twenty-six videos whole and damaged (see
  [Verification](docs/verification.md)).

- **Faster than libtheora's plain C.** About 30% less time on a game's video (see
  [Performance](docs/performance.md)).
