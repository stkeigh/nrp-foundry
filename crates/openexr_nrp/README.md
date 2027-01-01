# openexr_nrp

**OpenEXR's DWAA/DWAB and core stateless codecs in pure, safe `#![no_std]` Rust, bit-identical to OpenEXRCore.**

**Overview** · [Guide](docs/guide.md) · [Verification](docs/verification.md) · [Performance](docs/performance.md)

---

`openexr_nrp` is a native `#![no_std]` Rust port of DWAA and DWAB, DreamWorks Animation's lossy
compressions for `.exr` files, together with OpenEXRCore's stateless `half`, `rle`, `zip` and
`huf` building-block codecs, as OpenEXRCore, the C core of
[OpenEXR](https://github.com/AcademySoftwareFoundation/openexr) v3.5.4, implements them. It
compresses and decompresses a block of an image's lines at a time, producing OpenEXRCore's
blocks byte for byte as OpenEXRCore makes them on x86-64, whatever machine it runs on.

## Highlights

- **Bit-identical blocks.** The classification of channels, the conversion to Y'CbCr, the
  forward and inverse DCT, the quantisation, and the RLE, zlib and Huffman coding all match
  OpenEXRCore on an x86-64 machine with AVX and F16C, NaN payloads included.

- **Exact decompression.** Every block, intact or damaged, decompresses to what OpenEXRCore
  makes of it, or fails with the same error.

- **Modular codecs & predictor primitives.** The `dwa` Cargo feature is enabled by default;
  crates that only need `half`, `rle`, `zip` (including zero-allocation
  `zip::predict_and_interleave` / `zip::deinterleave_and_reconstruct` and `libdeflate_nrp`
  levels `0..=12`), and `huf` can disable default features (`default-features = false`).

- **Portable & `#![no_std]`.** Requires only `core` and `alloc` (verified on 32-bit bare-metal
  `thumbv7em-none-eabihf` and `wasm32-unknown-unknown`). The arithmetic OpenEXRCore does with
  SIMD instructions is reproduced in plain Rust, so the blocks are the same on every platform;
  OpenEXRCore's own differ on machines without AVX and F16C.

- **One dependency:** [libdeflate_nrp](https://github.com/stkeights/nrp-foundry/tree/main/crates/libdeflate_nrp), the
  `#![no_std]` port of the libdeflate OpenEXR bundles (supporting compression levels `0..=12`).
  No C compiler, no build script.

- **No `unsafe` code.** Enforced by `#![forbid(unsafe_code)]`.

## Installation

```toml
[dependencies]
openexr_nrp = "0.4"

# Or only `half`, `rle`, `zip`, and `huf` without `dwa` and its perceptual LUTs:
# openexr_nrp = { version = "0.4", default-features = false }
```

## Quick start

```rust
use openexr_nrp::PixelType;
use openexr_nrp::dwa::{AcCompression, Channel, DEFAULT_LEVEL, compress, decompress_chunk};

// Three half-float channels, in the order of their names, as a file stores them.
let channels: Vec<Channel> = ["B", "G", "R"]
    .iter()
    .map(|&name| Channel { name, pixel_type: PixelType::Half, linear: false })
    .collect();

// A block of 16 lines of 16 pixels: each line holds each channel's values in turn.
let (width, lines) = (16, 16);
let mut raw = Vec::new();
for y in 0..lines {
    for c in 0..3 {
        for x in 0..width {
            let half = 0x3400u16 + (x * 32 + y * 16 + c * 64) as u16; // 0.25 to about 0.75
            raw.extend_from_slice(&half.to_le_bytes());
        }
    }
}

// OpenEXR's default level, 45.0.
let block = compress(&raw, &channels, width, lines, DEFAULT_LEVEL, AcCompression::Huffman).unwrap();
assert!(block.len() < raw.len());

// Back again, close to the original: DWA is lossy.
let mut back = vec![0u8; raw.len()];
decompress_chunk(&block, &channels, width, lines, &mut back).unwrap();
```

Run the end-to-end codec tour (`half`, `rle`, `zip`, `huf`, and `dwa`) with:

```sh
cargo run --example codecs
```

## Scope

DWAA and DWAB blocks (including reusable `dwa::Context` state and per-channel subsampling)
plus OpenEXRCore's stateless `half`, `rle`, `zip` and `huf` codecs. Reading and writing `.exr`
container headers and chunk tables is outside this crate;
[tinyexr_nrp](https://github.com/stkeights/nrp-foundry/tree/main/crates/tinyexr_nrp) reads and writes `.exr` files
through this crate.

## Licence

BSD 3-Clause, as OpenEXR is; see [`LICENSE`](LICENSE), which keeps OpenEXR's copyright
notice.

Bug reports and contributions are welcome, above all any block that `openexr_nrp` compresses
or decompresses differently from OpenEXRCore.
