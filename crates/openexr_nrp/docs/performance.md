# Performance

[Overview](../README.md) · [Guide](guide.md) · [Verification](verification.md) · **Performance**

---

`examples/bench.rs` compresses and decompresses a synthetic 1024 by 512 image of half-float
A, B, G and R channels (smooth, with a little noise) and a float Z channel, block by block,
and reports the best of five runs:

```sh
cargo run --release --example bench
```

`examples/codecs.rs` walks through `half`, `zip` (including raw predictor/interleave and level
12 compression), `rle`, `huf`, and `dwa`:

```sh
cargo run --release --example codecs
```

## Throughput

Measured on one core of an Intel Xeon at 2.1 GHz, built for generic x86-64, in megapixels
per second:

| Compression | Compress | Decompress | Size |
|---|---|---|---|
| DWAA | 11.8 | 26.4 | 2.1% of the raw image |
| DWAB | 14.2 | 26.6 | 1.5% of the raw image |

## Predictor, `libdeflate_nrp` levels, and binary footprint

- **Single-pass zero-allocation predictor/interleave.** `zip::predict_and_interleave` fuses the
  even/odd byte split and `+128` delta predictor into a single forward pass into a
  caller-supplied slice, and `zip::deinterleave_and_reconstruct` reconstructs and interleaves
  directly from an immutable `&[u8]` slice into `out` without mutating the input or allocating
  scratch memory.
- **Selectable `libdeflate_nrp` levels (`0..=12`).** `zip::compress` uses OpenEXRCore's default
  `zip::Level::L4` for fast encoding, while `zip::compress_at_level` accepts any level from
  `Level::L0` (uncompressed zlib store) up to `Level::L12` (near-optimal `libdeflate`
  matchfinding for archival `.exr` output).
- **Modular `dwa` feature.** Disabling default features (`default-features = false`) omits
  `dwa` and its 256 KiB embedded perceptual scale tables (`to_linear.bin` / `to_nonlinear.bin`)
  when only `half`, `rle`, `zip`, and `huf` are needed.

## Compared with 0.1

Version 0.2 rewrote the crate as idiomatic Rust. Measured alternately with 0.1 on the same
machine:

| Compression | Compress | Decompress |
|---|---|---|
| DWAA | 17% faster | 39% faster |
| DWAB | 15% faster | 34% faster |

Decompression gains most from converting halves to floats with a table built at compile
time, and from testing for NaN only where a result is one; compression from the
perceptual lookup tables becoming constant arrays.
