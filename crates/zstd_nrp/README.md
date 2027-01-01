# zstd_nrp

**Zstandard compression in pure, safe Rust, bit-identical to zstd.**

**Overview** · [Guide](docs/guide.md) · [Verification](docs/verification.md) · [Performance](docs/performance.md)

---

`zstd_nrp` is a native Rust port of [zstd](https://github.com/facebook/zstd) v1.5.7: its
compressor, which produces the frames `ZSTD_compress` produces, byte for byte, at every
level from the negative ones to 22; and its reference decoder, which reads any frame and
refuses a damaged one with the original's message — extended with true bounded-window
streaming (`StreamCompressor` & `StreamDecompressor` in `no_std` + `alloc`, `io::Encoder` &
`io::Decoder` in `std`) and pure-Rust RFC 8878 dictionary training (`Dictionary::train`).

## Highlights

- **Bit-identical frames.** Every level, all nine strategies, block splitting,
  long-distance matching and the entropy coders, as zstd has them.

- **Bounded-window streaming in `no_std` + `std`.** `StreamCompressor` and
  `StreamDecompressor` stream arbitrarily large multi-block and multi-frame inputs in
  `O(window_size)` RAM (`<= 128 KiB` blocks, incremental `XXH64` checksums, skippable frames,
  and circular window history). With the default `std` feature, `io::Encoder` and
  `io::Decoder` wrap any `Write` / `Read` directly on top of them.

- **Pure-Rust dictionary training & compression.** `Dictionary::train` and
  `Dictionary::from_samples` build RFC 8878 formatted dictionaries (`0xEC30A437` magic,
  trained Huffman and FSE tables, and `FASTCOVER`-selected segments) that dramatically shrink
  small structured records with `compress_with_dict` and `decompress_with_dict`.

- **Zero dependencies & no `unsafe` code.** Core + `alloc` with `default-features = false`,
  no C compiler, no build script, and `#![forbid(unsafe_code)]` across the entire crate.

## Installation

```toml
[dependencies]
zstd_nrp = "0.4"
```

## Quick start

```rust
use zstd_nrp::{Level, compress, decompress, decompressed_size};

let data = b"to be or not to be, that is the question; ".repeat(100);

let frame = compress(&data, Level::DEFAULT).unwrap();
assert!(frame.len() < data.len() / 10);

// The frame records its size; decompress takes the most it may produce.
assert_eq!(decompressed_size(&frame).unwrap(), Some(data.len() as u64));
assert_eq!(decompress(&frame, data.len()).unwrap(), data);
```

### Bounded-window streaming (`no_std` + `alloc`)

```rust
use zstd_nrp::{CompressOptions, Level, StreamCompressor, StreamDecompressor};

let mut enc = StreamCompressor::with_options(
    CompressOptions::new(Level::DEFAULT).with_checksum(true),
);
let mut compressed = Vec::new();
for chunk in b"incremental bounded-window zstd streaming! ".repeat(500).chunks(1024) {
    enc.update(chunk, &mut compressed).unwrap();
}
enc.finish(&mut compressed).unwrap();

let mut dec = StreamDecompressor::new();
let mut output = Vec::new();
for packet in compressed.chunks(64) {
    dec.decompress_chunk(packet, &mut output).unwrap();
}
dec.finish().unwrap();
assert_eq!(output.len(), 43 * 500);
```

### Dictionary training & small-record compression

```rust
use zstd_nrp::{Dictionary, Level, compress, compress_with_dict, decompress_with_dict};

let samples: Vec<Vec<u8>> = (0..64u32)
    .map(|i| format!(r#"{{"service":"auth","status":200,"req_id":{i},"ok":true}}"#).into_bytes())
    .collect();
let sample_slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();

let dict = Dictionary::from_samples(&sample_slices, 4096).unwrap();
let record = br#"{"service":"auth","status":200,"req_id":999,"ok":true}"#;

let plain = compress(record, Level::DEFAULT).unwrap();
let with_dict = compress_with_dict(record, Level::DEFAULT, &dict).unwrap();
assert!(with_dict.len() < plain.len());
assert_eq!(decompress_with_dict(&with_dict, record.len(), &dict).unwrap(), record);
```

## Scope

One-shot and reusable-context compression (`compress`, `compress_into`, `compress_with_options`,
`compress_with_dict`, `Compressor`), RFC 8878 dictionary training (`Dictionary::train`,
`Dictionary::from_samples`), frame and multi-frame decompression (`decompress`,
`decompress_into`, `decompress_with_options`, `decompress_frame`, `decompress_stream`,
`decompress_with_dict`, `Decompressor`), bounded-window `no_std` streaming
(`StreamCompressor`, `StreamDecompressor`), and `std::io::{Read, Write}` streaming
(`io::Encoder`, `io::Decoder`). Multithreaded frame compression is not ported.

## Licence

As zstd is: BSD (see [`LICENSE`](LICENSE), which keeps zstd's copyright notice) or the GNU
General Public License, version 2 ([`COPYING`](COPYING)), whichever you prefer.

Bug reports and contributions are welcome, above all any data that `zstd_nrp` compresses
differently from zstd, or any frame it decodes differently from the reference decoder.
