# Guide

[Overview](../README.md) · **Guide** · [Verification](verification.md) · [Performance](performance.md)

---

- [Compression levels](#compression-levels)
- [Compressing](#compressing)
- [Decompressing](#decompressing)
- [Bounded-window streaming](#bounded-window-streaming)
- [Dictionaries and training](#dictionaries-and-training)
- [Correspondence with zstd](#correspondence-with-zstd)
- [Differences from zstd](#differences-from-zstd)

## Compression levels

| Levels | Strategy |
|---|---|
| -131,072 to -1 | `fast`, accelerated: each lower level skips more |
| 1, 2 | `fast` |
| 3 (`Level::DEFAULT`), 4 | `dfast` |
| 5 | `greedy` |
| 6, 7 | `lazy` |
| 8 to 12 | `lazy2` |
| 13 to 15 | `btlazy2` |
| 16, 17 | `btopt` |
| 18 | `btultra` |
| 19 to 22 (`Level::MAX`) | `btultra2`; from 20, with larger windows |

These are the strategies for data larger than 256 KiB; for smaller data, zstd's tables choose
by size as well as level, and the port follows them. The highest levels use long-distance
matching for very large data. `Level::new` accepts `Level::MIN` to
`Level::MAX` and returns `None` otherwise; level 0 is the default level, as zstd takes it.

## Compressing

`compress` produces one frame holding the whole of the data, with its size in the header and
no checksum, as `ZSTD_compress` does. It fails only for data of 2 GiB or more:

```rust
use zstd_nrp::{Level, compress, compress_bound};

let data = vec![7u8; 100_000];
let frame = compress(&data, Level::new(19).unwrap()).unwrap();
assert!(frame.len() <= compress_bound(data.len()));
```

Use `compress_with_options` (or `Compressor` to reuse working tables across frames) to append
the 32-bit `XXH64` content checksum or omit `Frame_Content_Size`.

## Decompressing

`decompress` reads one frame into no more than a given number of bytes. Anything after the
frame is ignored, and, like the reference decoder, it verifies no checksum. A frame that
cannot be read gives a `DecompressError` whose `message` is the reference decoder's.

`decompress_with_options`, `decompress_frame`, and `decompress_stream` add `XXH64` checksum
verification, strict RFC 8878 validation, skippable frames (`0x184D2A50..=0x184D2A5F`),
concatenated multi-frame streams, and configurable window-log caps
(`DecompressOptions::with_max_window_log`). `decompressed_size` reads the size a frame's
header records, or `None` when the header records none.

## Bounded-window streaming

`StreamCompressor` and `StreamDecompressor` (in `zstd_nrp::stream` and re-exported at the
crate root) operate in `#![no_std]` + `alloc` with strictly bounded `O(window_size)` memory:

- `StreamCompressor` emits the Zstandard frame header on the first write, flushes compressed
  blocks (`<= 128 KiB` raw size) incrementally during `update`, supports mid-stream
  `flush_block`, and writes `Last_Block = 1` plus any configured `XXH64` checksum on `finish`.
- `StreamDecompressor` parses frame headers, 3-byte block headers, `<= 128 KiB` blocks,
  skippable frames, and concatenated frames via a pull-push state machine backed by a circular
  history ring buffer capped by `DecompressOptions::max_window_log` (default `1 << 27` =
  128 MiB).

With the default `std` feature, `zstd_nrp::io::Encoder<W>` and `zstd_nrp::io::Decoder<R>`
wrap any `std::io::Write` / `std::io::Read` directly onto `StreamCompressor` and
`StreamDecompressor`:

```rust
# #[cfg(feature = "std")]
# {
use std::io::{Read, Write};
use zstd_nrp::{CompressOptions, Level};
use zstd_nrp::io::{Decoder, Encoder};

let payload = b"bounded-window streaming via std::io adapters\n".repeat(400);
let mut enc = Encoder::with_options(
    Vec::new(),
    CompressOptions::new(Level::DEFAULT).with_checksum(true),
);
enc.write_all(&payload).unwrap();
let frame = enc.finish().unwrap();

let mut restored = Vec::new();
Decoder::new(&frame[..]).read_to_end(&mut restored).unwrap();
assert_eq!(restored, payload);
# }
```

## Dictionaries and training

A frame compressed with a dictionary needs the matching dictionary to decompress.
`Dictionary::train` (and `Dictionary::from_samples`) trains a formatted RFC 8878 dictionary
(`0xEC30A437` magic, deterministic `XXH64` `Dictionary_ID`, trained Huffman literal weights,
`OF` / `ML` / `LL` normalized FSE count tables, `[1, 4, 8]` repeat offsets, and
`FASTCOVER`-selected recurring segments) from sample slices. `Dictionary::new` (or
`Dictionary::parse`) loads either a formatted dictionary or a raw-content prefix:

```rust
use zstd_nrp::{Dictionary, Level, compress_with_dict, decompress_with_dict};

let corpus: Vec<Vec<u8>> = (0..40u32)
    .map(|n| format!("event=login;env=prod;region=us-east;user_id={n}").into_bytes())
    .collect();
let refs: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();

let dict_bytes = Dictionary::train(&refs, 2048).unwrap();
let dictionary = Dictionary::new(&dict_bytes).unwrap();

let msg = b"event=login;env=prod;region=us-east;user_id=4242";
let frame = compress_with_dict(msg, Level::DEFAULT, &dictionary).unwrap();
assert_eq!(decompress_with_dict(&frame, msg.len(), &dictionary).unwrap(), msg);
```

## Correspondence with zstd

| zstd | `zstd_nrp` |
|---|---|
| `ZSTD_compress(dst, ZSTD_compressBound(n), src, n, level)` | `compress(src, level)` |
| `ZSTD_compress_usingCDict` | `compress_with_dict(src, level, &dict)` |
| `ZSTD_compressStream2` | `StreamCompressor` / `io::Encoder` |
| `ZSTD_decompressStream` | `StreamDecompressor` / `io::Decoder` |
| `ZDICT_optimizeTrainFromBuffer_fastCover` | `Dictionary::train` / `Dictionary::from_samples` |
| `ZSTD_compressBound` | `compress_bound` |
| `ZSTD_minCLevel()`, `ZSTD_CLEVEL_DEFAULT`, `ZSTD_maxCLevel()` | `Level::MIN`, `Level::DEFAULT`, `Level::MAX` |
| `ZSTD_decompress` (of `doc/educational_decoder`) | `decompress` |
| `ZSTD_decompress_with_dict`, `parse_dictionary` | `decompress_with_dict`, `Dictionary::new` / `Dictionary::parse` |
| `ZSTD_get_decompressed_size` | `decompressed_size` |

## Differences from zstd

- **The reference decoder.** zstd's library has a fast assembly-tuned decoder; this crate
  ports the simpler reference decoder, extended with word-at-a-time backward bit reading,
  doubling periodic match copies, and circular ring-window streaming.

- **Output grows as it is written.** Both the one-shot decoder and the streaming ring window
  allocate lazily as bytes are decoded, so a large window or output limit costs nothing for a
  small frame.

- **No raw pointers.** In the compressor, positions in the data stand for pointers, and the
  work areas zstd carves out of one block of memory are fields and local arrays.
