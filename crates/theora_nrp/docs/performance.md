# Performance

[Overview](../README.md) · [Guide](guide.md) · [Verification](verification.md) · **Performance**

---

`examples/dump.rs` decodes a video and hashes every picture; `compare/dump.c` does the same
with libtheora. Timed on one of the games' videos of [Verification](verification.md) (640 by
368, 235 frames), on one core:

| Decoder | Time, every picture hashed |
|---|---|
| libtheora, its plain C built with `-O2` | 0.52 s |
| theora_nrp | 0.37 s |

That is about 30% less time than libtheora's plain C, and some 635 frames a second at that
size.

## Design notes

- **Zero per-frame heap allocations.** The MCU decoding pipeline (`Pipeline`) and flattened
  Huffman trees live inline on `DecCtx`, and DC-only 8x8 blocks take a dedicated fast path
  instead of full 2D inverse DCT.
- **Table-driven BT.601 and BT.709 colour conversion.** All four `ColorMatrix` variants
  (`Bt601Studio`, `Bt601Full`, `Bt709Studio`, `Bt709Full`) use compile-time `static` 16.16
  fixed-point lookup tables, sharing chroma lookups across horizontal 4:2:0 and 4:2:2 pixel
  pairs with zero inner-loop multiplications.
- **Two-pass Ogg bisection seeking.** `OgvReader::seek_to_frame` and `seek_to_time` binary
  search container byte offsets via `ogg_nrp::seek::bisect_to_granule` and skip any non-target
  packets preceding the keyframe without running IDCT, decoding only from the required
  keyframe to the target frame.

libtheora's builds for x86 have assembly for the inner loops (the inverse DCT, the loop
filter, the copies of blocks), which this comparison leaves out, and which theora_nrp has no
counterpart of: against such a build it may be slower.
