# theora_nrp

**A Theora video decoder in pure, safe Rust, picture for picture as libtheora.**

**Overview** · [Guide](docs/guide.md) · [Verification](docs/verification.md) · [Performance](docs/performance.md)

---

theora_nrp is a native Rust port of the decoder of [libtheora](https://github.com/xiph/theora)
1.1.1 by the Xiph.Org Foundation, `libtheoradec`: the video codec of Ogg files (`.ogv`),
which many games of the 2000s played their films in. It reads a stream's headers, decodes
its frames into Y'CbCr or RGB/RGBA/BGRA pictures, seeks to any frame or timestamp, and filters
frames as libtheora's post-processing does.

## Highlights

- **Byte-for-byte pictures.** Every plane of every frame matches libtheora's, at all eight
  post-processing levels, damaged streams included.

- **Turnkey `.ogv` playback & keyframe seeking.** `OgvReader` opens any `Read` stream, preserves
  interleaved Vorbis/Opus packets, queries total duration and frame count, and seeks to any
  frame or timestamp via two-pass Ogg bisection; `OgvDecoder` provides push-based `#![no_std]`
  container demuxing.

- **Selectable BT.601 & BT.709 colour conversion.** Studio- and full-swing ITU-R BT.601 and
  BT.709 lookup tables (`ColorMatrix`, `ColorMatrix::for_info`) convert 4:2:0, 4:2:2, and
  4:4:4 pictures directly to RGB, RGBA, or BGRA.

- **Every pixel format.** 4:2:0, 4:2:2 and 4:4:4, frames of any size the format allows, and
  streams of the format's first version, including `#![no_std]` (`alloc`) targets.

- **Faster than libtheora's plain C.** About 30% less time on a game's video (see
  [Performance](docs/performance.md)).

- **Only Ogg under it, zero `unsafe`.** Its packets come from
  [ogg_nrp](https://github.com/stkeights/nrp-foundry/tree/main/crates/ogg_nrp), enforced by `#![forbid(unsafe_code)]`.

## Installation

```toml
[dependencies]
theora_nrp = "0.3"
```

Disable default features for `#![no_std]` + `alloc` environments:

```toml
[dependencies]
theora_nrp = { version = "0.3", default-features = false }
```

## Quick start

### Playing and seeking an `.ogv` file (`OgvReader`)

```rust,no_run
use theora_nrp::{ColorMatrix, OgvReadError, OgvReader};

fn play_and_seek(path: &str) -> Result<(), OgvReadError> {
    let mut reader = OgvReader::open_filename(path)?;
    let (width, height) = reader.picture_dimensions();
    let matrix = ColorMatrix::for_info(reader.info());
    let stride = width as usize * 4;
    let mut rgba = vec![0u8; stride * height as usize];

    if let Some(duration) = reader.duration_seconds()? {
        // Jump halfway through the video via two-pass Ogg keyframe bisection:
        reader.seek_to_time(duration * 0.5)?;
    }

    while let Some(frame) = reader.next_video_frame()? {
        frame.picture_rgba_with_matrix(&mut rgba, stride, matrix)?;
        // `rgba` now holds `width x height` packed RGBA pixels for `frame.frame`.
    }
    Ok(())
}
```

### Low-level packet API (`libtheoradec`)

```rust,no_run
use theora_nrp::{Comment, DecCtx, Info, Packet, decode_headerin};

fn frames(packets: &[Vec<u8>]) -> Option<usize> {
    let mut info = Info::new();
    let mut comment = Comment::new();
    let mut setup = None;
    let mut decoder: Option<DecCtx> = None;
    let mut frames = 0;
    for (number, bytes) in packets.iter().enumerate() {
        let packet = Packet {
            packet: bytes,
            b_o_s: i64::from(number == 0),
            packetno: number as i64,
            ..Packet::default()
        };
        if decoder.is_none() {
            let read = decode_headerin(&mut info, &mut comment, &mut setup, &packet);
            if read < 0 {
                return None; // not a Theora stream
            }
            if read > 0 {
                continue; // a header
            }
            // The first video packet: the headers are complete.
            decoder = Some(DecCtx::alloc(&info, setup.as_ref()?)?);
        }
        let decoder = decoder.as_mut()?;
        if decoder.packetin(&packet, None) >= 0 {
            let [y, cb, cr] = decoder.ycbcr_out();
            // y.data[row * y.stride + column], and so on.
            let _ = (y, cb, cr);
            frames += 1;
        }
    }
    Some(frames)
}
```

See `examples/ogv_seek.rs` for turnkey `.ogv` inspection and seeking, `examples/dump.rs` for
low-level Ogg demuxing and post-processing comparison, and the [Guide](docs/guide.md) for
headers, colour matrices, post-processing, seeking, and where the crate differs from libtheora.

## Licence

BSD 3-clause, as libtheora is; see [`LICENSE`](LICENSE), which keeps libtheora's copyright
notice.

Bug reports and contributions are welcome, above all any stream that theora_nrp decodes
differently from libtheora.
