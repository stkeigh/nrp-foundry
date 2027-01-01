# Guide

[Overview](../README.md) · **Guide** · [Verification](verification.md) · [Performance](performance.md)

---

- [Turnkey `.ogv` playback (`OgvReader` and `OgvDecoder`)](#turnkey-ogv-playback-ogvreader-and-ogvdecoder)
- [Colour matrices and RGB/RGBA/BGRA conversion](#colour-matrices-and-rgbrgbabgra-conversion)
- [A Theora stream](#a-theora-stream)
- [The headers](#the-headers)
- [Decoding frames](#decoding-frames)
- [Post-processing](#post-processing)
- [Seeking and positions](#seeking-and-positions)
- [Correspondence with libtheora](#correspondence-with-libtheora)
- [What is not in it](#what-is-not-in-it)
- [Differences from libtheora](#differences-from-libtheora)

## Turnkey `.ogv` playback (`OgvReader` and `OgvDecoder`)

For reading `.ogv` files or streams directly without managing `ogg_nrp` pages by hand:

- **`OgvReader<R>`** (requires the default `std` feature) wraps any `R: std::io::Read` (and
  enables duration queries plus keyframe seeking when `R: std::io::Read + std::io::Seek`).
  `OgvReader::open`, `OgvReader::open_with_max_pixels`, and `OgvReader::open_filename` read
  8 KiB chunks until all three Theora headers (`0x80`, `0x81`, `0x82`) are parsed and `DecCtx`
  is allocated. Any sibling packets (such as Vorbis or Opus audio headers) interleaved among
  the Theora headers are queued so `next_event()` yields every audio header and data packet
  without loss; callers who only need video can pull `DecodedFrame`s directly via
  `next_video_frame()`.
- **`OgvDecoder`** works in `#![no_std]` + `alloc` environments: push byte slices with `write`
  (or `buffer` / `wrote`) and drain `OgvEvent`s via `next_event()`. Ogg Skeleton metadata
  tracks (`fishead\0` / `fisbone\0`) are skipped automatically.

```rust,no_run
use theora_nrp::{OgvEvent, OgvReadError, OgvReader};

fn demux_video_and_audio(path: &str) -> Result<(usize, usize), OgvReadError> {
    let mut reader = OgvReader::open_filename(path)?;
    let mut video_frames = 0;
    let mut audio_packets = 0;

    while let Some(event) = reader.next_event()? {
        match event {
            OgvEvent::VideoFrame { frame, time, .. } => {
                let _ = (frame, time);
                video_frames += 1;
            }
            OgvEvent::Packet { serialno, packet } => {
                // Pass `packet` (starting with BOS headers!) to your Vorbis/Opus decoder.
                let _ = (serialno, packet);
                audio_packets += 1;
            }
            OgvEvent::Headers { .. } => {}
        }
    }
    Ok((video_frames, audio_packets))
}
```

## Colour matrices and RGB/RGBA/BGRA conversion

Theora decodes planar 8-bit Y'CbCr in 4:2:0 (`Pf420`), 4:2:2 (`Pf422`), or 4:4:4 (`Pf444`).
To convert to packed 24-bit RGB, 32-bit RGBA, or 32-bit BGRA:

- `DecCtx::picture_rgb` / `picture_rgba` / `picture_bgra` (and matching methods on
  `OgvDecoder`, `OgvReader`, and `DecodedFrame`) crop to the visible display region
  (`pic_x`, `pic_y`, `pic_width`, `pic_height`, handling odd sub-sample offsets) using ITU-R
  BT.601 studio-swing tables.
- `ColorMatrix` selects among `Bt601Studio`, `Bt601Full`, `Bt709Studio`, and `Bt709Full`.
  `ColorMatrix::for_info(&info)` chooses `Bt601Studio` for `TH_CS_ITU_REC_470M`,
  `TH_CS_ITU_REC_470BG`, and SD (`< 1280` and `< 720`) streams, and `Bt709Studio` for HD
  (`>= 1280` or `>= 720`) streams whose colour space is `TH_CS_UNSPECIFIED`.
- Pass a matrix to `picture_rgb_with_matrix` / `picture_rgba_with_matrix` /
  `picture_bgra_with_matrix`, or convert standalone `YCbCrBuffer` planes with `ycbcr_to_rgb`,
  `ycbcr_to_rgba`, `ycbcr_to_bgra`, and `ycbcr_to_rgb_matrix` / `ycbcr_to_rgba_matrix` /
  `ycbcr_to_bgra_matrix`.

## A Theora stream

A low-level Theora stream is a run of packets in an Ogg file, read with
[ogg_nrp](https://github.com/stkeights/nrp-foundry/tree/main/crates/ogg_nrp) (`examples/dump.rs` finds the first Theora
stream of a file and gives its packets). The first three packets are headers; each one after
them is a frame, a key frame or one coded from the frames before it. An empty packet is a
dropped frame: the picture stays as it was.

## The headers

`decode_headerin` reads the three header packets in turn into an `Info` (the frame's size,
the picture's place in it, the frame rate, the pixel aspect, the colour space, the pixel
format), a `Comment` (the vendor and the `TAG=value` comments, with `query`, `query_count`,
`add` and `add_tag`) and a `SetupInfo` (the Huffman trees and the quantisation parameters).
It returns a positive number for a header read, 0 at the first video packet (the headers are
complete), and a negative `TH_E` value for a packet that isn't Theora or is damaged.

A header may describe a frame of up to 1,048,560 by 1,048,560 pixels. Use
`DecCtx::alloc_with_max_pixels`, `OgvDecoder::with_max_pixels`, or
`OgvReader::open_with_max_pixels` to enforce an upper bound on untrusted inputs.

## Decoding frames

`DecCtx::alloc(&info, &setup)` makes a decoder (`None` where its memory can't be had);
`packetin` takes the video packets one by one, and `ycbcr_out` has the picture after each:
three planes, Y', Cb and Cr, each with its width, height, stride and data, in 4:2:0, 4:2:2 or
4:4:4 (`ImgPlane::rows` yields each row without inter-row stride padding). `packetin` returns
0, `TH_DUPFRAME` for a dropped frame, or a negative `TH_E` value (convertible via
`TheoraError::from_code`). The planes of `ycbcr_out` are the whole encoded frame;
`picture_ycbcr` restricts the view to `Info`'s `pic_x`, `pic_y`, `pic_width` and `pic_height`.

`set_stripe_cb` has a function called with each part of a frame as soon as it is decoded,
for a player that converts the picture as it comes.

## Post-processing

`set_pplevel`, from 0 (none, the default) to `pplevel_max` (7), turns on libtheora's
deblocking and deringing filters: level 1 tracks per-block DC quantisers without filtering,
levels 2 to 4 deblock and dering the luma plane, and levels 5 to 7 filter the chroma planes
too. Enabling post-processing from 0 waits for a key frame to begin tracking DC quantisers;
once tracking is active, changing between levels 1 to 7 (or disabling with 0) takes effect on
the next frame. Post-processing changes what `ycbcr_out` gives, not the reference frames later
frames are coded from.

## Seeking and positions

With `OgvReader<R>` where `R: Read + Seek`:

- `total_frames()` and `duration_seconds()` scan the tail of the stream via
  `ogg_nrp::seek::find_end_granule` and restore the reader's stream position so ongoing
  playback is undisturbed.
- `seek_to_frame(target_frame)` and `seek_to_time(seconds)` perform two-pass Ogg bisection
  (`ogg_nrp::seek::bisect_to_granule`), locate the page preceding the keyframe `target_frame`
  depends on, reset demuxer and decoder state, and decode forward from that keyframe until
  landing on `target_frame` (or stream end), returning the reached 0-based frame index.

At the packet level, a packet's granule position names its frame: `granule_frame` gives the
frame's number, `granule_keyframe` the number of the key frame it depends on, and
`granule_time` its end time in seconds. After seeking in a raw stream, `set_granpos` tells
`DecCtx` the granule position of the next packet's frame to be decoded; decode from a key
frame, as inter frames depend on the ones before them. `packet_isheader` and
`packet_iskeyframe` inspect a packet without decoding it.

## Correspondence with libtheora

| libtheora | theora_nrp |
|---|---|
| `th_info`, `th_comment`, `th_setup_info` | `Info`, `Comment`, `SetupInfo` |
| `th_decode_headerin` | `decode_headerin` |
| `th_decode_alloc`, `th_dec_ctx` | `DecCtx::alloc`, `DecCtx` |
| `th_decode_packetin`, `th_decode_ycbcr_out` | `packetin`, `ycbcr_out` |
| `th_decode_ctl` | `set_pplevel`, `pplevel_max`, `set_granpos`, `set_stripe_cb` |
| `th_granule_frame`, `th_granule_time` | `granule_frame`, `granule_time` |
| `th_packet_isheader`, `th_packet_iskeyframe` | `packet_isheader`, `packet_iskeyframe` |
| `th_version_string`, `th_version_number` | `version_string`, `version_number` |

The return values are libtheora's (0, `TH_DUPFRAME`, or one of the negative `TH_E` values),
so its documentation reads for these too.

## What is not in it

- **The encoder** (`libtheoraenc`, about 10,000 lines of the C library). This crate decodes
  only.
- **The old API** of libtheora 1.0 (`theora_decode_init` and the other `theora_` functions),
  which the C library keeps as a wrapper around the `th_` functions for programs written
  before them.
- **Telemetry**, which draws the decoder's decisions onto the picture with the Cairo library.
  A build of the C library does not have it either unless it is asked for.

## Differences from libtheora

- The planes of a picture are slices borrowed from the decoder, good until the next packet is
  given, where the C library hands out pointers into its buffers.
- There is nothing to free (`th_decode_free`, `th_setup_free`), and nothing can be passed that
  is not there.
- `th_decode_ctl`'s requests are methods of their own.
- Before the first packet, `ycbcr_out` gives a picture of zeros, where the C library gives
  whatever is in its memory.
- Where the memory for a decoder cannot be had, `DecCtx::alloc` gives `None`; the buffers are
  not written to until they are used.
- The C library adds up the wrong quantisation tables when it works out how much its
  deringing filter may sharpen (it indexes them the wrong way round). So does this crate: the
  pictures at post-processing levels 3 and up would differ otherwise.
