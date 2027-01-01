# Verification

[Overview](../README.md) · [Guide](guide.md) · **Verification** · [Performance](performance.md)

---

theora_nrp is checked against libtheora itself: both decode the same videos, whole and
damaged, and what they make of every frame is compared.

## The comparison

`compare/compare.sh` builds `compare/dump.c` against libtheora's decoder (its plain C,
without its assembly) and libogg, and `examples/dump.rs` against theora_nrp, and runs both
on each video:

```sh
compare/compare.sh <libtheora's sources> <libogg's sources> [seeds] <video>...
```

Each video is decoded at each of the eight post-processing levels, with the level changed
and the position set on the way, and then with its packets damaged in as many ways as there
are seeds: bits flipped in frames and, for every fourth seed, in the headers; packets cut
short or emptied. Both programs print what they make of the headers and, for every frame,
the return value, the position and a hash of each plane of the picture and of the stripes
the callback was given. The two printouts have to be the same byte for byte.

## The videos

- **The twelve in `tests/data`** (`tests/data/make.sh` makes them): seven test patterns
  encoded with ffmpeg's libtheora in 4:2:0, 4:2:2 and 4:4:4, in sizes from 20 by 18 to 2560
  by 1600, at the lowest and the highest quality and at a fixed bit rate; and five made up
  by `examples/craft.rs` for what no encoder at hand writes: a setup header whose inter
  matrices are said to be the intra ones, frames with two and three quality indices and runs
  of the greatest length, a stream that begins with a dropped frame, one that begins without
  a key frame, and two whose setup headers have to be refused.
- **Eight longer ones** of the same kinds as the seven.
- **Six videos of two games**, from 32 by 32 to 1920 by 1080, 1,265 frames, from libtheora's
  encoders of 2004, 2007 and 2008, the first a stream of version 3.2.0, whose positions count
  differently. They are not in the repository.

## Results

All twenty-six give the same from both sides at every level and with their packets damaged:
100 seeds each, 30 for five of the games' videos (4,708 runs). A damaged header that
describes a frame of more than 16 megapixels is refused by both dump programs, as a careful
caller would; one such, a frame of 2560 by 263,744, was decoded once by both to the same
pictures.

Measured with gcov, the runs on the first twenty-one reach every line of libtheora's decoder
but these: the lines that handle a failed allocation; a decoder refused, or set right, for a
description no stream's header can give (a colour space the format does not have, a granule
shift over 31), which `cargo test` covers; the functions of the reserved pixel format, which
no stream can ask for; a branch for machines whose `long` has 32 bits; and the functions that
only the encoder calls.

## Without libtheora

`cargo test` runs 96 of those runs (1,192 frames) against hashes of what libtheora printed
for them (`tests/golden.rs`), so any change in output shows without a C compiler.
