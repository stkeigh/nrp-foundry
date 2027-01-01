//! Deterministic in-tree fuzz-smoke tests exercising untrusted decoding and round-trip
//! invariants across 600+ adversarial, truncated, bit-flipped, and pseudo-random inputs.

#[cfg(feature = "dwa")]
use openexr_nrp::PixelType;
#[cfg(feature = "dwa")]
use openexr_nrp::dwa::{
    AcCompression, Channel, Context, DEFAULT_LEVEL, decompress_subsampled_chunk,
};
use openexr_nrp::{f16c_to_float, f16c_to_half, float_to_half, half_to_float, huf, rle, zip};

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn fill(&mut self, buf: &mut [u8]) {
        for b in buf {
            *b = self.next_u8();
        }
    }
}

fn mutate_adversarial(rng: &mut Rng, src: &[u8], iter: usize) -> Vec<u8> {
    if src.is_empty() {
        return vec![rng.next_u8(); iter % 32];
    }
    let mut buf = src.to_vec();
    match iter % 7 {
        // Truncate stream at an arbitrary point.
        0 => {
            let cut = (rng.next_u32() as usize) % buf.len();
            buf.truncate(cut);
        }
        // Single bit-flip.
        1 => {
            let idx = (rng.next_u32() as usize) % buf.len();
            buf[idx] ^= 1u8 << (rng.next_u8() & 7);
        }
        // Corrupt 4-byte / 8-byte header field with extreme values.
        2 => {
            let extremes: [u8; 8] = [0xff, 0xff, 0xff, 0x7f, 0x00, 0x00, 0x80, 0xff];
            for (dst, &ext) in buf.iter_mut().zip(&extremes) {
                *dst ^= ext;
            }
        }
        // Append trailing garbage bytes.
        3 => {
            let extra = 1 + (rng.next_u8() as usize % 24);
            for _ in 0..extra {
                buf.push(rng.next_u8());
            }
        }
        // Zero out a slice in the middle of the payload.
        4 => {
            let start = (rng.next_u32() as usize) % buf.len();
            let end = (start + 1 + (rng.next_u8() as usize % 16)).min(buf.len());
            buf[start..end].fill(0);
        }
        // Replace with purely random bytes.
        5 => {
            let len = (rng.next_u32() as usize) % 192;
            buf.resize(len, 0);
            rng.fill(&mut buf);
        }
        // Byte-swap / duplicate slice segment.
        _ => {
            let a = (rng.next_u32() as usize) % buf.len();
            let b = (rng.next_u32() as usize) % buf.len();
            buf.swap(a, b);
        }
    }
    buf
}

#[test]
fn fuzz_smoke_core_codecs_adversarial_and_roundtrip() {
    let mut rng = Rng::new(0x9e37_79b9_7f4a_7c15);

    // Hand-crafted adversarial seeds for RLE, ZIP, and HUF headers.
    let adversarial_seeds: &[&[u8]] = &[
        &[],
        &[0x80],
        &[0x7f],
        &[0xff, 0x00],
        &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
        // 20-byte HUF headers with extreme im / i_max / table_length / n_bits.
        &[
            0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81, 0x00,
            0x00, 0x00, 0, 0, 0, 0,
        ],
        &[
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x10, 0x00, 0x00, 0x00, 0xff, 0x00,
            0x00, 0x00, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff,
        ],
        &[0u8; 20],
        &[0xffu8; 64],
    ];

    for &seed in adversarial_seeds {
        for out_len in [0usize, 1, 2, 7, 64, 257] {
            let mut byte_out = vec![0u8; out_len];
            let _ = rle::decompress(seed, &mut byte_out);
            let _ = zip::decompress(seed, &mut byte_out);

            let mut sym_out = vec![0u16; out_len];
            let _ = huf::decompress(seed, &mut sym_out);
        }
    }

    // 600 deterministic iterations of round-trips + mutated-stream decoding.
    for iter in 0..600usize {
        let len = match iter % 6 {
            0 => iter % 17,
            1 => (rng.next_u32() as usize) % 64,
            2 => (rng.next_u32() as usize) % 300,
            _ => 1 + (rng.next_u32() as usize) % 768,
        };
        let mut raw = vec![0u8; len];
        if iter % 3 == 0 {
            // Structured runs + smooth deltas.
            let mut val = rng.next_u8();
            for (i, b) in raw.iter_mut().enumerate() {
                if i % 9 == 0 {
                    val = rng.next_u8();
                }
                *b = val.wrapping_add((i & 3) as u8);
            }
        } else {
            rng.fill(&mut raw);
        }

        // Half conversion invariants on sampled pairs.
        for pair in raw.as_chunks::<2>().0.iter().take(16) {
            let h = u16::from_le_bytes(*pair);
            let fi = half_to_float(h);
            let ff = f16c_to_float(h);
            if (h & 0x7c00) != 0x7c00 {
                assert_eq!(float_to_half(fi), h);
                assert_eq!(f16c_to_half(ff), h);
            }
        }

        // Predictor + interleave invariants.
        let mut pred = vec![0u8; len];
        zip::predict_and_interleave(&raw, &mut pred);
        assert_eq!(pred, zip::encode_predictor_interleave(&raw));
        let mut rebuilt = vec![0u8; len];
        zip::deinterleave_and_reconstruct(&pred, &mut rebuilt);
        assert_eq!(rebuilt, raw);

        // RLE round-trip + adversarial mutation decode.
        let rle_enc = rle::compress(&raw);
        let mut rle_dec = vec![0u8; len];
        rle::decompress(&rle_enc, &mut rle_dec).unwrap();
        assert_eq!(rle_dec, raw);

        let bad_rle = mutate_adversarial(&mut rng, &rle_enc, iter);
        let probe_len = len.saturating_sub(2) + (iter % 5);
        let mut probe_out = vec![0u8; probe_len];
        let _ = rle::decompress(&bad_rle, &mut probe_out);

        // ZIP round-trip across levels 0..=12 + adversarial mutation decode.
        let level = zip::Level::new((iter % 13) as u8).unwrap();
        let zip_enc = zip::compress_at_level(&raw, level);
        let mut zip_dec = vec![0u8; len];
        zip::decompress(&zip_enc, &mut zip_dec).unwrap();
        assert_eq!(zip_dec, raw);

        let bad_zip = mutate_adversarial(&mut rng, &zip_enc, iter + 1);
        let _ = zip::decompress(&bad_zip, &mut probe_out);

        // HUF round-trip (exercising both <= 128-bit table and > 128-bit FastHufDecoder) + mutation.
        let symbols: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        let huf_enc = huf::compress(&symbols).unwrap();
        let mut huf_dec = vec![0u16; symbols.len()];
        huf::decompress(&huf_enc, &mut huf_dec).unwrap();
        assert_eq!(huf_dec, symbols);

        let bad_huf = mutate_adversarial(&mut rng, &huf_enc, iter + 2);
        let mut sym_probe = vec![0u16; symbols.len().saturating_add(iter % 3)];
        let _ = huf::decompress(&bad_huf, &mut sym_probe);
    }
}

#[cfg(feature = "dwa")]
#[test]
fn fuzz_smoke_dwa_adversarial_and_roundtrip() {
    const NAMES: [&str; 8] = ["A", "B", "BY", "G", "R", "RY", "Y", "Z"];
    let mut rng = Rng::new(0xd1b5_4a32_d192_ed03);
    let mut ctx = Context::new();

    // 520 deterministic DWA blocks: round-trip + mutated / truncated / random stream decoding.
    for iter in 0..520usize {
        let width = 1 + (rng.next_u32() as usize % 20);
        let lines = 1 + (rng.next_u32() as usize % 20);
        let ch_count = 1 + (iter % 4);
        let mut chosen = Vec::with_capacity(ch_count);
        for c in 0..ch_count {
            let name = NAMES[(iter + c * 3) % NAMES.len()];
            if !chosen.contains(&name) {
                chosen.push(name);
            }
        }
        chosen.sort_unstable();

        let mut channels = Vec::with_capacity(chosen.len());
        let mut row_bytes = 0usize;
        for (idx, &name) in chosen.iter().enumerate() {
            let pixel_type = match (iter + idx) % 3 {
                0 => PixelType::Half,
                1 => PixelType::Float,
                _ => PixelType::Uint,
            };
            row_bytes += width * pixel_type.bytes();
            channels.push(Channel {
                name,
                pixel_type,
                linear: (iter + idx).is_multiple_of(2),
            });
        }

        let total_bytes = row_bytes * lines;
        let mut raw = vec![0u8; total_bytes];
        rng.fill(&mut raw);

        let ac = if iter.is_multiple_of(2) {
            AcCompression::Huffman
        } else {
            AcCompression::Deflate
        };
        let level = if iter.is_multiple_of(5) {
            0.0
        } else {
            DEFAULT_LEVEL
        };

        let mut packed = Vec::new();
        ctx.compress_into(&raw, &channels, width, lines, level, ac, &mut packed)
            .unwrap();

        let mut out = vec![0u8; total_bytes];
        ctx.decompress_chunk(&packed, &channels, width, lines, &mut out)
            .unwrap();

        // Corrupt the compressed DWA block and ensure neither `decompress` nor `decompress_chunk`
        // ever panics on untrusted bytes.
        let damaged = mutate_adversarial(&mut rng, &packed, iter);
        let _ = ctx.decompress(&damaged, &channels, width, lines, &mut out);
        let _ = ctx.decompress_chunk(&damaged, &channels, width, lines, &mut out);

        if iter.is_multiple_of(4) {
            let sub = [
                Channel {
                    name: "BY",
                    pixel_type: PixelType::Half,
                    linear: false,
                }
                .with_sampling(2, 2),
                Channel {
                    name: "Y",
                    pixel_type: PixelType::Half,
                    linear: false,
                }
                .with_sampling(1, 1),
            ];
            let sub_len = width.div_ceil(2) * lines.div_ceil(2) * 2 + width * lines * 2;
            let mut sub_out = vec![0u8; sub_len];
            let _ = decompress_subsampled_chunk(&damaged, &sub, width, lines, &mut sub_out);
        }
    }
}
