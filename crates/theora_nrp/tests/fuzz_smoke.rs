//! Deterministic in-tree fuzz-smoke suite exercising `OgvDecoder`, `OgvReader`
//! (streaming, duration, and seeking), `decode_headerin`, `DecCtx`, and planar
//! `ColorMatrix` conversions across 600+ adversarial, truncated, bit-flipped,
//! spliced, and pseudo-random inputs on stable Rust.

use std::io::Cursor;
use theora_nrp::{
    ColorMatrix, Comment, DecCtx, ImgPlane, Info, OgvDecoder, OgvEvent, OgvReader, Packet,
    decode_headerin, ycbcr_to_bgra_matrix, ycbcr_to_rgb_matrix, ycbcr_to_rgba_matrix,
};

const MAX_FUZZ_PIXELS: u64 = 128 * 128;

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

fn read_seed(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).unwrap()
}

fn exercise_ogv_bytes(data: &[u8], seek_hint: u64) {
    let mut ogv = OgvDecoder::with_max_pixels(MAX_FUZZ_PIXELS);
    let pp = data.first().map_or(0, |b| i32::from(b % 8));
    let _ = ogv.set_pplevel(pp);
    for chunk in data.chunks(257) {
        if ogv.write(chunk) != 0 {
            break;
        }
        let mut frames = 0usize;
        while let Ok(Some(ev)) = ogv.next_event() {
            if let OgvEvent::VideoFrame { .. } = ev {
                let (w, h) = ogv.picture_dimensions().unwrap_or((0, 0));
                let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
                let matrix = ogv
                    .info()
                    .map_or(ColorMatrix::Bt601Studio, ColorMatrix::for_info);
                let _ = ogv.picture_rgba_with_matrix(&mut rgba, (w as usize) * 4, matrix);
                frames += 1;
                if frames >= 4 {
                    break;
                }
            }
        }
    }
    ogv.mark_eof();
    let _ = ogv.next_event();

    if let Ok(mut reader) = OgvReader::open_with_max_pixels(Cursor::new(data), MAX_FUZZ_PIXELS) {
        let _ = reader.total_frames();
        let _ = reader.duration_seconds();
        let matrix = reader.color_matrix();
        let (w, h) = reader.picture_dimensions();
        let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        for _ in 0..3 {
            match reader.next_video_frame() {
                Ok(Some(f)) => {
                    let _ = f.picture_rgba_with_matrix(&mut rgba, (w as usize) * 4, matrix);
                }
                Ok(None) | Err(_) => break,
            }
        }
        let _ = reader.seek_to_frame(seek_hint % 12);
        let _ = reader.next_video_frame();
    }
}

fn exercise_raw_and_color(data: &[u8]) {
    if data.len() >= 12 {
        let yw = i32::from(data[0] % 35) - 2;
        let yh = i32::from(data[1] % 35) - 2;
        let (cw, ch) = match data[2] & 3 {
            0 => ((yw + 1) / 2, (yh + 1) / 2),
            1 => ((yw + 1) / 2, yh),
            2 => (yw, yh),
            _ => (i32::from(data[3] % 20) - 2, i32::from(data[4] % 20) - 2),
        };
        let ys = yw + i32::from(data[5] % 9) - 2;
        let cs = cw + i32::from(data[6] % 9) - 2;
        let matrix = match data[7] & 3 {
            0 => ColorMatrix::Bt601Studio,
            1 => ColorMatrix::Bt601Full,
            2 => ColorMatrix::Bt709Studio,
            _ => ColorMatrix::Bt709Full,
        };
        let payload = &data[8..];
        let planes = [
            ImgPlane {
                width: yw,
                height: yh,
                stride: ys,
                data: payload,
            },
            ImgPlane {
                width: cw,
                height: ch,
                stride: cs,
                data: payload,
            },
            ImgPlane {
                width: cw,
                height: ch,
                stride: cs,
                data: payload,
            },
        ];
        let w = yw.max(0) as usize;
        let h = yh.max(0) as usize;
        let mut rgb = vec![0u8; w * h * 3];
        let mut rgba = vec![0u8; w * h * 4];
        let _ = ycbcr_to_rgb_matrix(&planes, &mut rgb, w * 3, matrix);
        let _ = ycbcr_to_rgba_matrix(&planes, &mut rgba, w * 4, matrix);
        let _ = ycbcr_to_bgra_matrix(&planes, &mut rgba, w * 4, matrix);
    }

    let mut info = Info::new();
    let mut comment = Comment::new();
    let mut setup = None;
    let mut decoder: Option<DecCtx> = None;
    let mut cursor = 0usize;
    let mut packetno = 0i64;
    while cursor < data.len() && packetno < 16 {
        let len = usize::from(data[cursor]);
        cursor += 1;
        let end = cursor.saturating_add(len).min(data.len());
        let slice = &data[cursor..end];
        cursor = end;
        let pkt = Packet {
            packet: slice,
            b_o_s: i64::from(packetno == 0),
            packetno,
            ..Packet::default()
        };
        packetno += 1;

        if decoder.is_none() {
            let ret = decode_headerin(&mut info, &mut comment, &mut setup, &pkt);
            if ret < 0 {
                break;
            }
            if ret > 0 {
                continue;
            }
            let Some(s) = setup.as_ref() else { break };
            let Some(mut dec) = DecCtx::alloc_with_max_pixels(&info, s, MAX_FUZZ_PIXELS) else {
                break;
            };
            let _ = dec.set_pplevel((packetno as i32) % 8);
            decoder = Some(dec);
        }

        if let Some(dec) = decoder.as_mut() {
            let mut gp = -1;
            let _ = dec.packetin(&pkt, Some(&mut gp));
            let _ = dec.ycbcr_out();
        }
    }
}

#[test]
fn deterministic_fuzz_smoke_600_plus_inputs() {
    let seeds = [
        read_seed("tiny.ogv"),
        read_seed("p420.ogv"),
        read_seed("p422.ogv"),
        read_seed("p444.ogv"),
        read_seed("dropped.ogv"),
        read_seed("nokey.ogv"),
        read_seed("nomatrix.ogv"),
        read_seed("toolong.ogv"),
    ];

    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let mut total_cases = 0usize;

    // 1. Systematic truncations across valid and invalid `.ogv` seeds (160 inputs).
    for seed in &seeds {
        for step in 0..20 {
            let cut = (seed.len() * step) / 20;
            exercise_ogv_bytes(&seed[..cut], step as u64);
            total_cases += 1;
        }
    }

    // 2. Bit-flipped, byte-overwritten, spliced, and granule-corrupted `.ogv` mutations (300 inputs).
    for i in 0..300 {
        let base = &seeds[i % seeds.len()];
        let mut buf = base.clone();
        let mutations = 1 + rng.next_usize(12);
        for _ in 0..mutations {
            if buf.is_empty() {
                break;
            }
            let idx = rng.next_usize(buf.len());
            match rng.next_usize(4) {
                0 => buf[idx] ^= 1u8 << (rng.next_u64() & 7),
                1 => buf[idx] = rng.next_u64() as u8,
                2 => {
                    let cut = rng.next_usize(buf.len());
                    buf.truncate(cut);
                }
                _ => {
                    let other = &seeds[rng.next_usize(seeds.len())];
                    let take = rng.next_usize(other.len().min(128));
                    buf.extend_from_slice(&other[..take]);
                }
            }
        }
        exercise_ogv_bytes(&buf, rng.next_u64());
        total_cases += 1;
    }

    // 3. Pure pseudo-random + crafted `"OggS"` / `"\x80theora"` adversarial inputs
    //    for both container + raw packet + colour fuzzers (200 inputs).
    for i in 0..200 {
        let len = rng.next_usize(1536);
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        if i % 3 == 0 && buf.len() >= 16 {
            buf[0..4].copy_from_slice(b"OggS");
        } else if i % 3 == 1 && buf.len() >= 16 {
            buf[0] = 7;
            buf[1..8].copy_from_slice(b"\x80theora");
        }
        exercise_ogv_bytes(&buf, rng.next_u64());
        exercise_raw_and_color(&buf);
        total_cases += 1;
    }

    assert!(total_cases >= 650);
}
