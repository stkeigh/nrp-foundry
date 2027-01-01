#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use openexr_nrp::dwa::{Channel, Context};
use openexr_nrp::{PixelType, huf, rle, zip};

const CHANNEL_NAMES: [&str; 8] = ["A", "B", "BY", "G", "R", "RY", "Y", "Z"];

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let selector = data[0];
    let size_hint = usize::from(u16::from_le_bytes([data[1], data[2]])) % 2049;
    let flags = data[3];
    let payload = &data[4..];

    match selector % 5 {
        0 => {
            let mut out = vec![0u8; size_hint];
            let _ = rle::decompress(payload, &mut out);
        }
        1 => {
            let mut out = vec![0u8; size_hint];
            let _ = zip::decompress(payload, &mut out);
            let mut recon = vec![0u8; payload.len()];
            zip::deinterleave_and_reconstruct(payload, &mut recon);
        }
        2 => {
            let mut out = vec![0u16; size_hint];
            let _ = huf::decompress(payload, &mut out);
        }
        3 => {
            let width = 1 + usize::from(flags & 0x0f);
            let lines = 1 + usize::from((flags >> 4) & 0x0f);
            let ch_count = 1 + (size_hint % 4);
            let mut channels = Vec::with_capacity(ch_count);
            let mut row_bytes = 0usize;
            for i in 0..ch_count {
                let name = CHANNEL_NAMES[(usize::from(selector) + i * 2) % CHANNEL_NAMES.len()];
                let pixel_type = match (size_hint + i) % 3 {
                    0 => PixelType::Uint,
                    1 => PixelType::Half,
                    _ => PixelType::Float,
                };
                row_bytes += width * pixel_type.bytes();
                channels.push(Channel {
                    name,
                    pixel_type,
                    linear: (flags & (1 << (i % 8))) != 0,
                });
            }
            let mut out = vec![0u8; row_bytes * lines];
            let mut ctx = Context::new();
            let _ = ctx.decompress(payload, &channels, width, lines, &mut out);
            let _ = ctx.decompress_chunk(payload, &channels, width, lines, &mut out);
        }
        _ => {
            let width = 1 + usize::from(flags & 0x0f);
            let lines = 1 + usize::from((flags >> 4) & 0x0f);
            let xs = 1 + (size_hint % 3);
            let ys = 1 + ((size_hint >> 2) % 3);
            let sub = [
                Channel {
                    name: "BY",
                    pixel_type: PixelType::Half,
                    linear: false,
                }
                .with_sampling(xs, ys),
                Channel {
                    name: "Y",
                    pixel_type: PixelType::Half,
                    linear: (flags & 1) != 0,
                }
                .with_sampling(1, 1),
            ];
            let total_bytes = width.div_ceil(xs) * lines.div_ceil(ys) * 2 + width * lines * 2;
            let mut out = vec![0u8; total_bytes];
            let _ = openexr_nrp::dwa::decompress_subsampled_chunk(
                payload, &sub, width, lines, &mut out,
            );
        }
    }
});
