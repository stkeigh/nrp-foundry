#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use openexr_nrp::dwa::{AcCompression, Channel, Context, DEFAULT_LEVEL};
use openexr_nrp::{
    PixelType, f16c_to_float, f16c_to_half, float_to_half, half_to_float, huf, rle, zip,
};

fuzz_target!(|data: &[u8]| {
    // 1. Half conversions: every finite half round-trips bit-identically.
    for chunk in data.as_chunks::<2>().0.iter().take(64) {
        let h = u16::from_le_bytes(*chunk);
        let f_imath = half_to_float(h);
        let f_f16c = f16c_to_float(h);
        if (h & 0x7c00) != 0x7c00 {
            assert_eq!(float_to_half(f_imath), h);
            assert_eq!(f16c_to_half(f_f16c), h);
        } else if f_imath.is_nan() {
            assert!(f_f16c.is_nan());
        }
    }

    // 2. Predictor/interleave + RLE + ZIP (levels 0..=12) lossless round-trips.
    let capped = &data[..data.len().min(2048)];
    let mut pred_slice = vec![0u8; capped.len()];
    zip::predict_and_interleave(capped, &mut pred_slice);
    assert_eq!(pred_slice, zip::encode_predictor_interleave(capped));
    assert_eq!(pred_slice, zip::deconstruct_bytes(capped));

    let mut recon_slice = vec![0u8; capped.len()];
    zip::deinterleave_and_reconstruct(&pred_slice, &mut recon_slice);
    assert_eq!(recon_slice, capped);

    let rle_packed = rle::compress(capped);
    let mut rle_out = vec![0u8; capped.len()];
    rle::decompress(&rle_packed, &mut rle_out).expect("valid RLE round-trip");
    assert_eq!(rle_out, capped);

    let level_idx = data.first().copied().unwrap_or(4) % 13;
    let level = zip::Level::new(level_idx).expect("0..=12 is valid");
    let zip_packed = zip::compress_at_level(capped, level);
    let mut zip_out = vec![0u8; capped.len()];
    zip::decompress(&zip_packed, &mut zip_out).expect("valid ZIP round-trip");
    assert_eq!(zip_out, capped);

    // 3. 16-bit Huffman lossless round-trip.
    let symbols: Vec<u16> = capped
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    let huf_packed = huf::compress(&symbols).expect("bounded symbol slice");
    let mut huf_out = vec![0u16; symbols.len()];
    huf::decompress(&huf_packed, &mut huf_out).expect("valid HUF round-trip");
    assert_eq!(huf_out, symbols);

    // 4. DWA mixed lossless + lossy block round-trip.
    if data.len() >= 16 {
        let width = 1 + usize::from(data[0] & 0x0f);
        let lines = 1 + usize::from(data[1] & 0x0f);
        let ac = if data[2] & 1 == 0 {
            AcCompression::Huffman
        } else {
            AcCompression::Deflate
        };
        let channels = [
            Channel {
                name: "A",
                pixel_type: PixelType::Half,
                linear: true,
            },
            Channel {
                name: "Y",
                pixel_type: PixelType::Half,
                linear: (data[2] & 2) != 0,
            },
            Channel {
                name: "Z",
                pixel_type: PixelType::Uint,
                linear: true,
            },
        ];
        let row_bytes = width * (2 + 2 + 4);
        let needed = row_bytes * lines;
        let mut raw = Vec::with_capacity(needed);
        while raw.len() < needed {
            let take = (needed - raw.len()).min(data.len());
            raw.extend_from_slice(&data[..take]);
        }

        let mut ctx = Context::new();
        let mut packed = Vec::new();
        ctx.compress_into(
            &raw,
            &channels,
            width,
            lines,
            DEFAULT_LEVEL,
            ac,
            &mut packed,
        )
        .expect("valid DWA block");
        let oneshot = openexr_nrp::dwa::compress(&raw, &channels, width, lines, DEFAULT_LEVEL, ac)
            .expect("valid oneshot DWA block");
        assert_eq!(packed, oneshot);

        let mut out = vec![0u8; needed];
        ctx.decompress_chunk(&packed, &channels, width, lines, &mut out)
            .expect("valid DWA chunk decode");
        for y in 0..lines {
            let src_line = &raw[y * row_bytes..(y + 1) * row_bytes];
            let dst_line = &out[y * row_bytes..(y + 1) * row_bytes];
            assert_eq!(&dst_line[..width * 2], &src_line[..width * 2]);
            assert_eq!(&dst_line[width * 4..], &src_line[width * 4..]);
        }
    }
});
