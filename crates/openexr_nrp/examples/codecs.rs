//! End-to-end demonstration of `openexr_nrp`'s codecs:
//! `half`, `zip` (raw predictor/interleave and levels `0..=12`), `rle`, `huf`, and `dwa`.
//!
//! ```sh
//! cargo run --example codecs
//! ```

use openexr_nrp::dwa::{AcCompression, Channel, Context, DEFAULT_LEVEL};
use openexr_nrp::{
    PixelType, f16c_to_float, f16c_to_half, float_to_half, half_to_float, huf, rle, zip,
};

fn demo_half() {
    let sample = -1.75_f32;
    let h = float_to_half(sample);
    assert_eq!(half_to_float(h).to_bits(), sample.to_bits());
    assert_eq!(f16c_to_half(sample), h);

    // Signalling NaN: Imath preserves the signalling bit; x86 F16C quiets it.
    let snan: u16 = 0x7c05;
    let imath_bits = half_to_float(snan).to_bits();
    let f16c_bits = f16c_to_float(snan).to_bits();
    assert_eq!(imath_bits & 0x0040_0000, 0);
    assert_ne!(f16c_bits & 0x0040_0000, 0);
    println!(
        "half : {sample} -> 0x{h:04x} (sNaN 0x{snan:04x}: Imath=0x{imath_bits:08x}, F16C=0x{f16c_bits:08x})"
    );
}

fn demo_zip_and_rle(scanline: &[u8]) {
    // Raw predictor + byte-split primitives (usable with any external deflate coder).
    let mut predicted = vec![0u8; scanline.len()];
    zip::predict_and_interleave(scanline, &mut predicted);
    assert_eq!(predicted, zip::encode_predictor_interleave(scanline));

    let mut rebuilt = vec![0u8; scanline.len()];
    zip::deinterleave_and_reconstruct(&predicted, &mut rebuilt);
    assert_eq!(rebuilt, scanline);

    // OpenEXR RLE scanline chunk pipeline: predictor/interleave + signed PackBits RLE.
    let rle_stream = rle::compress(&predicted);
    let mut rle_decoded = vec![0u8; scanline.len()];
    rle::decompress(&rle_stream, &mut rle_decoded).unwrap();
    zip::deinterleave_and_reconstruct(&rle_decoded, &mut rebuilt);
    assert_eq!(rebuilt, scanline);

    // OpenEXRCore ZIP block codec at default level 4 and maximum level 12.
    let zip_l4 = zip::compress(scanline);
    let zip_l12 = zip::compress_at_level(scanline, zip::Level::L12);
    let mut zip_out = vec![0u8; scanline.len()];
    zip::decompress(&zip_l12, &mut zip_out).unwrap();
    assert_eq!(zip_out, scanline);

    println!("rle  : {} B -> {} B", scanline.len(), rle_stream.len());
    println!(
        "zip  : {} B -> {} B (L4) / {} B (L12)",
        scanline.len(),
        zip_l4.len(),
        zip_l12.len()
    );
}

fn demo_huf(scanline: &[u8]) {
    let symbols: Vec<u16> = scanline
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    let packed = huf::compress(&symbols).unwrap();
    let mut decoded = vec![0u16; symbols.len()];
    huf::decompress(&packed, &mut decoded).unwrap();
    assert_eq!(decoded, symbols);
    println!(
        "huf  : {} symbols ({} B) -> {} B",
        symbols.len(),
        scanline.len(),
        packed.len()
    );
}

fn demo_dwa() {
    let channels = [
        Channel {
            name: "A",
            pixel_type: PixelType::Half,
            linear: true,
        },
        Channel {
            name: "B",
            pixel_type: PixelType::Half,
            linear: false,
        },
        Channel {
            name: "G",
            pixel_type: PixelType::Half,
            linear: false,
        },
        Channel {
            name: "R",
            pixel_type: PixelType::Half,
            linear: false,
        },
        Channel {
            name: "Z",
            pixel_type: PixelType::Float,
            linear: true,
        },
    ];
    let (width, lines) = (64usize, 32usize);
    let mut raw = Vec::with_capacity(width * lines * (4 * 2 + 4));
    for y in 0..lines {
        // Lossless RLE alpha channel.
        for _ in 0..width {
            raw.extend_from_slice(&float_to_half(1.0).to_le_bytes());
        }
        // Lossy Y'CbCr + DCT B, G, R channels.
        for c in 0..3usize {
            for x in 0..width {
                let v = 0.15 + (x * (c + 1) + y * 2) as f32 * 0.0025;
                raw.extend_from_slice(&float_to_half(v).to_le_bytes());
            }
        }
        // Lossless zlib depth channel.
        for x in 0..width {
            let depth = 10.0 + (x + y) as f32 * 0.05;
            raw.extend_from_slice(&depth.to_le_bytes());
        }
    }

    let mut ctx = Context::new();
    let mut packed = Vec::new();
    ctx.compress_into(
        &raw,
        &channels,
        width,
        lines,
        DEFAULT_LEVEL,
        AcCompression::Huffman,
        &mut packed,
    )
    .unwrap();

    let mut decoded = vec![0u8; raw.len()];
    ctx.decompress_chunk(&packed, &channels, width, lines, &mut decoded)
        .unwrap();

    // Verify lossless A and Z rows survived bit-for-bit inside the mixed DWA block.
    let line_stride = width * (4 * 2 + 4);
    let z_offset = width * 4 * 2;
    for y in 0..lines {
        let src_line = &raw[y * line_stride..(y + 1) * line_stride];
        let dst_line = &decoded[y * line_stride..(y + 1) * line_stride];
        assert_eq!(&dst_line[..width * 2], &src_line[..width * 2]);
        assert_eq!(&dst_line[z_offset..], &src_line[z_offset..]);
    }
    println!(
        "dwaa : {} B -> {} B ({:.1}%)",
        raw.len(),
        packed.len(),
        100.0 * packed.len() as f64 / raw.len() as f64
    );
}

fn main() {
    let scanline: Vec<u8> = (0..1024u16)
        .flat_map(|i| float_to_half(0.25 + f32::from(i / 8) * 0.01).to_le_bytes())
        .collect();

    demo_half();
    demo_zip_and_rle(&scanline);
    demo_huf(&scanline);
    demo_dwa();
}
