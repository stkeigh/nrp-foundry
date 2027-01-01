//! Integration tests covering bug fixes, `dwa::Context`, `dwa::decompress_chunk`,
//! per-channel subsampling, and the public `half`, `rle`, `zip`, and `huf` codecs.

#[cfg(feature = "dwa")]
use openexr_nrp::Error;
#[cfg(feature = "dwa")]
use openexr_nrp::PixelType;
#[cfg(feature = "dwa")]
use openexr_nrp::dwa::{
    AcCompression, Channel, Context, DEFAULT_LEVEL, SubsampledChannel, compress,
    compress_subsampled, decompress, decompress_chunk, decompress_subsampled,
    decompress_subsampled_chunk,
};
use openexr_nrp::{f16c_to_float, f16c_to_half, float_to_half, half, half_to_float, huf, rle, zip};

#[cfg(feature = "dwa")]
#[test]
fn linear_flag_applies_to_standalone_lossy_but_not_rgb_csc() {
    let (width, lines) = (16usize, 16usize);
    let make_plane = || -> Vec<u8> {
        let mut raw = Vec::with_capacity(width * lines * 2);
        for i in 0..width * lines {
            let h = float_to_half(0.05 + (i as f32) * 0.003);
            raw.extend_from_slice(&h.to_le_bytes());
        }
        raw
    };

    // Standalone "Y": `linear: false` and `linear: true` produce distinct compressed streams.
    let y_raw = make_plane();
    let y_nonlin = compress(
        &y_raw,
        &[Channel {
            name: "Y",
            pixel_type: PixelType::Half,
            linear: false,
        }],
        width,
        lines,
        DEFAULT_LEVEL,
        AcCompression::Huffman,
    )
    .unwrap();
    let y_lin = compress(
        &y_raw,
        &[Channel {
            name: "Y",
            pixel_type: PixelType::Half,
            linear: true,
        }],
        width,
        lines,
        DEFAULT_LEVEL,
        AcCompression::Huffman,
    )
    .unwrap();
    assert_ne!(y_nonlin, y_lin);

    // Matched "B", "G", "R" triplet: OpenEXRCore always uses perceptual nonlinear LUTs before
    // Y'CbCr CSC, ignoring `Channel::linear`.
    let mut rgb_raw = Vec::with_capacity(width * lines * 6);
    for y in 0..lines {
        for c in 0..3usize {
            for x in 0..width {
                let h = float_to_half(0.1 + (x * 2 + y * 3 + c * 5) as f32 * 0.004);
                rgb_raw.extend_from_slice(&h.to_le_bytes());
            }
        }
    }
    let rgb_false: Vec<Channel> = ["B", "G", "R"]
        .into_iter()
        .map(|name| Channel {
            name,
            pixel_type: PixelType::Half,
            linear: false,
        })
        .collect();
    let rgb_true: Vec<Channel> = ["B", "G", "R"]
        .into_iter()
        .map(|name| Channel {
            name,
            pixel_type: PixelType::Half,
            linear: true,
        })
        .collect();
    let packed_false = compress(
        &rgb_raw,
        &rgb_false,
        width,
        lines,
        DEFAULT_LEVEL,
        AcCompression::Huffman,
    )
    .unwrap();
    let packed_true = compress(
        &rgb_raw,
        &rgb_true,
        width,
        lines,
        DEFAULT_LEVEL,
        AcCompression::Huffman,
    )
    .unwrap();
    assert_eq!(packed_false, packed_true);
}

#[cfg(feature = "dwa")]
#[test]
fn zero_sized_streams_round_trip() {
    // Unknown-only block (`Z` channel): AC, DC, and RLE streams are all zero-sized.
    let z_ch = [Channel {
        name: "Z",
        pixel_type: PixelType::Uint,
        linear: false,
    }];
    let (w, h) = (128usize, 64usize);
    let z_raw: Vec<u8> = (0..(w * h) as u32)
        .flat_map(|v| (v / 8).to_le_bytes())
        .collect();
    let z_packed = compress(&z_raw, &z_ch, w, h, DEFAULT_LEVEL, AcCompression::Huffman).unwrap();
    let mut z_out = vec![0u8; z_raw.len()];
    decompress(&z_packed, &z_ch, w, h, &mut z_out).unwrap();
    assert_eq!(z_out, z_raw);

    let mut z_chunk_out = vec![0u8; z_raw.len()];
    decompress_chunk(&z_packed, &z_ch, w, h, &mut z_chunk_out).unwrap();
    assert_eq!(z_chunk_out, z_raw);
}

#[cfg(feature = "dwa")]
#[test]
fn odd_subsampled_dimensions_and_fallback_round_trip() {
    // Non-multiple dimensions (37 x 19) with horizontal-only (4:2:2) and 4:2:0 subsampling via
    // reusable `Context`.
    let sub_channels = [
        SubsampledChannel {
            name: "A",
            pixel_type: PixelType::Uint,
            linear: false,
            x_samples: 2,
            y_samples: 1,
        },
        Channel {
            name: "BY",
            pixel_type: PixelType::Float,
            linear: true,
        }
        .with_sampling(3, 2),
        Channel {
            name: "Y",
            pixel_type: PixelType::Half,
            linear: false,
        }
        .with_sampling(1, 1),
    ];
    let (sw, sh) = (37usize, 19usize);
    let mut s_raw = Vec::new();
    for y in 0..sh {
        for (c, ch) in sub_channels.iter().enumerate() {
            if y % ch.y_samples != 0 {
                continue;
            }
            for x in 0..sw.div_ceil(ch.x_samples) {
                match c {
                    0 => s_raw.extend_from_slice(&((x + y * 10) as u32).to_le_bytes()),
                    1 => s_raw.extend_from_slice(&((x as f32 - y as f32) * 0.125).to_le_bytes()),
                    _ => {
                        s_raw
                            .extend_from_slice(&float_to_half(0.5 + x as f32 * 0.01).to_le_bytes());
                    }
                }
            }
        }
    }

    let mut ctx = Context::new();
    let mut s_packed = Vec::new();
    ctx.compress_subsampled_into(
        &s_raw,
        &sub_channels,
        sw,
        sh,
        DEFAULT_LEVEL,
        AcCompression::Deflate,
        &mut s_packed,
    )
    .unwrap();
    let oneshot = compress_subsampled(
        &s_raw,
        &sub_channels,
        sw,
        sh,
        DEFAULT_LEVEL,
        AcCompression::Deflate,
    )
    .unwrap();
    assert_eq!(s_packed, oneshot);

    let mut s_out = vec![0u8; s_raw.len()];
    ctx.decompress_subsampled_chunk(&s_packed, &sub_channels, sw, sh, &mut s_out)
        .unwrap();
    let mut s_out2 = vec![0u8; s_raw.len()];
    decompress_subsampled_chunk(&oneshot, &sub_channels, sw, sh, &mut s_out2).unwrap();
    assert_eq!(s_out, s_out2);

    // Also test incompressible subsampled fallback (1x1).
    let tiny_sub = [Channel {
        name: "Y",
        pixel_type: PixelType::Half,
        linear: false,
    }
    .with_sampling(1, 1)];
    let tiny_raw = [0x00u8, 0x3c];
    let tiny_packed = compress_subsampled(
        &tiny_raw,
        &tiny_sub,
        1,
        1,
        DEFAULT_LEVEL,
        AcCompression::Huffman,
    )
    .unwrap();
    assert_eq!(tiny_packed, tiny_raw);
    let mut tiny_out = [0u8; 2];
    assert_eq!(
        decompress_subsampled(&tiny_packed, &tiny_sub, 1, 1, &mut tiny_out),
        Err(Error::CorruptChunk)
    );
    decompress_subsampled_chunk(&tiny_packed, &tiny_sub, 1, 1, &mut tiny_out).unwrap();
    assert_eq!(tiny_out, tiny_raw);
}

#[test]
fn public_building_block_codecs_interoperate() {
    // Root re-exports match `half::*` module functions.
    for h in [0x0000u16, 0x3c00, 0xc000, 0x7c00, 0x7c01, 0x0001] {
        assert_eq!(half_to_float(h).to_bits(), half::half_to_float(h).to_bits());
        assert_eq!(f16c_to_float(h).to_bits(), half::f16c_to_float(h).to_bits());
    }
    for f in [0.0f32, -0.0, 1.0, -2.5, 65504.0, 1e-7, f32::NAN] {
        assert_eq!(float_to_half(f), half::float_to_half(f));
        assert_eq!(f16c_to_half(f), half::f16c_to_half(f));
    }

    // OpenEXR `RLE_COMPRESSION` chunk pipeline: `zip::predict_and_interleave` -> `rle::compress`
    // -> `rle::decompress` -> `zip::deinterleave_and_reconstruct`.
    let scanline: Vec<u8> = (0..512u16)
        .flat_map(|i| (0x3c00u16 + (i / 16)).to_le_bytes())
        .collect();
    let mut predicted = vec![0u8; scanline.len()];
    zip::predict_and_interleave(&scanline, &mut predicted);
    assert_eq!(predicted, zip::encode_predictor_interleave(&scanline));
    assert_eq!(predicted, zip::deconstruct_bytes(&scanline));
    let rle_packed = rle::compress(&predicted);
    assert!(rle_packed.len() < scanline.len());

    let mut rle_unpacked = vec![0u8; scanline.len()];
    rle::decompress(&rle_packed, &mut rle_unpacked).unwrap();
    let mut reconstructed = vec![0u8; scanline.len()];
    zip::deinterleave_and_reconstruct(&rle_unpacked, &mut reconstructed);
    assert_eq!(reconstructed, scanline);
    zip::reconstruct_bytes(&mut rle_unpacked, &mut reconstructed).unwrap();
    assert_eq!(reconstructed, scanline);

    // OpenEXR `ZIP` codec (default level 4 and near-optimal level 12).
    let zip_packed = zip::compress(&scanline);
    let zip_l12 = zip::compress_at_level(&scanline, zip::Level::L12);
    assert!(zip_packed.len() < scanline.len());
    assert!(zip_l12.len() <= zip_packed.len());
    let mut zip_out = vec![0u8; scanline.len()];
    zip::decompress(&zip_packed, &mut zip_out).unwrap();
    assert_eq!(zip_out, scanline);
    zip::decompress(&zip_l12, &mut zip_out).unwrap();
    assert_eq!(zip_out, scanline);

    // OpenEXR 16-bit `HUF` codec.
    let halves: Vec<u16> = scanline
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    let huf_packed = huf::compress(&halves).unwrap();
    assert!(huf_packed.len() < scanline.len());
    let mut huf_out = vec![0u16; halves.len()];
    huf::decompress(&huf_packed, &mut huf_out).unwrap();
    assert_eq!(huf_out, halves);
}
