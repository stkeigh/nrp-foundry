//! Deterministic in-tree fuzz-smoke test suite feeding 700+ adversarial, truncated,
//! bit-flipped, RLE-bomb, skippable, malformed-dictionary, and PRNG-generated inputs into
//! one-shot, streaming, and dictionary APIs on every `cargo test` run.

use std::io::Read;

use zstd_nrp::io::Decoder;
use zstd_nrp::{
    CompressOptions, DecompressOptions, Dictionary, Level, StreamCompressor, StreamDecompressor,
    compress, compress_with_dict, compress_with_options, decompress, decompress_with_dict,
    decompress_with_options, decompressed_size, frame_dict_id,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let w = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&w[..chunk.len()]);
        }
    }
}

fn exercise_all_decoders(untrusted: &[u8], dict: &Dictionary) {
    let _ = decompressed_size(untrusted);
    let _ = frame_dict_id(untrusted);
    let _ = decompress(untrusted, 32 * 1024);
    let _ = decompress_with_dict(untrusted, 32 * 1024, dict);
    let _ = decompress_with_options(untrusted, 32 * 1024, DecompressOptions::strict());
    let _ = decompress_with_options(
        untrusted,
        32 * 1024,
        DecompressOptions::strict()
            .with_multi_frame(true)
            .with_max_window_log(18),
    );

    let mut sdec = StreamDecompressor::with_options_and_dictionary(
        DecompressOptions::strict()
            .with_multi_frame(true)
            .with_max_window_log(18),
        dict,
    );
    let mut out = Vec::new();
    let mut ok = true;
    for chunk in untrusted.chunks(19) {
        if sdec.decompress_chunk(chunk, &mut out).is_err() || out.len() > 256 * 1024 {
            ok = false;
            break;
        }
    }
    if ok {
        let _ = sdec.finish();
    }

    let mut io_dec = Decoder::with_options_and_dictionary(
        untrusted,
        DecompressOptions::strict()
            .with_multi_frame(true)
            .with_max_window_log(18),
        dict.clone(),
    );
    let mut buf = [0u8; 4096];
    let mut total = 0usize;
    while let Ok(n) = io_dec.read(&mut buf) {
        if n == 0 || total > 256 * 1024 {
            break;
        }
        total += n;
    }
}

#[test]
fn deterministic_fuzz_smoke_adversarial_and_mutated_inputs() {
    let mut rng = SplitMix64(0x257D_F022_2026_1123);

    let samples: Vec<Vec<u8>> = (0..32u32)
        .map(|i| format!("header_key=value_{i};common_prefix_0123456789;end\n").into_bytes())
        .collect();
    let sample_refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let trained_dict_bytes = Dictionary::train(&sample_refs, 1024).unwrap();
    let trained_dict = Dictionary::new(&trained_dict_bytes).unwrap();

    let rle_seed = vec![b'A'; 40_000];
    let seeds: Vec<Vec<u8>> = vec![
        compress(b"", Level::DEFAULT).unwrap(),
        compress(&rle_seed, Level::new(1).unwrap()).unwrap(),
        compress_with_options(
            &b"structured seed frame with checksum and sequences! ".repeat(300),
            CompressOptions::new(Level::new(9).unwrap()).with_checksum(true),
        )
        .unwrap(),
        compress_with_dict(
            b"header_key=value_99;common_prefix_0123456789;end\n",
            Level::DEFAULT,
            &trained_dict,
        )
        .unwrap(),
        vec![
            0x28, 0xB5, 0x2F, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        ],
        vec![0x28, 0xB5, 0x2F, 0xFD, 0x08, 0x00, 0x01, 0x00, 0x00],
        vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0xF8, 0x01, 0x00, 0x00],
        vec![0x50, 0x2A, 0x4D, 0x18, 0xFF, 0xFF, 0xFF, 0x7F, 0x00],
        vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x10, 0xFF, 0xFF, 0xFF, b'Z'],
    ];

    let mut total_cases = 0usize;

    for seed in &seeds {
        exercise_all_decoders(seed, &trained_dict);
        total_cases += 1;
        let step = (seed.len() / 25).max(1);
        let mut cut = 0;
        while cut < seed.len() {
            exercise_all_decoders(&seed[..cut], &trained_dict);
            total_cases += 1;
            cut += step;
        }
    }

    for i in 0..400usize {
        let base = &seeds[i % seeds.len()];
        let mut mutated = base.clone();
        if !mutated.is_empty() {
            let flips = 1 + rng.next_usize(6);
            for _ in 0..flips {
                let idx = rng.next_usize(mutated.len());
                mutated[idx] ^= 1u8 << (rng.next_usize(8) as u32);
            }
            if rng.next_usize(4) == 0 {
                let new_len = rng.next_usize(mutated.len());
                mutated.truncate(new_len);
            }
        }
        exercise_all_decoders(&mutated, &trained_dict);

        let mut bad_dict = trained_dict_bytes.clone();
        let didx = 4 + rng.next_usize(bad_dict.len() - 4);
        bad_dict[didx] = rng.next_u64() as u8;
        if rng.next_usize(5) == 0 {
            let dlen = rng.next_usize(bad_dict.len());
            bad_dict.truncate(dlen);
        }
        if let Ok(d) = Dictionary::new(&bad_dict) {
            let _ = decompress_with_dict(&mutated, 8192, &d);
        }
        total_cases += 1;
    }

    let mut rand_buf = vec![0u8; 512];
    for i in 0..200usize {
        let len = rng.next_usize(512);
        rng.fill_bytes(&mut rand_buf[..len]);
        if i.is_multiple_of(2) && len >= 4 {
            rand_buf[..4].copy_from_slice(&0xFD2F_B528u32.to_le_bytes());
        } else if i.is_multiple_of(5) && len >= 4 {
            rand_buf[..4].copy_from_slice(&0xEC30_A437u32.to_le_bytes());
            let _ = Dictionary::new(&rand_buf[..len]);
        }
        exercise_all_decoders(&rand_buf[..len], &trained_dict);
        total_cases += 1;
    }

    assert!(total_cases >= 650, "ran {total_cases} fuzz-smoke cases");
}

#[test]
fn deterministic_fuzz_smoke_randomized_streaming_roundtrips() {
    let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
    for _ in 0..80usize {
        let len = rng.next_usize(20_000);
        let mut payload = vec![0u8; len];
        for b in &mut payload {
            *b = b'a' + (rng.next_usize(8) as u8);
        }
        let lvl = Level::new_clamped((rng.next_usize(24) as i32) - 4);
        let chunk_sz = 1 + rng.next_usize(4096);

        let mut enc = StreamCompressor::with_options(CompressOptions::new(lvl).with_checksum(true))
            .with_max_window_log(15);
        let mut framed = Vec::new();
        for ch in payload.chunks(chunk_sz) {
            enc.update(ch, &mut framed).unwrap();
        }
        enc.finish(&mut framed).unwrap();

        let mut dec = StreamDecompressor::new();
        let mut restored = Vec::new();
        for ch in framed.chunks(1 + rng.next_usize(512)) {
            dec.decompress_chunk(ch, &mut restored).unwrap();
        }
        dec.finish().unwrap();
        assert_eq!(restored, payload);
    }
}
