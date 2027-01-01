//! Comprehensive tests for bounded-window `StreamCompressor` & `StreamDecompressor`,
//! `std::io::{Encoder, Decoder}` incremental block streaming, and pure-Rust RFC 8878
//! `Dictionary::train` / `Dictionary::from_samples` + `compress_with_dict`.

use std::io::{Read, Write};

use zstd_nrp::io::{Decoder, Encoder};
use zstd_nrp::stream::{StreamCompressor, StreamDecompressor};
use zstd_nrp::{
    CompressError, CompressOptions, Compressor, DecompressErrorKind, DecompressOptions, Dictionary,
    Level, TrainError, compress, compress_into_with_dict, compress_with_dict,
    compress_with_dict_and_options, compress_with_options, decompress, decompress_with_dict,
    decompress_with_options, frame_dict_id,
};

fn make_skippable(nibble: u8, payload: &[u8]) -> Vec<u8> {
    let magic = 0x184D_2A50u32 | u32::from(nibble & 0x0F);
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&magic.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn stream_compressor_emits_header_on_first_write_and_flushes_128k_blocks_incrementally() {
    let mut enc =
        StreamCompressor::with_options(CompressOptions::new(Level::DEFAULT).with_checksum(true))
            .with_max_window_log(17); // 128 KiB sliding window
    assert!(!enc.is_finished());

    let mut out = Vec::new();
    // Empty update writes nothing
    enc.update(&[], &mut out).unwrap();
    assert_eq!(out, b"");

    // Small first write emits the frame header immediately (< 18 bytes) without waiting for finish
    enc.update(b"header trigger!", &mut out).unwrap();
    let header_len = out.len();
    assert!((6..=18).contains(&header_len), "header_len = {header_len}");

    // Writing 300 KiB (>= 2 * 128 KiB blocks) MUST emit compressed blocks before finish()
    let big_chunk = b"0123456789abcdef_bounded_streaming_payload_".repeat(7500); // ~322.5 KiB
    enc.update(&big_chunk, &mut out).unwrap();
    let mid_len = out.len();
    assert!(
        mid_len > header_len + 20,
        "expected >= 2 blocks emitted mid-stream, got {mid_len}"
    );

    // Explicit flush_block flushes remaining < 128 KiB tail with Last_Block = 0
    enc.flush_block(&mut out).unwrap();
    let after_flush_len = out.len();
    assert!(after_flush_len > mid_len);

    // A live StreamDecompressor can ALREADY decode all bytes flushed so far before finish()!
    let mut live_dec = StreamDecompressor::new();
    let mut live_out = Vec::new();
    live_dec.decompress_chunk(&out, &mut live_out).unwrap();
    assert_eq!(live_out.len(), 15 + big_chunk.len());
    assert!(live_out.starts_with(b"header trigger!"));
    assert_eq!(&live_out[15..], &big_chunk[..]);

    // Finalizing appends empty Last_Block = 1 (3 bytes) + 4-byte XXH64 checksum (7 bytes)
    enc.finish(&mut out).unwrap();
    assert!(enc.is_finished());
    assert_eq!(out.len(), after_flush_len + 7);
    assert_eq!(
        enc.update(b"more", &mut out),
        Err(CompressError::AlreadyFinished)
    );
    assert_eq!(
        enc.flush_block(&mut out),
        Err(CompressError::AlreadyFinished)
    );

    // Feed remaining 7 bytes to live_dec and finish cleanly
    live_dec
        .decompress_chunk(&out[after_flush_len..], &mut live_out)
        .unwrap();
    live_dec.finish().unwrap();
    assert_eq!(live_out.len(), 15 + big_chunk.len());

    // Also verifies under strict one-shot decompress_with_options
    let strict_decoded =
        decompress_with_options(&out, live_out.len(), DecompressOptions::strict()).unwrap();
    assert_eq!(strict_decoded, live_out);
}

#[test]
fn stream_roundtrip_across_all_strategy_families_and_sliding_window_compaction() {
    // 1.2 MiB with 64 KiB window (max_window_log = 16) forces > 18 sliding-window compactions
    // in StreamCompressor AND > 18 circular RingWindow wrap-arounds in StreamDecompressor!
    let mut data = Vec::with_capacity(1_250_000);
    for i in 0..25_000u32 {
        data.extend_from_slice(
            format!(
                "row={i:05}|key=alpha_{}|val={}\n",
                i % 97,
                i.wrapping_mul(2_654_435_761)
            )
            .as_bytes(),
        );
    }

    for lvl_num in [-5, 1, 3, 5, 7, 13, 17, 19] {
        let level = Level::new(lvl_num).unwrap();
        let data_slice = if lvl_num >= 17 {
            &data[..300_000]
        } else {
            &data[..]
        };

        let mut enc =
            StreamCompressor::with_options(CompressOptions::new(level).with_checksum(true))
                .with_max_window_log(16);

        let mut compressed = Vec::new();
        for chunk in data_slice.chunks(11_113) {
            enc.update(chunk, &mut compressed).unwrap();
        }
        enc.finish(&mut compressed).unwrap();

        // Decode in tiny prime-sized chunks, clearing `chunk_out` on every iteration to prove
        // StreamDecompressor relies ONLY on its internal bounded circular RingWindow!
        let mut dec = StreamDecompressor::with_options(
            DecompressOptions::strict()
                .with_multi_frame(true)
                .with_max_window_log(16),
        );
        let mut reassembled = Vec::with_capacity(data_slice.len());
        let mut scratch = Vec::new();
        for c_chunk in compressed.chunks(257) {
            // Seed `scratch` with sentinel bytes to verify StreamDecompressor never reads
            // caller-owned prefix bytes as frame history!
            scratch.clear();
            scratch.extend_from_slice(b"SENTINEL");
            let written = dec.decompress_chunk(c_chunk, &mut scratch).unwrap();
            assert_eq!(scratch.len(), 8 + written);
            reassembled.extend_from_slice(&scratch[8..]);
        }
        dec.finish().unwrap();
        assert_eq!(reassembled, data_slice, "mismatch at level {lvl_num}");

        // Test reset() reuse on both StreamCompressor and StreamDecompressor
        enc.reset();
        dec.reset();
        let mut c2 = Vec::new();
        enc.update(b"reused frame payload!", &mut c2).unwrap();
        enc.finish(&mut c2).unwrap();
        let mut d2 = Vec::new();
        dec.decompress_chunk(&c2, &mut d2).unwrap();
        dec.finish().unwrap();
        assert_eq!(d2, b"reused frame payload!");
    }
}

#[test]
fn stream_decompressor_validates_fcs_checksum_window_cap_skippable_and_truncation() {
    // 1. Declared Frame_Content_Size mismatch rejected even with default StreamDecompressor::new()
    let bad_fcs = [
        0x28, 0xB5, 0x2F, 0xFD, 0x20, 10, // Single_Segment, FCS = 10
        0x29, 0x00, 0x00, b'h', b'e', b'l', b'l', b'o', // 5 bytes, Last_Block = 1
    ];
    let mut dec = StreamDecompressor::new();
    let err = dec.decompress_chunk(&bad_fcs, &mut Vec::new()).unwrap_err();
    assert_eq!(err.kind(), DecompressErrorKind::ContentSizeMismatch);

    // 2. Window cap enforcement via max_window_log and set_max_window_bytes
    let frame_2mib = {
        let mut e = StreamCompressor::new(Level::DEFAULT); // level 3 -> window_log = 21 (2 MiB)
        let mut v = Vec::new();
        e.update(b"window test", &mut v).unwrap();
        e.finish(&mut v).unwrap();
        v
    };
    let mut capped_dec =
        StreamDecompressor::with_options(DecompressOptions::new().with_max_window_log(15)); // 32 KiB max
    let win_err = capped_dec
        .decompress_chunk(&frame_2mib, &mut Vec::new())
        .unwrap_err();
    assert_eq!(win_err.kind(), DecompressErrorKind::CorruptedInput);

    // 3. Concatenated multi-frame + skippable frames + 1-byte trickle feeding + truncation checks
    let f1 = compress_with_options(
        b"first frame! ",
        CompressOptions::new(Level::DEFAULT).with_checksum(true),
    )
    .unwrap();
    let f2 = compress(b"second frame!", Level::new(9).unwrap()).unwrap();
    let skip_empty = make_skippable(0, b"");
    let skip_buf = vec![0x55; 70_000];
    let skip_large = make_skippable(0xA, &skip_buf);

    let mut stream = Vec::new();
    stream.extend_from_slice(&skip_empty);
    stream.extend_from_slice(&f1);
    stream.extend_from_slice(&skip_large);
    stream.extend_from_slice(&f2);

    let mut trickle = StreamDecompressor::new();
    let mut out = Vec::new();
    for b in &stream {
        trickle
            .decompress_chunk(core::slice::from_ref(b), &mut out)
            .unwrap();
    }
    trickle.finish().unwrap();
    assert_eq!(out, b"first frame! second frame!");

    // Every proper prefix of `f1` (from 1 byte up to f1.len() - 1) MUST fail on chunk or finish()!
    for cut in 1..f1.len() {
        let mut td = StreamDecompressor::with_options(DecompressOptions::new());
        let mut tmp = Vec::new();
        let res = td
            .decompress_chunk(&f1[..cut], &mut tmp)
            .and_then(|_| td.finish());
        assert!(
            res.is_err(),
            "expected error on truncated prefix {cut}/{}",
            f1.len()
        );
    }

    // Corrupted checksum at end of f1 is caught
    let mut bad_ck = f1.clone();
    let last = bad_ck.len() - 1;
    bad_ck[last] ^= 0x80;
    let mut ck_dec = StreamDecompressor::new();
    assert_eq!(
        ck_dec
            .decompress_chunk(&bad_ck, &mut Vec::new())
            .unwrap_err()
            .kind(),
        DecompressErrorKind::ChecksumMismatch
    );
}

#[test]
fn std_io_encoder_flushes_blocks_on_write_and_supports_dictionaries() {
    // Verify io::Encoder flushes compressed blocks into the inner Vec<u8> AS write() is called,
    // without buffering 2 MiB in memory!
    let mut enc = Encoder::with_options(
        Vec::new(),
        CompressOptions::new(Level::DEFAULT).with_checksum(true),
    );
    let block = b"std::io::Encoder incremental 128 KiB block flushing! ".repeat(3000); // ~159 KiB
    enc.write_all(&block).unwrap();
    let bytes_written_before_finish = enc.get_ref().len();
    assert!(
        bytes_written_before_finish > 20,
        "expected header + first 128 KiB compressed block flushed during write(), got {bytes_written_before_finish}"
    );
    let finished = enc.into_inner().unwrap();

    let mut decoded = Vec::new();
    let mut dec = Decoder::new(&finished[..]);
    dec.read_to_end(&mut decoded).unwrap();
    assert_eq!(decoded, block);
    let _ = dec.get_ref();
    let _ = dec.get_mut();
    let _ = dec.into_inner();
}

#[test]
fn dictionary_train_errors_and_rfc8878_header() {
    assert_eq!(Dictionary::train(&[], 1024), Err(TrainError::TooFewSamples));
    assert_eq!(
        Dictionary::train(&[b"only one sample"], 1024),
        Err(TrainError::TooFewSamples)
    );
    assert_eq!(
        Dictionary::train(&[b"", b""], 1024),
        Err(TrainError::EmptySamples)
    );
    assert_eq!(
        Dictionary::train(&[b"abc", b"def"], 1024),
        Err(TrainError::EmptySamples)
    );
    assert_eq!(
        Dictionary::train(&[b"eight_by", b"eight_by"], 128),
        Err(TrainError::SmallBuffer)
    );
}

#[test]
fn dictionary_train_small_record_compression_gain_and_streaming() {
    let samples: Vec<Vec<u8>> = (0..160u32)
        .map(|i| {
            format!(
                r#"{{"version":"2026.11","cluster":"prod-ap-southeast-2","service":"checkout-api","trace_id":"trc-{:06x}","http_status":200,"latency_us":{},"authenticated":true}}"#,
                i.wrapping_mul(0x9E37),
                250 + (i * 19) % 1500
            )
            .into_bytes()
        })
        .collect();
    let sample_refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();

    let max_dict_size = 4096;
    let dict_bytes = Dictionary::train(&sample_refs, max_dict_size).unwrap();
    assert!(dict_bytes.len() <= max_dict_size);
    assert!(dict_bytes.len() >= 256);

    let dict_bytes_2 = Dictionary::train(&sample_refs, max_dict_size).unwrap();
    assert_eq!(dict_bytes, dict_bytes_2);
    assert_eq!(
        u32::from_le_bytes(dict_bytes[0..4].try_into().unwrap()),
        0xEC30_A437
    );

    let dict = Dictionary::new(&dict_bytes).unwrap();
    let dict2 = Dictionary::from_samples(&sample_refs, max_dict_size).unwrap();
    assert_ne!(dict.id(), 0);
    assert_eq!(dict.id(), dict2.id());
    assert_ne!(dict.as_content(), b"");

    let unseen_record = br#"{"version":"2026.11","cluster":"prod-ap-southeast-2","service":"checkout-api","trace_id":"trc-fedcba","http_status":200,"latency_us":412,"authenticated":true}"#;
    let plain_frame = compress(unseen_record, Level::DEFAULT).unwrap();
    let dict_frame = compress_with_dict(unseen_record, Level::DEFAULT, &dict).unwrap();

    assert_eq!(frame_dict_id(&dict_frame), Ok(Some(dict.id())));
    assert_eq!(
        decompress_with_dict(&dict_frame, unseen_record.len(), &dict).unwrap(),
        unseen_record
    );
    // Missing dictionary fails, and wrong dictionary fails with DictionaryMismatch
    assert!(decompress(&dict_frame, unseen_record.len()).is_err());
    let wrong_dict = Dictionary::new(b"wrong raw dictionary content").unwrap();
    assert_eq!(
        decompress_with_dict(&dict_frame, unseen_record.len(), &wrong_dict)
            .unwrap_err()
            .kind(),
        DecompressErrorKind::DictionaryMismatch
    );
    assert!(
        dict_frame.len() * 2 < plain_frame.len(),
        "expected >2x improvement: dict_frame={} B vs plain_frame={} B (raw={} B)",
        dict_frame.len(),
        plain_frame.len(),
        unseen_record.len()
    );

    let mut reusable = Compressor::new();
    for lvl in [-3, 1, 3, 5, 7, 13, 17, 19] {
        let level = Level::new(lvl).unwrap();
        let opts = CompressOptions::new(level).with_checksum(true);
        let f = compress_with_dict_and_options(unseen_record, opts, &dict).unwrap();
        let f_reused = reusable
            .compress_with_dict_and_options(unseen_record, opts, &dict)
            .unwrap();
        assert_eq!(f, f_reused);

        let mut into_buf = vec![0u8; 512];
        let n = compress_into_with_dict(unseen_record, &mut into_buf, level, &dict).unwrap();
        assert_eq!(
            decompress_with_dict(&into_buf[..n], unseen_record.len(), &dict).unwrap(),
            unseen_record
        );
    }

    let mut s_enc = StreamCompressor::with_options_and_dictionary(
        CompressOptions::new(Level::DEFAULT).with_checksum(true),
        &dict,
    );
    let mut s_frame = Vec::new();
    s_enc.update(&unseen_record[..40], &mut s_frame).unwrap();
    s_enc.update(&unseen_record[40..], &mut s_frame).unwrap();
    s_enc.finish(&mut s_frame).unwrap();

    let mut s_dec = StreamDecompressor::with_dictionary(&dict);
    let mut s_out = Vec::new();
    for part in s_frame.chunks(11) {
        s_dec.decompress_chunk(part, &mut s_out).unwrap();
    }
    s_dec.finish().unwrap();
    assert_eq!(s_out, unseen_record);

    let mut io_enc = Encoder::with_dictionary(Vec::new(), Level::DEFAULT, &dict);
    io_enc.write_all(unseen_record).unwrap();
    let io_bytes = io_enc.finish().unwrap();
    let mut io_out = Vec::new();
    Decoder::with_dictionary(&io_bytes[..], dict)
        .read_to_end(&mut io_out)
        .unwrap();
    assert_eq!(io_out, unseen_record);
}
