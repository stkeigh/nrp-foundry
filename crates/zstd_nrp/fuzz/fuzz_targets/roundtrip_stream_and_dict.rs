//! Fuzz target verifying lossless roundtrip invariants across levels, bounded-window
//! streaming, and trained RFC 8878 dictionaries.

#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use zstd_nrp::{
    CompressOptions, DecompressOptions, Dictionary, Level, StreamCompressor, StreamDecompressor,
    compress_with_dict, decompress_with_dict, decompress_with_options,
};

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let level_raw = i32::from(data[0] as i8).clamp(-10, 19);
    let chunk_size = usize::from(data[1]).max(1);
    let payload = &data[2..];
    let level = Level::new_clamped(level_raw);

    // 1. Bounded-window StreamCompressor -> StreamDecompressor & strict one-shot decompress
    let opts = CompressOptions::new(level).with_checksum(true);
    let mut enc = StreamCompressor::with_options(opts).with_max_window_log(17);
    let mut compressed = Vec::new();
    for part in payload.chunks(chunk_size) {
        enc.update(part, &mut compressed).unwrap();
    }
    enc.finish(&mut compressed).unwrap();

    let one_shot = decompress_with_options(&compressed, payload.len(), DecompressOptions::strict())
        .expect("stream-compressed frame must decode strictly");
    assert_eq!(one_shot, payload);

    let mut dec = StreamDecompressor::new();
    let mut streamed = Vec::new();
    for part in compressed.chunks(chunk_size) {
        dec.decompress_chunk(part, &mut streamed).unwrap();
    }
    dec.finish().unwrap();
    assert_eq!(streamed, payload);

    // 2. Dictionary training + dictionary compression roundtrip
    if payload.len() >= 64 {
        let quarter = payload.len() / 4;
        let samples = [
            &payload[..quarter],
            &payload[quarter..2 * quarter],
            &payload[2 * quarter..3 * quarter],
            &payload[3 * quarter..],
        ];
        if let Ok(dict) = Dictionary::from_samples(&samples, 512) {
            let dict_frame = compress_with_dict(payload, level, &dict).unwrap();
            let restored = decompress_with_dict(&dict_frame, payload.len(), &dict).unwrap();
            assert_eq!(restored, payload);
        }
    }
});
