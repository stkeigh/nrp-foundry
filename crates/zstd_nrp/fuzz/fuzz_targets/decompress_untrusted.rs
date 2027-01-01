//! Fuzz target exercising untrusted Zstandard frame, stream, and dictionary decoding.

#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use zstd_nrp::{
    DecompressOptions, Dictionary, StreamDecompressor, decompress, decompress_with_dict,
    decompress_with_options, decompressed_size, frame_dict_id,
};

fuzz_target!(|data: &[u8]| {
    let _ = decompressed_size(data);
    let _ = frame_dict_id(data);
    let _ = decompress(data, 64 * 1024);
    let _ = decompress_with_options(data, 64 * 1024, DecompressOptions::strict());
    let _ = decompress_with_options(
        data,
        64 * 1024,
        DecompressOptions::strict().with_multi_frame(true),
    );

    let mut stream_dec = StreamDecompressor::with_options(
        DecompressOptions::strict()
            .with_multi_frame(true)
            .with_max_window_log(20),
    );
    let mut out = Vec::new();
    let mut ok = true;
    for chunk in data.chunks(37) {
        if stream_dec.decompress_chunk(chunk, &mut out).is_err() || out.len() > 256 * 1024 {
            ok = false;
            break;
        }
    }
    if ok {
        let _ = stream_dec.finish();
    }

    if data.len() >= 32 {
        let mid = data.len() / 2;
        if let Ok(dict) = Dictionary::new(&data[..mid]) {
            let _ = decompress_with_dict(&data[mid..], 64 * 1024, &dict);
        }
    }
});
