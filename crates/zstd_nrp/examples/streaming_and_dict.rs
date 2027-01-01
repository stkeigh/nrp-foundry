//! End-to-end showcase of bounded-window streaming (`StreamCompressor` / `StreamDecompressor`
//! and `std::io::{Encoder, Decoder}`) and pure-Rust RFC 8878 dictionary training
//! (`Dictionary::train` / `Dictionary::from_samples` + `compress_with_dict`).
//!
//! ```sh
//! cargo run --release --example streaming_and_dict
//! ```

use std::io::{Read, Write};

use zstd_nrp::io::{Decoder, Encoder};
use zstd_nrp::stream::{StreamCompressor, StreamDecompressor};
use zstd_nrp::{
    CompressOptions, Dictionary, Level, compress, compress_with_dict, decompress_with_dict,
};

fn main() {
    // 1. Bounded-window incremental streaming (available in #![no_std] + alloc)
    let mut stream_enc =
        StreamCompressor::with_options(CompressOptions::new(Level::DEFAULT).with_checksum(true))
            .with_max_window_log(18); // 256 KiB sliding window

    let mut wire_bytes = Vec::new();
    let mut total_raw = 0usize;
    for seq in 0..4_000u32 {
        let event = format!(
            "{{\"seq\":{seq},\"service\":\"edge-gateway\",\"status\":200,\"region\":\"ap-southeast-2\"}}\n"
        );
        total_raw += event.len();
        stream_enc
            .update(event.as_bytes(), &mut wire_bytes)
            .expect("incremental block compression");
    }
    stream_enc
        .finish(&mut wire_bytes)
        .expect("finalize zstd frame");

    let mut stream_dec = StreamDecompressor::new();
    let mut chunk_out = Vec::new();
    let mut decoded_total = 0usize;
    for packet in wire_bytes.chunks(512) {
        chunk_out.clear();
        decoded_total += stream_dec
            .decompress_chunk(packet, &mut chunk_out)
            .expect("incremental block decompression");
    }
    stream_dec.finish().expect("clean end of frame");
    assert_eq!(decoded_total, total_raw);
    println!(
        "[no_std stream] {total_raw} B -> {} B ({:.1}% of original)",
        wire_bytes.len(),
        100.0 * wire_bytes.len() as f64 / total_raw as f64
    );

    // 2. std::io::{Encoder, Decoder} streaming with mid-stream block flushes
    let mut encoder = Encoder::with_options(
        Vec::new(),
        CompressOptions::new(Level::new(6).unwrap()).with_checksum(true),
    );
    for batch in 0..8u32 {
        let block = format!("batch={batch}; status=healthy; metrics=[10,20,30,40,50]\n").repeat(60);
        encoder.write_all(block.as_bytes()).unwrap();
        if batch == 3 {
            encoder.flush().unwrap(); // emits a live non-final block immediately
        }
    }
    let io_frame = encoder.finish().unwrap();
    let mut decoded_io = String::new();
    Decoder::new(&io_frame[..])
        .read_to_string(&mut decoded_io)
        .unwrap();
    assert!(decoded_io.starts_with("batch=0;"));
    println!(
        "[std::io]       decoded {} B from {} B frame",
        decoded_io.len(),
        io_frame.len()
    );

    // 3. Pure-Rust Zstandard dictionary training (`Dictionary::train`) for small JSON records
    let training_corpus: Vec<Vec<u8>> = (0..200u32)
        .map(|id| {
            format!(
                "{{\"schema\":\"v2.telemetry\",\"tenant\":\"acme-prod\",\"host\":\"node-{}\",\
                 \"cpu_pct\":{},\"mem_mb\":{},\"ok\":true}}",
                id % 16,
                15 + (id * 7) % 80,
                1024 + (id * 31) % 4096
            )
            .into_bytes()
        })
        .collect();
    let sample_refs: Vec<&[u8]> = training_corpus.iter().map(Vec::as_slice).collect();

    let dict_bytes = Dictionary::train(&sample_refs, 8 * 1024).expect("train RFC 8878 dictionary");
    let dict = Dictionary::new(&dict_bytes).expect("parse trained dictionary");
    assert_ne!(dict.id(), 0);

    let probe = br#"{"schema":"v2.telemetry","tenant":"acme-prod","host":"node-7","cpu_pct":42,"mem_mb":2048,"ok":true}"#;
    let plain_frame = compress(probe, Level::DEFAULT).unwrap();
    let dict_frame = compress_with_dict(probe, Level::DEFAULT, &dict).unwrap();
    let roundtrip = decompress_with_dict(&dict_frame, probe.len(), &dict).unwrap();
    assert_eq!(roundtrip, probe);

    println!(
        "[dict::train]   dict={} B (id=0x{:08x}) | {} B record -> {} B plain vs {} B with dict",
        dict_bytes.len(),
        dict.id(),
        probe.len(),
        plain_frame.len(),
        dict_frame.len()
    );
}
