#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use std::io::Cursor;
use theora_nrp::{ColorMatrix, OgvDecoder, OgvEvent, OgvReader};

const MAX_FUZZ_PIXELS: u64 = 256 * 256;

fuzz_target!(|data: &[u8]| {
    // 1. Streaming push-based OgvDecoder with a bounded pixel budget.
    let mut ogv = OgvDecoder::with_max_pixels(MAX_FUZZ_PIXELS);
    let pp = data.first().map_or(0, |b| i32::from(b % 8));
    let _ = ogv.set_pplevel(pp);
    for chunk in data.chunks(512) {
        if ogv.write(chunk) != 0 {
            break;
        }
        let mut decoded = 0usize;
        while let Ok(Some(ev)) = ogv.next_event() {
            if let OgvEvent::VideoFrame { .. } = ev {
                let (w, h) = ogv.picture_dimensions().unwrap_or((0, 0));
                let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
                let matrix = ogv
                    .info()
                    .map_or(ColorMatrix::Bt601Studio, ColorMatrix::for_info);
                let _ = ogv.picture_rgba_with_matrix(&mut rgba, (w as usize) * 4, matrix);
                decoded += 1;
                if decoded >= 8 {
                    break;
                }
            }
        }
    }
    ogv.mark_eof();
    let _ = ogv.next_event();

    // 2. Pull-based OgvReader + duration/seek probes over Cursor<&[u8]>.
    if let Ok(mut reader) = OgvReader::open_with_max_pixels(Cursor::new(data), MAX_FUZZ_PIXELS) {
        let _ = reader.total_frames();
        let _ = reader.duration_seconds();
        let matrix = reader.color_matrix();
        let (w, h) = reader.picture_dimensions();
        let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];

        for _ in 0..4 {
            match reader.next_video_frame() {
                Ok(Some(frame)) => {
                    let _ = frame.picture_rgba_with_matrix(&mut rgba, (w as usize) * 4, matrix);
                }
                Ok(None) | Err(_) => break,
            }
        }

        let target = data.get(1).map_or(0, |&b| u64::from(b % 16));
        let _ = reader.seek_to_frame(target);
        if let Ok(Some(frame)) = reader.next_video_frame() {
            let _ = frame.picture_rgba_with_matrix(&mut rgba, (w as usize) * 4, matrix);
        }
    }
});
