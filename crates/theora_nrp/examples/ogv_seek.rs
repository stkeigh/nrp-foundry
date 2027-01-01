//! Opens an `.ogv` video with [`OgvReader`], reports its stream metadata,
//! duration, total frame count, and colour matrix, seeks to a target timestamp
//! or frame index, and converts the decoded picture to RGBA.
//!
//! Usage:
//!
//! ```text
//! cargo run --example ogv_seek -- [path/to/video.ogv] [seconds]
//! ```

use std::path::PathBuf;
use theora_nrp::{ColorMatrix, OgvReadError, OgvReader};

fn hash_rgba(bytes: &[u8]) -> u32 {
    let mut h = 2_166_136_261u32;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

fn run() -> Result<(), OgvReadError> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/moving.ogv"),
        PathBuf::from,
    );
    let target_seconds: Option<f64> = args.get(2).and_then(|s| s.parse().ok());

    let mut reader = OgvReader::open_filename(&path)?;
    let _ = reader.set_pplevel(2);

    let info = reader.info().clone();
    let matrix = ColorMatrix::for_info(&info);
    let (pic_w, pic_h) = reader.picture_dimensions();
    let total_frames = reader.total_frames()?;
    let duration = reader.duration_seconds()?;

    println!("File: {}", path.display());
    println!(
        "Stream: Theora {}.{}.{}, picture {}x{} (encoded {}x{}), {:.3} fps, {:?}",
        info.version_major,
        info.version_minor,
        info.version_subminor,
        pic_w,
        pic_h,
        info.frame_width,
        info.frame_height,
        if info.fps_denominator > 0 {
            f64::from(info.fps_numerator) / f64::from(info.fps_denominator)
        } else {
            0.0
        },
        info.pixel_fmt,
    );
    if let Some(vendor) = &reader.comment().vendor {
        println!("Vendor: {}", String::from_utf8_lossy(vendor));
    }
    println!("Duration: {duration:?} s ({total_frames:?} frames), colour matrix: {matrix:?}");

    let seek_secs = target_seconds.unwrap_or_else(|| duration.map_or(0.0, |d| d * 0.5));
    let reached = reader.seek_to_time(seek_secs)?;
    println!("Sought to {seek_secs:.3} s -> landed on frame {reached}");

    let stride = (pic_w as usize) * 4;
    let mut rgba = vec![0u8; stride * (pic_h as usize)];
    for step in 0..3 {
        let Some(frame) = reader.next_video_frame()? else {
            break;
        };
        frame.picture_rgba_with_matrix(&mut rgba, stride, matrix)?;
        println!(
            "  +{step}: frame {} (end {:.3} s, dup={}) -> RGBA FNV-1a {:08x}",
            frame.frame,
            frame.time,
            frame.duplicate,
            hash_rgba(&rgba),
        );
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
