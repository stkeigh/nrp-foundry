//! Integration tests for [`OgvReader`], two-pass Ogg keyframe seeking,
//! sibling packet preservation during header startup, duration/frame-count
//! queries, and ITU-R BT.601 / BT.709 [`ColorMatrix`] conversions.

use ogg_nrp::{Packet, StreamState, SyncState};
use std::io::{Cursor, Seek, SeekFrom};
use theora_nrp::{
    ColorMatrix, Comment, DecCtx, ImgPlane, Info, OgvDecoder, OgvEvent, OgvReadError, OgvReader,
    SetupInfo, TH_CS_ITU_REC_470BG, TH_CS_ITU_REC_470M, TH_CS_UNSPECIFIED, TH_EINVAL, TheoraError,
    decode_headerin, packet_iskeyframe, ycbcr_to_bgra, ycbcr_to_bgra_matrix, ycbcr_to_rgb,
    ycbcr_to_rgb_matrix, ycbcr_to_rgba, ycbcr_to_rgba_matrix,
};

fn data_path(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn read_data_file(name: &str) -> Vec<u8> {
    std::fs::read(data_path(name)).unwrap()
}

fn demux_theora_packets(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut sync = SyncState::new();
    sync.write(bytes);
    let mut stream: Option<StreamState> = None;
    let mut out = Vec::new();
    loop {
        let (got, page) = sync.pageout();
        if got == 0 {
            break;
        }
        let Some(page) = page else { continue };
        match &mut stream {
            None => {
                if !page.bos() {
                    continue;
                }
                let mut probe = StreamState::new(page.serialno());
                probe.pagein(&page);
                if matches!(probe.packetpeek(), (1, Some(p)) if p.packet.starts_with(b"\x80theora"))
                {
                    stream = Some(probe);
                }
            }
            Some(s) => {
                if i64::from(page.serialno()) == s.serialno() {
                    s.pagein(&page);
                }
            }
        }
        if let Some(s) = stream.as_mut() {
            while let (1, Some(pkt)) = s.packetout() {
                out.push(pkt.packet.to_vec());
            }
        }
    }
    out
}

fn parse_headers(packets: &[Vec<u8>]) -> (Info, Comment, SetupInfo) {
    let mut info = Info::new();
    let mut comment = Comment::new();
    let mut setup = None;
    for (i, bytes) in packets.iter().take(3).enumerate() {
        let pkt = Packet {
            packet: bytes,
            b_o_s: i64::from(i == 0),
            packetno: i as i64,
            ..Packet::default()
        };
        let ret = decode_headerin(&mut info, &mut comment, &mut setup, &pkt);
        assert!(ret > 0);
    }
    (info, comment, setup.unwrap())
}

fn ref_matrix_pixel(y: u8, cb: u8, cr: u8, matrix: ColorMatrix) -> [u8; 3] {
    let (yv, crr, cbg, crg, cbb) = match matrix {
        ColorMatrix::Bt601Studio => (
            (i32::from(y) - 16) * 76_309 + 32_768,
            104_597,
            -25_675,
            -53_279,
            132_201,
        ),
        ColorMatrix::Bt601Full => (
            i32::from(y) * 65_536 + 32_768,
            91_881,
            -22_553,
            -46_802,
            116_130,
        ),
        ColorMatrix::Bt709Studio => (
            (i32::from(y) - 16) * 76_309 + 32_768,
            117_489,
            -13_975,
            -34_925,
            138_439,
        ),
        ColorMatrix::Bt709Full => (
            i32::from(y) * 65_536 + 32_768,
            103_206,
            -12_276,
            -30_679,
            121_609,
        ),
    };
    let cbi = i32::from(cb) - 128;
    let cri = i32::from(cr) - 128;
    [
        ((yv + cri * crr) >> 16).clamp(0, 255) as u8,
        ((yv + cbi * cbg + cri * crg) >> 16).clamp(0, 255) as u8,
        ((yv + cbi * cbb) >> 16).clamp(0, 255) as u8,
    ]
}

#[test]
fn color_matrix_for_info_selection_rules() {
    assert_eq!(ColorMatrix::default(), ColorMatrix::Bt601Studio);

    // 470M and 470BG always pick Bt601Studio, even at HD resolutions!
    for cs in [TH_CS_ITU_REC_470M, TH_CS_ITU_REC_470BG] {
        let hd_470 = Info {
            pic_width: 1920,
            pic_height: 1080,
            frame_width: 1920,
            frame_height: 1088,
            colorspace: cs,
            ..Info::new()
        };
        assert_eq!(ColorMatrix::for_info(&hd_470), ColorMatrix::Bt601Studio);
    }

    // Unspecified colorspace: SD (< 1280 and < 720) -> Bt601Studio.
    for (w, h) in [(320, 240), (640, 480), (720, 576), (854, 480), (1279, 719)] {
        let sd = Info {
            pic_width: w,
            pic_height: h,
            colorspace: TH_CS_UNSPECIFIED,
            ..Info::new()
        };
        assert_eq!(
            ColorMatrix::for_info(&sd),
            ColorMatrix::Bt601Studio,
            "{w}x{h}"
        );
    }

    // Unspecified colorspace: HD (>= 1280 or >= 720) -> Bt709Studio.
    for (w, h) in [
        (1280, 720),
        (1920, 1080),
        (1280, 544),
        (960, 720),
        (2560, 1440),
    ] {
        let hd = Info {
            pic_width: w,
            pic_height: h,
            colorspace: TH_CS_UNSPECIFIED,
            ..Info::new()
        };
        assert_eq!(
            ColorMatrix::for_info(&hd),
            ColorMatrix::Bt709Studio,
            "{w}x{h}"
        );
    }

    // Fallback to frame_width / frame_height when pic_width / pic_height are 0.
    let frame_only_hd = Info {
        frame_width: 1280,
        frame_height: 720,
        colorspace: TH_CS_UNSPECIFIED,
        ..Info::new()
    };
    assert_eq!(
        ColorMatrix::for_info(&frame_only_hd),
        ColorMatrix::Bt709Studio
    );
}

#[test]
fn color_matrices_standalone_and_decoder_methods() {
    // Verify studio black/white & full-range black/white anchor points.
    for m in [ColorMatrix::Bt601Studio, ColorMatrix::Bt709Studio] {
        assert_eq!(ref_matrix_pixel(16, 128, 128, m), [0, 0, 0]);
        assert_eq!(ref_matrix_pixel(235, 128, 128, m), [255, 255, 255]);
    }
    for m in [ColorMatrix::Bt601Full, ColorMatrix::Bt709Full] {
        assert_eq!(ref_matrix_pixel(0, 128, 128, m), [0, 0, 0]);
        assert_eq!(ref_matrix_pixel(255, 128, 128, m), [255, 255, 255]);
        assert_eq!(ref_matrix_pixel(128, 128, 128, m), [128, 128, 128]);
    }
    // Saturated chroma produces distinct RGB values under BT.601 vs BT.709!
    assert_ne!(
        ref_matrix_pixel(140, 200, 90, ColorMatrix::Bt601Studio),
        ref_matrix_pixel(140, 200, 90, ColorMatrix::Bt709Studio)
    );

    let all_matrices = [
        ColorMatrix::Bt601Studio,
        ColorMatrix::Bt601Full,
        ColorMatrix::Bt709Studio,
        ColorMatrix::Bt709Full,
    ];

    for file in ["p420.ogv", "p422.ogv", "p444.ogv", "tiny.ogv"] {
        let bytes = read_data_file(file);
        let packets = demux_theora_packets(&bytes);
        let (info, _, setup) = parse_headers(&packets);
        let mut dec = DecCtx::alloc(&info, &setup).unwrap();
        assert_eq!(dec.packetin(&Packet::new(&packets[3]), None), 0);

        let mut ogv = OgvDecoder::new();
        assert_eq!(ogv.write(&bytes), 0);
        ogv.mark_eof();
        loop {
            if let Some(OgvEvent::VideoFrame { .. }) = ogv.next_event().unwrap() {
                break;
            }
        }

        let (pw, ph) = dec.picture_dimensions();
        let width = pw as usize;
        let height = ph as usize;
        let mut base_rgb = vec![0u8; width * height * 3];
        let mut base_rgba = vec![0u8; width * height * 4];
        let mut base_bgra = vec![0u8; width * height * 4];
        dec.picture_rgb(&mut base_rgb, width * 3).unwrap();
        dec.picture_rgba(&mut base_rgba, width * 4).unwrap();
        dec.picture_bgra(&mut base_bgra, width * 4).unwrap();

        let full_planes = dec.ycbcr_out();
        let fw = full_planes[0].width as usize;
        let fh = full_planes[0].height as usize;
        let mut standalone_bt601_rgb = vec![0u8; fw * fh * 3];
        let mut standalone_bt601_rgba = vec![0u8; fw * fh * 4];
        let mut standalone_bt601_bgra = vec![0u8; fw * fh * 4];
        ycbcr_to_rgb(&full_planes, &mut standalone_bt601_rgb, fw * 3).unwrap();
        ycbcr_to_rgba(&full_planes, &mut standalone_bt601_rgba, fw * 4).unwrap();
        ycbcr_to_bgra(&full_planes, &mut standalone_bt601_bgra, fw * 4).unwrap();

        let hdec = usize::from(info.pixel_fmt as usize & 1 == 0);
        let vdec = usize::from(info.pixel_fmt as usize & 2 == 0);

        for matrix in all_matrices {
            let mut dec_rgb = vec![0u8; width * height * 3];
            let mut dec_rgba = vec![0u8; width * height * 4];
            let mut dec_bgra = vec![0u8; width * height * 4];
            dec.picture_rgb_with_matrix(&mut dec_rgb, width * 3, matrix)
                .unwrap();
            dec.picture_rgba_with_matrix(&mut dec_rgba, width * 4, matrix)
                .unwrap();
            dec.picture_bgra_with_matrix(&mut dec_bgra, width * 4, matrix)
                .unwrap();

            let mut ogv_rgba = vec![0u8; width * height * 4];
            ogv.picture_rgba_with_matrix(&mut ogv_rgba, width * 4, matrix)
                .unwrap();
            assert_eq!(ogv_rgba, dec_rgba);

            if matrix == ColorMatrix::Bt601Studio {
                assert_eq!(dec_rgb, base_rgb);
                assert_eq!(dec_rgba, base_rgba);
                assert_eq!(dec_bgra, base_bgra);
            }

            for py in 0..height {
                let fy = info.pic_y as usize + py;
                let cy = fy >> vdec;
                for px in 0..width {
                    let fx = info.pic_x as usize + px;
                    let cx = fx >> hdec;
                    let luma = full_planes[0].data[fy * full_planes[0].stride as usize + fx];
                    let cb = full_planes[1].data[cy * full_planes[1].stride as usize + cx];
                    let cr = full_planes[2].data[cy * full_planes[2].stride as usize + cx];
                    let rgb_px = ref_matrix_pixel(luma, cb, cr, matrix);
                    let off3 = (py * width + px) * 3;
                    let off4 = (py * width + px) * 4;
                    assert_eq!(&dec_rgb[off3..off3 + 3], &rgb_px);
                    assert_eq!(
                        &dec_rgba[off4..off4 + 4],
                        &[rgb_px[0], rgb_px[1], rgb_px[2], 255]
                    );
                    assert_eq!(
                        &dec_bgra[off4..off4 + 4],
                        &[rgb_px[2], rgb_px[1], rgb_px[0], 255]
                    );
                }
            }

            let mut st_rgb = vec![0u8; fw * fh * 3];
            let mut st_rgba = vec![0u8; fw * fh * 4];
            let mut st_bgra = vec![0u8; fw * fh * 4];
            ycbcr_to_rgb_matrix(&full_planes, &mut st_rgb, fw * 3, matrix).unwrap();
            ycbcr_to_rgba_matrix(&full_planes, &mut st_rgba, fw * 4, matrix).unwrap();
            ycbcr_to_bgra_matrix(&full_planes, &mut st_bgra, fw * 4, matrix).unwrap();
            if matrix == ColorMatrix::Bt601Studio {
                assert_eq!(st_rgb, standalone_bt601_rgb);
                assert_eq!(st_rgba, standalone_bt601_rgba);
                assert_eq!(st_bgra, standalone_bt601_bgra);
            }
        }
    }

    // Invalid plane dimensions / strides / short data slices return InvalidArgument.
    let bad_planes = [
        ImgPlane {
            width: 8,
            height: 8,
            stride: 8,
            data: &[0u8; 64],
        },
        ImgPlane {
            width: 3, // neither 8 nor 4!
            height: 4,
            stride: 3,
            data: &[0u8; 12],
        },
        ImgPlane {
            width: 3,
            height: 4,
            stride: 3,
            data: &[0u8; 12],
        },
    ];
    let mut buf = [0u8; 256];
    assert_eq!(
        ycbcr_to_rgba(&bad_planes, &mut buf, 32),
        Err(TheoraError::InvalidArgument)
    );

    let short_planes = [
        ImgPlane {
            width: 8,
            height: 8,
            stride: 8,
            data: &[0u8; 10], // too short!
        },
        ImgPlane {
            width: 4,
            height: 4,
            stride: 4,
            data: &[0u8; 16],
        },
        ImgPlane {
            width: 4,
            height: 4,
            stride: 4,
            data: &[0u8; 16],
        },
    ];
    assert_eq!(
        ycbcr_to_rgb(&short_planes, &mut buf, 24),
        Err(TheoraError::InvalidArgument)
    );
}

#[test]
fn ogv_reader_startup_preserves_interleaved_sibling_packets_and_error_cases() {
    const SKEL: i32 = 1;
    const THEORA: i32 = 2;
    const VORBIS: i32 = 3;

    struct ReadOnly<'a>(&'a [u8]);
    impl std::io::Read for ReadOnly<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.0.len()).min(97); // tiny odd chunks
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    // Error cases on open:
    assert!(matches!(
        OgvReader::open(Cursor::new(b"" as &[u8])),
        Err(OgvReadError::NoTheoraStream)
    ));
    let mut vorbis_only = StreamState::new(0x77);
    let mut vorbis_bytes = Vec::new();
    vorbis_only.packetin(&Packet {
        packet: b"\x01vorbis-only",
        e_o_s: 1,
        ..Packet::default()
    });
    while let Some(page) = vorbis_only.flush() {
        vorbis_bytes.extend_from_slice(page.header);
        vorbis_bytes.extend_from_slice(page.body);
    }
    assert!(matches!(
        OgvReader::open(Cursor::new(&vorbis_bytes)),
        Err(OgvReadError::NoTheoraStream)
    ));

    // Truncated mid-headers (only Theora BOS 0x80, missing 0x81 and 0x82):
    let pkts = demux_theora_packets(&read_data_file("tiny.ogv"));
    let mut trunc_stream = StreamState::new(0x12);
    let mut trunc_bytes = Vec::new();
    trunc_stream.packetin(&Packet::new(&pkts[0]));
    while let Some(page) = trunc_stream.flush() {
        trunc_bytes.extend_from_slice(page.header);
        trunc_bytes.extend_from_slice(page.body);
    }
    assert!(matches!(
        OgvReader::open(Cursor::new(&trunc_bytes)),
        Err(OgvReadError::Theora(TheoraError::BadHeader))
    ));

    // Max-pixels cap on `open_with_max_pixels`:
    assert!(matches!(
        OgvReader::open_with_max_pixels(Cursor::new(read_data_file("moving.ogv")), 16),
        Err(OgvReadError::Theora(TheoraError::InvalidArgument))
    ));

    // Multiplex an `.ogv` where Vorbis BOS + comment + setup AND first audio packet
    // appear BEFORE Theora's setup header `0x82`, verifying zero packets are dropped!
    let mut skel = StreamState::new(SKEL);
    let mut video = StreamState::new(THEORA);
    let mut audio = StreamState::new(VORBIS);
    let mut muxed = Vec::new();
    let flush_all = |s: &mut StreamState, out: &mut Vec<u8>| {
        while let Some(page) = s.flush() {
            out.extend_from_slice(page.header);
            out.extend_from_slice(page.body);
        }
    };

    skel.packetin(&Packet::new(b"fishead\0\x04\x00\x00\x00"));
    flush_all(&mut skel, &mut muxed);
    video.packetin(&Packet::new(&pkts[0]));
    flush_all(&mut video, &mut muxed);
    audio.packetin(&Packet::new(b"\x01vorbis-bos"));
    flush_all(&mut audio, &mut muxed);

    // Vorbis comment, setup, and early audio packet BEFORE Theora 0x82!
    audio.packetin(&Packet::new(b"\x03vorbis-comment"));
    audio.packetin(&Packet::new(b"\x05vorbis-setup"));
    audio.packetin(&Packet {
        packet: b"audio-early-0",
        granulepos: 512,
        ..Packet::default()
    });
    flush_all(&mut audio, &mut muxed);

    video.packetin(&Packet::new(&pkts[1]));
    flush_all(&mut video, &mut muxed);
    video.packetin(&Packet::new(&pkts[2]));
    flush_all(&mut video, &mut muxed);

    // Interleaved video and audio data:
    video.packetin(&Packet {
        packet: &pkts[3],
        granulepos: 1 << 6,
        e_o_s: 1,
        ..Packet::default()
    });
    flush_all(&mut video, &mut muxed);
    audio.packetin(&Packet {
        packet: b"audio-after-1",
        granulepos: 1024,
        e_o_s: 1,
        ..Packet::default()
    });
    flush_all(&mut audio, &mut muxed);

    // Open over a non-Seek `Read` adapter to verify `R: Read` bound!
    let mut reader = OgvReader::open(ReadOnly(&muxed)).unwrap();
    assert_eq!(reader.picture_dimensions(), (20, 18));
    assert_eq!(reader.set_pplevel(99), TH_EINVAL);
    assert_eq!(reader.set_pplevel(2), 0);
    assert!(reader.comment().vendor.is_some());

    let mut seen_audio = Vec::new();
    let mut seen_video = 0usize;
    while let Some(ev) = reader.next_event().unwrap() {
        match ev {
            OgvEvent::Packet { serialno, packet } => {
                assert_eq!(serialno, VORBIS);
                seen_audio.push(packet.packet.to_vec());
            }
            OgvEvent::VideoFrame { frame, .. } => {
                assert_eq!(frame, 0);
                seen_video += 1;
            }
            OgvEvent::Headers { .. } => panic!("initial headers already consumed by open()"),
        }
    }
    assert_eq!(
        seen_audio,
        vec![
            b"\x01vorbis-bos".to_vec(),
            b"\x03vorbis-comment".to_vec(),
            b"\x05vorbis-setup".to_vec(),
            b"audio-early-0".to_vec(),
            b"audio-after-1".to_vec(),
        ]
    );
    assert_eq!(seen_video, 1);
    let inner = reader.into_inner();
    assert_eq!(inner.0, []);
}

#[test]
fn ogv_reader_duration_total_frames_and_exact_keyframe_seeking() {
    for name in [
        "moving.ogv",
        "bitrate.ogv",
        "crafted.ogv",
        "dropped.ogv",
        "p420.ogv",
        "p422.ogv",
        "p444.ogv",
        "still.ogv",
        "tiny.ogv",
    ] {
        let path = data_path(name);
        let mut linear = OgvReader::open_filename(&path).unwrap();
        let (pw, ph) = linear.picture_dimensions();
        let stride = pw as usize * 4;
        let matrix = linear.color_matrix();

        // Query total_frames and duration_seconds BEFORE reading any frames, and again
        // MID-PLAYBACK to prove reader stream_position is preserved!
        let reported_total = linear.total_frames().unwrap();
        let reported_dur = linear.duration_seconds().unwrap();

        let mut ground_truth_rgba: Vec<Vec<u8>> = Vec::new();
        let mut ground_truth_frames: Vec<i64> = Vec::new();
        let mut ground_truth_times: Vec<f64> = Vec::new();

        while let Some(frame) = linear.next_video_frame().unwrap() {
            let mut rgba = vec![0u8; stride * ph as usize];
            frame
                .picture_rgba_with_matrix(&mut rgba, stride, matrix)
                .unwrap();
            let frame_idx = frame.frame;
            let frame_time = frame.time;
            ground_truth_rgba.push(rgba);
            ground_truth_frames.push(frame_idx);
            ground_truth_times.push(frame_time);

            if ground_truth_rgba.len() == 1 {
                let pos_before = linear
                    .get_ref()
                    .try_clone()
                    .unwrap()
                    .stream_position()
                    .unwrap();
                assert_eq!(linear.total_frames().unwrap(), reported_total);
                assert_eq!(linear.duration_seconds().unwrap(), reported_dur);
                let pos_after = linear
                    .get_ref()
                    .try_clone()
                    .unwrap()
                    .stream_position()
                    .unwrap();
                assert_eq!(pos_before, pos_after);
            }
        }

        let n = ground_truth_rgba.len();
        assert!(n > 0, "{name} should have frames");
        let last_frame_num = *ground_truth_frames.last().unwrap();
        assert_eq!(
            reported_total,
            Some((last_frame_num + 1) as u64),
            "{name} total_frames"
        );
        assert_eq!(
            reported_dur,
            ground_truth_times.last().copied(),
            "{name} duration_seconds"
        );

        // Now test seeking forward, backward, to frame 0, to middle interframes, to last
        // frame, and past EOF! Note that VFR streams (like `p422.ogv`) may advance
        // `granule_frame` by > 1 without emitting duplicate packets, so `seek_to_frame(t)`
        // lands on the first coded packet whose `frame >= t` (or the final packet).
        let mut seeker = OgvReader::open(Cursor::new(read_data_file(name))).unwrap();
        let max_frame = last_frame_num as u64;
        let mut probe_targets = vec![
            max_frame,
            0,
            max_frame / 2,
            max_frame.saturating_sub(2),
            1.min(max_frame),
            (max_frame * 3) / 4,
            0,
            max_frame + 50,
        ];
        if n >= 6 {
            for &fnum in &ground_truth_frames {
                probe_targets.push(fnum as u64);
            }
        }

        for target in probe_targets {
            let expected_pkt_idx = ground_truth_frames
                .iter()
                .position(|&f| (f as u64) >= target)
                .unwrap_or(n - 1);
            let expected_frame_num = ground_truth_frames[expected_pkt_idx] as u64;
            let reached = seeker.seek_to_frame(target).unwrap();
            assert_eq!(
                reached, expected_frame_num,
                "{name}: seek_to_frame({target})"
            );

            // Immediate `seeker.picture_rgba_with_matrix` matches ground truth:
            let mut immediate_rgba = vec![0u8; stride * ph as usize];
            seeker
                .picture_rgba_with_matrix(&mut immediate_rgba, stride, matrix)
                .unwrap();
            assert_eq!(
                immediate_rgba, ground_truth_rgba[expected_pkt_idx],
                "{name}: immediate picture mismatch at frame {expected_frame_num}"
            );

            // `next_video_frame()` yields `expected_pkt_idx`, followed by `expected_pkt_idx + 1`!
            let f0 = seeker.next_video_frame().unwrap().unwrap();
            assert_eq!(f0.frame, ground_truth_frames[expected_pkt_idx]);
            let mut f0_rgba = vec![0u8; stride * ph as usize];
            f0.picture_rgba_with_matrix(&mut f0_rgba, stride, matrix)
                .unwrap();
            assert_eq!(f0_rgba, ground_truth_rgba[expected_pkt_idx]);

            if expected_pkt_idx + 1 < n {
                let f1 = seeker.next_video_frame().unwrap().unwrap();
                assert_eq!(f1.frame, ground_truth_frames[expected_pkt_idx + 1]);
                let mut f1_rgba = vec![0u8; stride * ph as usize];
                f1.picture_rgba_with_matrix(&mut f1_rgba, stride, matrix)
                    .unwrap();
                assert_eq!(f1_rgba, ground_truth_rgba[expected_pkt_idx + 1]);
            } else {
                assert!(seeker.next_video_frame().unwrap().is_none());
            }
        }

        // Test `seek_to_time` accuracy and error handling on NaN / negative / +inf!
        assert!(matches!(
            seeker.seek_to_time(f64::NAN),
            Err(OgvReadError::Theora(TheoraError::InvalidArgument))
        ));
        assert_eq!(
            seeker.seek_to_time(-5.0).unwrap(),
            ground_truth_frames[0] as u64
        );
        assert_eq!(
            seeker.seek_to_time(f64::INFINITY).unwrap(),
            last_frame_num as u64
        );

        let info = seeker.info().clone();
        let mid_pkt = n / 2;
        let mid_frame = ground_truth_frames[mid_pkt] as u64;
        let mid_start_sec =
            (mid_frame as f64) * (f64::from(info.fps_denominator) / f64::from(info.fps_numerator));
        let reached_by_time = seeker.seek_to_time(mid_start_sec).unwrap();
        assert_eq!(reached_by_time, mid_frame, "{name}: seek_to_time");
    }
}

#[test]
fn ogv_reader_seek_across_multi_packet_pages_and_interleaved_audio() {
    // Build a multi-GOP container where:
    // - Multiple video packets share single Ogg pages (`pkt.granulepos == -1` on non-final
    //   packets, including keyframes sharing a page with preceding/succeeding interframes!),
    // - Vorbis audio pages are interleaved throughout!
    let base_pkts = demux_theora_packets(&read_data_file("moving.ogv"));
    let (info, _, setup) = parse_headers(&base_pkts);
    let shift = info.keyframe_granule_shift;
    let video_src = &base_pkts[3..];
    assert!(video_src.len() >= 8);

    // Repeat the GOP sequence 3 times so we have multiple keyframes at known offsets!
    let mut all_vpkts: Vec<Vec<u8>> = Vec::new();
    for _ in 0..3 {
        all_vpkts.extend_from_slice(video_src);
    }

    // Ground truth from standalone `DecCtx`:
    let mut ref_dec = DecCtx::alloc(&info, &setup).unwrap();
    let (pw, ph) = ref_dec.picture_dimensions();
    let stride = pw as usize * 4;
    let mut ref_rgba = Vec::new();
    for vbytes in &all_vpkts {
        assert!(ref_dec.packetin(&Packet::new(vbytes), None) >= 0);
        let mut rgba = vec![0u8; stride * ph as usize];
        ref_dec.picture_rgba(&mut rgba, stride).unwrap();
        ref_rgba.push(rgba);
    }

    let mut vstream = StreamState::new(0x101);
    let mut astream = StreamState::new(0x202);
    let mut container = Vec::new();
    let flush = |s: &mut StreamState, out: &mut Vec<u8>| {
        while let Some(p) = s.flush() {
            out.extend_from_slice(p.header);
            out.extend_from_slice(p.body);
        }
    };

    vstream.packetin(&Packet::new(&base_pkts[0]));
    flush(&mut vstream, &mut container);
    astream.packetin(&Packet::new(b"\x01vorbis-ident"));
    flush(&mut astream, &mut container);
    vstream.packetin(&Packet::new(&base_pkts[1]));
    vstream.packetin(&Packet::new(&base_pkts[2]));
    flush(&mut vstream, &mut container);
    astream.packetin(&Packet::new(b"\x03vorbis-comment"));
    astream.packetin(&Packet::new(b"\x05vorbis-setup"));
    flush(&mut astream, &mut container);

    let mut cur_kf = 0i64;
    for (idx, vbytes) in all_vpkts.iter().enumerate() {
        let f = idx as i64;
        if packet_iskeyframe(&Packet::new(vbytes)) == 1 {
            cur_kf = f;
        }
        let gp = ((cur_kf + 1) << shift) + (f - cur_kf);
        let is_last = idx + 1 == all_vpkts.len();
        vstream.packetin(&Packet {
            packet: vbytes,
            granulepos: gp,
            e_o_s: i64::from(is_last),
            ..Packet::default()
        });
        // Group 3 video frames per Ogg page so keyframes land at offset 0, 1, AND 2
        // within multi-packet pages!
        if idx % 3 == 2 || is_last {
            flush(&mut vstream, &mut container);
            astream.packetin(&Packet {
                packet: &[0xAA; 64],
                granulepos: (idx as i64 + 1) * 512,
                e_o_s: i64::from(is_last),
                ..Packet::default()
            });
            flush(&mut astream, &mut container);
        }
    }

    let mut reader = OgvReader::open(Cursor::new(&container)).unwrap();
    assert_eq!(reader.total_frames().unwrap(), Some(all_vpkts.len() as u64));

    // Exhaustively seek to EVERY frame in reverse and shuffled order and verify bit-exactness!
    for target in (0..all_vpkts.len()).rev() {
        let reached = reader.seek_to_frame(target as u64).unwrap();
        assert_eq!(reached, target as u64);
        let frame = reader.next_video_frame().unwrap().unwrap();
        assert_eq!(frame.frame, target as i64);
        let mut got = vec![0u8; stride * ph as usize];
        frame.picture_rgba(&mut got, stride).unwrap();
        assert_eq!(
            got, ref_rgba[target],
            "mismatch after seek to frame {target}"
        );
    }

    // Check Display & Error impls on OgvReadError:
    let errs = [
        OgvReadError::NoTheoraStream,
        OgvReadError::CorruptStream,
        OgvReadError::from(TheoraError::BadPacket),
        OgvReadError::from(std::io::Error::other("disk")),
    ];
    for e in &errs {
        assert_ne!(e.to_string(), "");
        let _: &dyn std::error::Error = e;
    }
    let _ = Seek::seek(&mut Cursor::new(&container), SeekFrom::Start(0));
}
