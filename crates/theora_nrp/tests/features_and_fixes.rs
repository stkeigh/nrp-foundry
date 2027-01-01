//! Regression tests for bug fixes, overflow/panic guards, and integration tests
//! for new APIs (`TheoraError`, `ImgPlane::rows`, `alloc_with_max_pixels`,
//! `Info::granule_*`, cropped BT.601 RGB/RGBA/BGRA conversion, and `OgvDecoder`).

use ogg_nrp::{Packet, StreamState, SyncState};
use theora_nrp::{
    Comment, DecCtx, ImgPlane, Info, OgvDecoder, OgvEvent, PixelFmt, SetupInfo, TH_DUPFRAME,
    TH_EBADHEADER, TH_EBADPACKET, TH_EFAULT, TH_EIMPL, TH_EINVAL, TH_ENOTFORMAT, TH_EVERSION,
    TheoraError, decode_headerin,
};

fn read_data_file(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).unwrap()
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
        assert!(ret > 0, "expected header {i} to unpack, got {ret}");
    }
    (info, comment, setup.unwrap())
}

#[test]
fn bugfix_crafted_info_wrapping_bypass_and_decctx_info_roundtrip() {
    let packets = demux_theora_packets(&read_data_file("tiny.ogv"));
    let (_, _, setup) = parse_headers(&packets);

    let base = Info {
        frame_width: 64,
        frame_height: 48,
        pic_width: 64,
        pic_height: 48,
        fps_numerator: 25,
        fps_denominator: 1,
        ..Info::new()
    };

    for crafted in [
        Info {
            pic_x: 10,
            pic_width: u32::MAX - 5,
            ..base.clone()
        },
        Info {
            pic_y: 10,
            pic_height: u32::MAX - 5,
            ..base.clone()
        },
        Info {
            pic_y: u32::MAX,
            pic_height: 1,
            ..base.clone()
        },
        // Bottom offset `512 - 16 - 0 = 496 > 255` must be rejected.
        Info {
            frame_height: 512,
            pic_height: 16,
            pic_y: 0,
            ..base.clone()
        },
    ] {
        assert!(DecCtx::alloc(&crafted, &setup).is_none());
    }

    let cropped = Info {
        frame_width: 64,
        frame_height: 48,
        pic_x: 7,
        pic_y: 5,
        pic_width: 41,
        pic_height: 29,
        fps_numerator: 30,
        fps_denominator: 1,
        ..Info::new()
    };
    let dec = DecCtx::alloc(&cropped, &setup).expect("valid cropped Info");
    assert_eq!(dec.info(), cropped);
}

#[test]
fn bugfix_huge_dimensions_and_alloc_with_max_pixels() {
    let packets = demux_theora_packets(&read_data_file("tiny.ogv"));
    let (tiny_info, _, setup) = parse_headers(&packets);

    let max_spec = Info {
        frame_width: 1_048_560,
        frame_height: 1_048_560,
        pic_width: 1_048_560,
        pic_height: 1_048_560,
        pixel_fmt: PixelFmt::Pf444,
        ..Info::new()
    };
    assert!(DecCtx::alloc(&max_spec, &setup).is_none());

    let area = u64::from(tiny_info.frame_width) * u64::from(tiny_info.frame_height);
    assert!(DecCtx::alloc_with_max_pixels(&tiny_info, &setup, area - 1).is_none());
    assert!(DecCtx::alloc_with_max_pixels(&tiny_info, &setup, area).is_some());
}

#[test]
fn bugfix_granule_time_and_set_granpos_overflow_guards() {
    let packets = demux_theora_packets(&read_data_file("tiny.ogv"));
    let (_, _, setup) = parse_headers(&packets);

    // Zero fps_numerator must return -1.0 rather than NaN/infinity.
    let zero_fps = Info {
        frame_width: 32,
        frame_height: 32,
        pic_width: 32,
        pic_height: 32,
        fps_numerator: 0,
        fps_denominator: 0,
        ..Info::new()
    };
    assert_eq!(zero_fps.granule_time(0), -1.0);
    assert_eq!(zero_fps.granule_time(128), -1.0);
    let dec_zero = DecCtx::alloc(&zero_fps, &setup).unwrap();
    assert_eq!(dec_zero.granule_time(128), -1.0);

    // Out-of-range granule shift on raw `Info` must not panic.
    let weird_shift = Info {
        keyframe_granule_shift: 99,
        fps_numerator: 25,
        fps_denominator: 1,
        ..zero_fps.clone()
    };
    assert!(weird_shift.granule_frame(1 << 31) >= 0);
    assert!(weird_shift.granule_keyframe(1 << 31) >= 0);
    assert!(weird_shift.granule_time(1 << 31) > 0.0);

    let neg_shift = Info {
        keyframe_granule_shift: -5,
        ..weird_shift.clone()
    };
    assert!(neg_shift.granule_frame(1 << 31) >= 0);

    // `granpos == i64::MAX` on 3.2.0 (`shift == 0`, so `granule_frame == i64::MAX`)
    // previously panicked on `granule_frame + 1` and `curframe_num += 1`.
    let v320 = Info {
        version_major: 3,
        version_minor: 2,
        version_subminor: 0,
        frame_width: 32,
        frame_height: 32,
        pic_width: 20,
        pic_height: 18,
        fps_numerator: 25,
        fps_denominator: 1,
        keyframe_granule_shift: 0,
        ..Info::new()
    };
    assert_eq!(v320.granule_frame(i64::MAX), i64::MAX);
    let t_max = v320.granule_time(i64::MAX);
    assert!(t_max.is_finite() && t_max > 0.0);
    assert_eq!(v320.granule_time(-1), -1.0);
    assert_eq!(v320.granule_frame(-1), -1);
    assert_eq!(v320.granule_keyframe(-1), -1);

    let mut dec320 = DecCtx::alloc(&v320, &setup).unwrap();
    assert_eq!(dec320.set_granpos(-1), TH_EINVAL);
    assert_eq!(dec320.set_granpos(i64::MAX), 0);
    let mut gp = 0;
    let empty = Packet::new(&[]);
    assert_eq!(dec320.packetin(&empty, Some(&mut gp)), TH_DUPFRAME);
    assert_eq!(gp, i64::MAX);
    assert_eq!(dec320.packetin(&empty, Some(&mut gp)), TH_DUPFRAME);
    assert_eq!(gp, i64::MAX);

    // Also test 3.2.1 (`bias = 1`, `shift = 6`) with `set_granpos(i64::MAX)` followed by a keyframe.
    let v321 = Info {
        version_subminor: 1,
        keyframe_granule_shift: 6,
        ..v320.clone()
    };
    let mut dec321 = DecCtx::alloc(&v321, &setup).unwrap();
    assert_eq!(dec321.set_granpos(i64::MAX), 0);
    let kf_pkt = Packet::new(&packets[3]);
    assert_eq!(dec321.packetin(&kf_pkt, Some(&mut gp)), 0);
    assert_eq!(gp, i64::MAX);
    assert_eq!(dec321.packetin(&empty, Some(&mut gp)), TH_DUPFRAME);
    assert_eq!(gp, i64::MAX);

    // Verify `set_granpos` sets the granulepos of the *next* packet's frame to be decoded.
    let target_kf_gp = 5i64 << 6;
    assert_eq!(dec321.set_granpos(target_kf_gp), 0);
    assert_eq!(dec321.packetin(&kf_pkt, Some(&mut gp)), 0);
    assert_eq!(gp, target_kf_gp);
    assert_eq!(dec321.packetin(&empty, Some(&mut gp)), TH_DUPFRAME);
    assert_eq!(gp, target_kf_gp + 1);
}

#[test]
fn bugfix_crafted_comment_headers() {
    let packets = demux_theora_packets(&read_data_file("tiny.ogv"));
    let mut info = Info::new();
    let mut comment = Comment::new();
    let mut setup = None;
    let bos = Packet {
        packet: &packets[0],
        b_o_s: 1,
        ..Packet::default()
    };
    assert_eq!(
        decode_headerin(&mut info, &mut comment, &mut setup, &bos),
        3
    );

    // Vendor length = 3 ("abc"), comment count = -1 (`0xFF_FF_FF_FF`) -> TH_EBADHEADER.
    let mut bad_comment = b"\x81theora".to_vec();
    bad_comment.extend_from_slice(&3u32.to_le_bytes());
    bad_comment.extend_from_slice(b"abc");
    bad_comment.extend_from_slice(&(-1i32).to_le_bytes());
    let op = Packet::new(&bad_comment);
    assert_eq!(
        decode_headerin(&mut info, &mut comment, &mut setup, &op),
        TH_EBADHEADER
    );

    // Huge comment count (`0x1000_0000`) exceeding bytes_left -> TH_EBADHEADER without OOM.
    let mut huge_count = b"\x81theora".to_vec();
    huge_count.extend_from_slice(&3u32.to_le_bytes());
    huge_count.extend_from_slice(b"abc");
    huge_count.extend_from_slice(&0x1000_0000u32.to_le_bytes());
    let op = Packet::new(&huge_count);
    assert_eq!(
        decode_headerin(&mut info, &mut comment, &mut setup, &op),
        TH_EBADHEADER
    );
}

#[test]
fn theora_error_traits_and_img_plane_rows() {
    let pairs = [
        (TH_EFAULT, TheoraError::Fault),
        (TH_EINVAL, TheoraError::InvalidArgument),
        (TH_EBADHEADER, TheoraError::BadHeader),
        (TH_ENOTFORMAT, TheoraError::NotFormat),
        (TH_EVERSION, TheoraError::Version),
        (TH_EIMPL, TheoraError::NotImplemented),
        (TH_EBADPACKET, TheoraError::BadPacket),
    ];
    for (code, err) in pairs {
        assert_eq!(err.code(), code);
        assert_eq!(i32::from(err), code);
        assert_eq!(TheoraError::from_code(code), Some(err));
        assert_eq!(TheoraError::try_from(code), Ok(err));
        assert_ne!(err.to_string(), "");
        let _: &dyn core::error::Error = &err;
    }
    for non_err in [0, TH_DUPFRAME, 3, -999] {
        assert_eq!(TheoraError::from_code(non_err), None);
        assert_eq!(TheoraError::try_from(non_err), Err(non_err));
    }

    let packets = demux_theora_packets(&read_data_file("tiny.ogv"));
    let (info, _, setup) = parse_headers(&packets);
    let (_, _, setup2) = parse_headers(&packets);
    assert_eq!(setup, setup2);
    assert_ne!(format!("{setup:?}"), "");

    let mut dec = DecCtx::alloc(&info, &setup).unwrap();
    assert_ne!(format!("{dec:?}"), "");
    assert_eq!(dec.packetin(&Packet::new(&packets[3]), None), 0);
    let planes = dec.ycbcr_out();
    let planes_copy = dec.ycbcr_out();
    assert_eq!(planes, planes_copy);

    let y_plane = planes[0];
    assert!(y_plane.stride > y_plane.width);
    let rows: Vec<&[u8]> = y_plane.rows().collect();
    assert_eq!(rows.len(), y_plane.height as usize);
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), y_plane.width as usize);
        let start = r * y_plane.stride as usize;
        assert_eq!(*row, &y_plane.data[start..start + y_plane.width as usize]);
    }
    let rev_first = y_plane.rows().next_back().unwrap();
    assert_eq!(rev_first, *rows.last().unwrap());

    // Malformed `ImgPlane` edge cases never panic.
    let empty_plane = ImgPlane {
        width: -4,
        height: 10,
        stride: 8,
        data: &[1, 2, 3],
    };
    assert_eq!(empty_plane.rows().len(), 0);

    let truncated_plane = ImgPlane {
        width: 4,
        height: 10,
        stride: 8,
        data: &[0u8; 12],
    };
    assert_eq!(truncated_plane.rows().len(), 2);
}

#[test]
fn granule_keyframe_extractions_and_two_pass_seek_math() {
    let info_321 = Info {
        version_major: 3,
        version_minor: 2,
        version_subminor: 1,
        keyframe_granule_shift: 6,
        fps_numerator: 24,
        fps_denominator: 1,
        ..Info::new()
    };
    // Keyframe at 0-based index 12, delta offset 5 -> frame 17.
    let gp = ((12 + 1) << 6) | 5;
    assert_eq!(info_321.granule_frame(gp), 17);
    assert_eq!(info_321.granule_keyframe(gp), 12);
    assert_eq!(info_321.granule_frame(0), -1);
    assert_eq!(info_321.granule_keyframe(0), -1);

    let info_320 = Info {
        version_subminor: 0,
        ..info_321
    };
    let gp_320 = (12 << 6) | 5;
    assert_eq!(info_320.granule_frame(gp_320), 17);
    assert_eq!(info_320.granule_keyframe(gp_320), 12);
    assert_eq!(info_320.granule_frame(0), 0);
    assert_eq!(info_320.granule_keyframe(0), 0);
}

fn ref_bt601_pixel(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let yv = (i32::from(y) - 16) * 76_309 + 32_768;
    let cbi = i32::from(cb) - 128;
    let cri = i32::from(cr) - 128;
    let r = ((yv + cri * 104_597) >> 16).clamp(0, 255) as u8;
    let g = ((yv - cbi * 25_675 - cri * 53_279) >> 16).clamp(0, 255) as u8;
    let b = ((yv + cbi * 132_201) >> 16).clamp(0, 255) as u8;
    [r, g, b]
}

#[test]
fn picture_cropping_and_bt601_rgb_rgba_bgra_across_formats() {
    // 1. Studio black and studio white exactness on an uninitialized/synthetic frame:
    assert_eq!(ref_bt601_pixel(16, 128, 128), [0, 0, 0]);
    assert_eq!(ref_bt601_pixel(235, 128, 128), [255, 255, 255]);

    // 2. Test real streams in 4:2:0 (cropped `tiny.ogv` 20x18 in 32x32), 4:2:2, and 4:4:4,
    // plus odd `pic_x` / `pic_y` overrides!
    for (file, odd_crop) in [
        ("tiny.ogv", false),
        ("p420.ogv", true),
        ("p422.ogv", true),
        ("p444.ogv", true),
    ] {
        let packets = demux_theora_packets(&read_data_file(file));
        let (mut info, _, setup) = parse_headers(&packets);
        if odd_crop {
            info.pic_x = 3;
            info.pic_y = 5;
            info.pic_width = info.frame_width - 7;
            info.pic_height = info.frame_height - 9;
        }
        let mut dec = DecCtx::alloc(&info, &setup).unwrap();
        assert_eq!(dec.packetin(&Packet::new(&packets[3]), None), 0);

        let (pw, ph) = dec.picture_dimensions();
        assert_eq!((pw, ph), (info.pic_width, info.pic_height));

        let cropped_ycbcr = dec.picture_ycbcr();
        assert_eq!(cropped_ycbcr[0].width, pw as i32);
        assert_eq!(cropped_ycbcr[0].height, ph as i32);

        let full = dec.ycbcr_out();
        let rgb_stride = pw as usize * 3 + 5; // Unaligned padded pitch!
        let rgba_stride = pw as usize * 4 + 8;
        let mut rgb = vec![0xAAu8; ph as usize * rgb_stride];
        let mut rgba = vec![0u8; ph as usize * rgba_stride];
        let mut bgra = vec![0u8; ph as usize * rgba_stride];

        // Error checks on insufficient stride or buffer size:
        assert_eq!(
            dec.picture_rgb(&mut rgb, pw as usize * 3 - 1),
            Err(TheoraError::InvalidArgument)
        );
        assert_eq!(
            dec.picture_rgba(&mut rgba[..10], rgba_stride),
            Err(TheoraError::InvalidArgument)
        );

        dec.picture_rgb(&mut rgb, rgb_stride).unwrap();
        dec.picture_rgba(&mut rgba, rgba_stride).unwrap();
        dec.picture_bgra(&mut bgra, rgba_stride).unwrap();

        let hdec = usize::from(info.pixel_fmt as usize & 1 == 0);
        let vdec = usize::from(info.pixel_fmt as usize & 2 == 0);

        for py in 0..ph as usize {
            let fy = info.pic_y as usize + py;
            let cy = fy >> vdec;
            for px in 0..pw as usize {
                let fx = info.pic_x as usize + px;
                let cx = fx >> hdec;
                let y = full[0].data[fy * full[0].stride as usize + fx];
                let cb = full[1].data[cy * full[1].stride as usize + cx];
                let cr = full[2].data[cy * full[2].stride as usize + cx];
                let [r, g, b] = ref_bt601_pixel(y, cb, cr);

                let rgb_off = py * rgb_stride + px * 3;
                assert_eq!(
                    &rgb[rgb_off..rgb_off + 3],
                    &[r, g, b],
                    "{file} ({px}, {py})"
                );

                let rgba_off = py * rgba_stride + px * 4;
                assert_eq!(&rgba[rgba_off..rgba_off + 4], &[r, g, b, 255]);
                assert_eq!(&bgra[rgba_off..rgba_off + 4], &[b, g, r, 255]);
            }
            // Padding bytes in `rgb` must remain untouched!
            let pad_start = py * rgb_stride + pw as usize * 3;
            assert_eq!(&rgb[pad_start..pad_start + 5], &[0xAA; 5]);
        }
    }
}

#[test]
fn ogv_decoder_skeleton_vorbis_interleaved_and_granulepos_autosync() {
    const SKEL_SERIAL: i32 = 0x11;
    const THEORA_SERIAL: i32 = 0x22;
    const VORBIS_SERIAL: i32 = 0x33;

    let theora_pkts = demux_theora_packets(&read_data_file("p420.ogv"));
    let (expected_info, expected_comment, setup) = parse_headers(&theora_pkts);
    let shift = expected_info.keyframe_granule_shift;

    // Reference standalone decoder on all video packets.
    let mut ref_dec = DecCtx::alloc(&expected_info, &setup).unwrap();
    let mut expected_frames: Vec<[Vec<u8>; 3]> = Vec::new();
    for pkt_bytes in &theora_pkts[3..] {
        assert!(ref_dec.packetin(&Packet::new(pkt_bytes), None) >= 0);
        let planes = ref_dec.ycbcr_out();
        expected_frames.push(planes.map(|p| {
            let mut flat = Vec::new();
            for row in p.rows() {
                flat.extend_from_slice(row);
            }
            flat
        }));
    }

    // Multiplex an `.ogv` container with:
    // 1. Ogg Skeleton (`fishead\0` + `fisbone\0` + EOS) on serial 0x11
    // 2. Theora video on serial 0x22
    // 3. Vorbis audio sibling packets on serial 0x33
    let mut skel = StreamState::new(SKEL_SERIAL);
    let mut video = StreamState::new(THEORA_SERIAL);
    let mut audio = StreamState::new(VORBIS_SERIAL);
    let mut container = Vec::new();

    let push_flushed = |s: &mut StreamState, out: &mut Vec<u8>| {
        while let Some(page) = s.flush() {
            out.extend_from_slice(page.header);
            out.extend_from_slice(page.body);
        }
    };

    // BOS pages: Skeleton, Theora, Vorbis.
    skel.packetin(&Packet::new(b"fishead\0\x04\x00\x00\x00"));
    push_flushed(&mut skel, &mut container);

    video.packetin(&Packet::new(&theora_pkts[0]));
    push_flushed(&mut video, &mut container);

    audio.packetin(&Packet::new(b"\x01vorbis-ident"));
    push_flushed(&mut audio, &mut container);

    // Secondary headers: Skeleton fisbones, Theora comment+setup, Vorbis comment+setup.
    skel.packetin(&Packet::new(b"fisbone\0-theora"));
    skel.packetin(&Packet::new(b"fisbone\0-vorbis"));
    let mut skel_eos = Packet::new(b"");
    skel_eos.e_o_s = 1;
    skel.packetin(&skel_eos);
    push_flushed(&mut skel, &mut container);

    video.packetin(&Packet {
        packet: &theora_pkts[1],
        granulepos: 0,
        ..Packet::default()
    });
    push_flushed(&mut video, &mut container);

    audio.packetin(&Packet::new(b"\x03vorbis-comment"));
    audio.packetin(&Packet::new(b"\x05vorbis-setup"));
    push_flushed(&mut audio, &mut container);

    video.packetin(&Packet {
        packet: &theora_pkts[2],
        granulepos: 0,
        ..Packet::default()
    });
    push_flushed(&mut video, &mut container);

    // Interleave video packets (with realistic shifted granulepos, jumping +10 keyframe
    // index on the first video packet to verify `op.granulepos >= 0` auto-sync!) and
    // Vorbis audio packets!
    let base_kf = 10i64;
    let mut current_kf = base_kf;
    let video_data = &theora_pkts[3..];
    for (idx, vbytes) in video_data.iter().enumerate() {
        let frame_idx = base_kf + idx as i64;
        if theora_nrp::packet_iskeyframe(&Packet::new(vbytes)) == 1 {
            current_kf = frame_idx;
        }
        let gp = ((current_kf + 1) << shift) + (frame_idx - current_kf);
        let is_last = idx + 1 == video_data.len();
        video.packetin(&Packet {
            packet: vbytes,
            granulepos: gp,
            e_o_s: i64::from(is_last),
            ..Packet::default()
        });
        // Flush every 2 frames so some packets have `granulepos == -1` and the page-ending
        // packet has `granulepos >= 0`!
        if idx % 2 == 1 || is_last {
            push_flushed(&mut video, &mut container);
        }

        let audio_payload = format!("vorbis-audio-{idx}").into_bytes();
        audio.packetin(&Packet {
            packet: &audio_payload,
            granulepos: (idx as i64 + 1) * 1024,
            e_o_s: i64::from(is_last),
            ..Packet::default()
        });
        push_flushed(&mut audio, &mut container);
    }

    // Decode streaming 313-byte chunks via `OgvDecoder::read_from`.
    let mut cursor = std::io::Cursor::new(&container);
    let mut ogv = OgvDecoder::new();
    let mut saw_headers = false;
    let mut got_video_frames = Vec::new();
    let mut got_video_frame_nums = Vec::new();
    let mut got_vorbis_packets = Vec::new();
    let mut rgb_buf = Vec::new();

    loop {
        let n = ogv.read_from(&mut cursor, 313).unwrap();
        while let Some(event) = ogv.next_event().unwrap() {
            match event {
                OgvEvent::Headers { info, comment } => {
                    assert!(!saw_headers);
                    saw_headers = true;
                    assert_eq!(info, &expected_info);
                    assert_eq!(comment, &expected_comment);
                    let (w, h) = (info.pic_width as usize, info.pic_height as usize);
                    rgb_buf.resize(w * h * 3, 0);
                }
                OgvEvent::VideoFrame {
                    ycbcr,
                    frame,
                    duplicate,
                    ..
                } => {
                    assert!(!duplicate);
                    let flat = ycbcr.map(|p| {
                        let mut v = Vec::new();
                        for row in p.rows() {
                            v.extend_from_slice(row);
                        }
                        v
                    });
                    got_video_frames.push(flat);
                    got_video_frame_nums.push(frame);
                    let (w, _) = ogv.picture_dimensions().unwrap();
                    ogv.picture_rgb(&mut rgb_buf, w as usize * 3).unwrap();
                }
                OgvEvent::Packet { serialno, packet } => {
                    assert_eq!(serialno, VORBIS_SERIAL);
                    got_vorbis_packets.push((packet.bos(), packet.eos(), packet.packet.to_vec()));
                }
            }
        }
        if n == 0 {
            break;
        }
    }

    assert!(saw_headers);
    assert_eq!(ogv.theora_serial(), Some(THEORA_SERIAL));
    assert_eq!(got_video_frames.len(), expected_frames.len());
    assert_eq!(got_video_frames, expected_frames);
    // Verify `op.granulepos >= 0` auto-sync snapped frame numbers onto `base_kf..`!
    assert_eq!(
        *got_video_frame_nums.last().unwrap(),
        base_kf + video_data.len() as i64 - 1
    );
    assert_eq!(got_vorbis_packets.len(), 3 + video_data.len());
    assert_eq!(
        got_vorbis_packets[0],
        (true, false, b"\x01vorbis-ident".to_vec())
    );
    assert!(got_vorbis_packets.last().unwrap().1);

    // Verify `dropped.ogv` reports `duplicate == true` on its dropped initial frame,
    // and `with_max_pixels` rejects oversized streams.
    let dropped_bytes = read_data_file("dropped.ogv");
    let mut ogv_dup = OgvDecoder::new();
    assert_eq!(ogv_dup.write(&dropped_bytes), 0);
    ogv_dup.mark_eof();
    let mut dup_flags = Vec::new();
    while let Some(ev) = ogv_dup.next_event().unwrap() {
        if let OgvEvent::VideoFrame { duplicate, .. } = ev {
            dup_flags.push(duplicate);
        }
    }
    assert_eq!(dup_flags.first().copied(), Some(true));

    let mut ogv_capped = OgvDecoder::with_max_pixels(16);
    assert_eq!(ogv_capped.write(&dropped_bytes), 0);
    assert_eq!(ogv_capped.next_event(), Err(TheoraError::InvalidArgument));
}
