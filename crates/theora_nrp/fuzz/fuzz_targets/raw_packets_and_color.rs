#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use theora_nrp::{
    ColorMatrix, Comment, DecCtx, ImgPlane, Info, Packet, decode_headerin, ycbcr_to_bgra_matrix,
    ycbcr_to_rgb_matrix, ycbcr_to_rgba_matrix,
};

const MAX_FUZZ_PIXELS: u64 = 256 * 256;

fuzz_target!(|data: &[u8]| {
    // 1. Arbitrary planar Y'CbCr-to-RGB/RGBA/BGRA conversion invariants.
    if data.len() >= 12 {
        let yw = i32::from(data[0] % 33);
        let yh = i32::from(data[1] % 33);
        let sub = data[2] % 4;
        let (cw, ch) = match sub {
            0 => ((yw + 1) / 2, (yh + 1) / 2),
            1 => ((yw + 1) / 2, yh),
            2 => (yw, yh),
            _ => (i32::from(data[3] % 20), i32::from(data[4] % 20)),
        };
        let ys = yw + i32::from(data[5] % 8);
        let cs = cw + i32::from(data[6] % 8);
        let matrix = match data[7] & 3 {
            0 => ColorMatrix::Bt601Studio,
            1 => ColorMatrix::Bt601Full,
            2 => ColorMatrix::Bt709Studio,
            _ => ColorMatrix::Bt709Full,
        };
        let payload = &data[8..];
        let planes = [
            ImgPlane {
                width: yw,
                height: yh,
                stride: ys,
                data: payload,
            },
            ImgPlane {
                width: cw,
                height: ch,
                stride: cs,
                data: payload,
            },
            ImgPlane {
                width: cw,
                height: ch,
                stride: cs,
                data: payload,
            },
        ];
        let w = yw.max(0) as usize;
        let h = yh.max(0) as usize;
        let mut rgb = vec![0u8; w * h * 3];
        let mut rgba = vec![0u8; w * h * 4];
        let _ = ycbcr_to_rgb_matrix(&planes, &mut rgb, w * 3, matrix);
        let _ = ycbcr_to_rgba_matrix(&planes, &mut rgba, w * 4, matrix);
        let _ = ycbcr_to_bgra_matrix(&planes, &mut rgba, w * 4, matrix);
    }

    // 2. Raw framing into `decode_headerin` and `DecCtx::packetin`.
    let mut info = Info::new();
    let mut comment = Comment::new();
    let mut setup = None;
    let mut decoder: Option<DecCtx> = None;
    let mut cursor = 0usize;
    let mut packetno = 0i64;

    while cursor < data.len() && packetno < 24 {
        let len = usize::from(data[cursor]);
        cursor += 1;
        let end = cursor.saturating_add(len).min(data.len());
        let slice = &data[cursor..end];
        cursor = end;

        let pkt = Packet {
            packet: slice,
            b_o_s: i64::from(packetno == 0),
            packetno,
            ..Packet::default()
        };
        packetno += 1;

        if decoder.is_none() {
            let ret = decode_headerin(&mut info, &mut comment, &mut setup, &pkt);
            if ret < 0 {
                break;
            }
            if ret > 0 {
                continue;
            }
            let Some(s) = setup.as_ref() else { break };
            let Some(mut dec) = DecCtx::alloc_with_max_pixels(&info, s, MAX_FUZZ_PIXELS) else {
                break;
            };
            let _ = dec.set_pplevel((packetno as i32) % 8);
            decoder = Some(dec);
        }

        if let Some(dec) = decoder.as_mut() {
            let mut gp = -1;
            let _ = dec.packetin(&pkt, Some(&mut gp));
            let _ = dec.ycbcr_out();
        }
    }
});
