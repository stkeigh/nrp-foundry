//! What a decoder knows of its stream between frames, and the work on
//! reconstructed frames: the port of the decoder's share of libtheora's
//! `state.c`, and of `fragment.c`.
//!
//! A frame is 8x8 blocks of pixels in three planes. Indexed in image order
//! (left to right, bottom to top, Y' then Cb then Cr) they are "fragments".
//! Super blocks are 4x4 fragments of one plane, walked along a Hilbert curve; a
//! macro block is the fragments of all planes that lie under a 2x2 square of
//! luma fragments.

use crate::idct::idct8x8;
use crate::info::{Info, TH_CS_NSPACES};
use crate::internal::{
    OC_FRAME_FOR_MODE, OC_MB_MAP, OC_MODE_INTRA, OC_MODE_INVALID, OC_UMV_PADDING, OC_UNKWN_FRAME,
    clamp255,
};
use crate::{TH_EFAULT, TH_EINVAL};
use alloc::vec::Vec;

#[derive(Clone, Copy, Default)]
pub(crate) struct SbFlags {
    pub coded_fully: bool,
    pub coded_partially: bool,
    /// Which of the super block's four quadrants lie within the frame.
    pub quad_valid: u8,
}

/// Fragment information. (The C library's also says where a fragment meets the
/// border of the displayed picture, which only its encoder uses.)
#[derive(Clone, Copy, Default)]
pub(crate) struct Fragment {
    /// The fragment is coded in the current frame.
    pub coded: bool,
    /// The index of the quality index used for this fragment's AC coefficients.
    pub qii: u8,
    /// The mode of the macroblock this fragment belongs to.
    pub mb_mode: u8,
    /// The prediction-corrected DC component.
    pub dc: i16,
}

/// A description of each fragment plane.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct FragmentPlane {
    /// The number of fragments in the horizontal direction.
    pub nhfrags: i32,
    /// The number of fragments in the vertical direction.
    pub nvfrags: i32,
    /// The offset of the first fragment in the plane.
    pub froffset: isize,
    /// The total number of fragments in the plane.
    pub nfrags: isize,
    /// The number of super blocks in the plane.
    pub nsbs: u32,
}

/// Where a plane of a frame buffer lies: the C library's `th_img_plane`, with
/// its pointer as an offset into the buffer. In reference frames the stride is
/// negative and `data` is the first pixel of the last row in memory: Theora's
/// frames are bottom-up, and decoding them in their natural order this way
/// leaves a top-down picture in memory.
#[derive(Clone, Copy, Default)]
pub(crate) struct ImgGeom {
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub data: isize,
}

impl ImgGeom {
    /// `oc_ycbcr_buffer_flip`: the same image data with the opposite vertical
    /// orientation.
    pub(crate) fn flip(&self) -> ImgGeom {
        let stride = -self.stride;
        ImgGeom {
            width: self.width,
            height: self.height,
            stride,
            data: self.data + (1 - self.height) as isize * stride as isize,
        }
    }
}

pub(crate) struct State {
    pub info: Info,
    /// The pixel format as the number the C library's tables are indexed by.
    pub pixel_fmt: usize,
    pub fplanes: [FragmentPlane; 3],
    pub frags: Vec<Fragment>,
    /// The offset into a reference frame buffer to the upper-left pixel of each
    /// fragment.
    pub frag_buf_offs: Vec<isize>,
    /// The motion vector for each fragment.
    pub frag_mvs: Vec<[i8; 2]>,
    pub nfrags: isize,
    /// The super block map: the fragment of each block of each quadrant, or -1.
    pub sb_maps: Vec<[[isize; 4]; 4]>,
    pub sb_flags: Vec<SbFlags>,
    pub nsbs: u32,
    /// The fragments from each color plane that belong to each macro block, in
    /// image order; -1 where chroma is decimated.
    pub mb_maps: Vec<[[isize; 4]; 3]>,
    /// The list of macro block modes. A negative number indicates the macro block
    /// lies entirely outside the coded frame.
    pub mb_modes: Vec<i8>,
    pub nmbs: usize,
    /// The list of coded fragments, in coded order; uncoded fragments are kept in
    /// reverse order from the end.
    pub coded_fragis: Vec<isize>,
    pub ncoded_fragis: [isize; 3],
    pub ntotal_coded_fragis: isize,
    /// The index of the buffers being used for each `OC_FRAME`_* reference frame.
    pub ref_frame_idx: [i32; 4],
    /// The planes of a reference frame buffer (all of them are laid out alike).
    pub ref_frame_bufs: [ImgGeom; 3],
    /// The storage for the reference frame buffers.
    pub ref_frame_data: Vec<Vec<u8>>,
    /// The strides for each plane in the reference frames.
    pub ref_ystride: [i32; 3],
    pub keyframe_num: i64,
    pub curframe_num: i64,
    pub granpos: i64,
    pub frame_type: u8,
    /// The bias to add to the frame count when computing granule positions.
    pub granpos_bias: u8,
    /// The number of quality indices used in the current frame.
    pub nqis: u8,
    /// The quality indices of the current frame.
    pub qis: [u8; 3],
    /// The dequantization tables, stored in zig-zag order, and indexed by
    /// `dequant_index`.
    pub dequant_tables: Vec<[u16; 64]>,
    /// Loop filter strength parameters.
    pub loop_filter_limits: [u8; 64],
}

/// A vector of `n` copies of `value`, or `TH_EFAULT` where the C library's
/// allocation fails, using a single fallible reservation with no TOCTOU window.
pub(crate) fn try_vec<T: Clone>(n: usize, value: T) -> Result<Vec<T>, i32> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| TH_EFAULT)?;
    v.resize(n, value);
    Ok(v)
}

/// Validated frame geometry and buffer sizes for [`State::new`].
#[derive(Debug)]
pub(crate) struct StateLayout {
    pub bottom_pic_y: u32,
    pub hdec: i32,
    pub vdec: i32,
    pub fplanes: [FragmentPlane; 3],
    pub nfrags: isize,
    pub nfrags_u: usize,
    pub ysbs: u32,
    pub csbs: u32,
    pub nsbs: u32,
    pub nsbs_u: usize,
    pub nmbs: usize,
    pub yhstride: i32,
    pub chstride: i32,
    pub yplane_sz: usize,
    pub cplane_sz: usize,
    pub ref_frame_sz: usize,
}

/// Validates `info` (`Err(TH_EINVAL)`) and checks all fragment, super-block,
/// macro-block, and plane buffer counts against integer overflow and
/// `max_isize` (`Err(TH_EFAULT)`).
pub(crate) fn compute_layout(info: &Info, max_isize: usize) -> Result<StateLayout, i32> {
    if (info.frame_width & 0xF) != 0
        || (info.frame_height & 0xF) != 0
        || info.frame_width == 0
        || info.frame_width >= 0x10_0000
        || info.frame_height == 0
        || info.frame_height >= 0x10_0000
        || info
            .pic_x
            .checked_add(info.pic_width)
            .is_none_or(|end| end > info.frame_width)
        || info
            .pic_y
            .checked_add(info.pic_height)
            .is_none_or(|end| end > info.frame_height)
        || info.pic_x > 255
        || info.colorspace >= TH_CS_NSPACES
    {
        return Err(TH_EINVAL);
    }
    let Some(bottom_pic_y) = info
        .frame_height
        .checked_sub(info.pic_height)
        .and_then(|rem| rem.checked_sub(info.pic_y))
    else {
        return Err(TH_EINVAL);
    };
    if bottom_pic_y > 255 {
        return Err(TH_EINVAL);
    }

    // Figure out the number of fragments in each plane. (These parameters have
    // already been validated to be multiples of 16.)
    let yhfrags = (info.frame_width >> 3) as i32;
    let yvfrags = (info.frame_height >> 3) as i32;
    let hdec = i32::from(info.pixel_fmt as u32 & 1 == 0);
    let vdec = i32::from(info.pixel_fmt as u32 & 2 == 0);
    let chfrags = (yhfrags + hdec) >> hdec;
    let cvfrags = (yvfrags + vdec) >> vdec;

    let yfrags_u = (yhfrags as usize)
        .checked_mul(yvfrags as usize)
        .ok_or(TH_EFAULT)?;
    let cfrags_u = (chfrags as usize)
        .checked_mul(cvfrags as usize)
        .ok_or(TH_EFAULT)?;
    let nfrags_u = cfrags_u
        .checked_mul(2)
        .and_then(|c2| yfrags_u.checked_add(c2))
        .ok_or(TH_EFAULT)?;
    if nfrags_u > max_isize {
        return Err(TH_EFAULT);
    }
    let yfrags = isize::try_from(yfrags_u).map_err(|_| TH_EFAULT)?;
    let cfrags = isize::try_from(cfrags_u).map_err(|_| TH_EFAULT)?;
    let nfrags = isize::try_from(nfrags_u).map_err(|_| TH_EFAULT)?;

    // Figure out the number of super blocks in each plane.
    let yhsbs = ((yhfrags + 3) >> 2) as u32;
    let yvsbs = ((yvfrags + 3) >> 2) as u32;
    let chsbs = ((chfrags + 3) >> 2) as u32;
    let cvsbs = ((cvfrags + 3) >> 2) as u32;
    let ysbs = yhsbs.checked_mul(yvsbs).ok_or(TH_EFAULT)?;
    let csbs = chsbs.checked_mul(cvsbs).ok_or(TH_EFAULT)?;
    let nsbs = csbs
        .checked_mul(2)
        .and_then(|c2| ysbs.checked_add(c2))
        .ok_or(TH_EFAULT)?;
    let nsbs_u = usize::try_from(nsbs).map_err(|_| TH_EFAULT)?;
    if nsbs_u > max_isize {
        return Err(TH_EFAULT);
    }
    let nmbs = usize::try_from(ysbs)
        .ok()
        .and_then(|y| y.checked_mul(4))
        .ok_or(TH_EFAULT)?;
    if nmbs > max_isize {
        return Err(TH_EFAULT);
    }

    // Compute the image buffer parameters for each plane.
    let yhstride = info.frame_width as i32 + 2 * OC_UMV_PADDING;
    let yheight = info.frame_height as i32 + 2 * OC_UMV_PADDING;
    let chstride = yhstride >> hdec;
    let cheight = yheight >> vdec;
    let yplane_sz = (yhstride as usize)
        .checked_mul(yheight as usize)
        .ok_or(TH_EFAULT)?;
    let cplane_sz = (chstride as usize)
        .checked_mul(cheight as usize)
        .ok_or(TH_EFAULT)?;
    let ref_frame_sz = cplane_sz
        .checked_mul(2)
        .and_then(|c2| yplane_sz.checked_add(c2))
        .ok_or(TH_EFAULT)?;
    if ref_frame_sz > max_isize || isize::try_from(ref_frame_sz).is_err() {
        return Err(TH_EFAULT);
    }

    let fplanes = [
        FragmentPlane {
            nhfrags: yhfrags,
            nvfrags: yvfrags,
            froffset: 0,
            nfrags: yfrags,
            nsbs: ysbs,
        },
        FragmentPlane {
            nhfrags: chfrags,
            nvfrags: cvfrags,
            froffset: yfrags,
            nfrags: cfrags,
            nsbs: csbs,
        },
        FragmentPlane {
            nhfrags: chfrags,
            nvfrags: cvfrags,
            froffset: yfrags + cfrags,
            nfrags: cfrags,
            nsbs: csbs,
        },
    ];

    Ok(StateLayout {
        bottom_pic_y,
        hdec,
        vdec,
        fplanes,
        nfrags,
        nfrags_u,
        ysbs,
        csbs,
        nsbs,
        nsbs_u,
        nmbs,
        yhstride,
        chstride,
        yplane_sz,
        cplane_sz,
        ref_frame_sz,
    })
}

/// Fills in the mapping from block positions to fragment numbers for a single
/// color plane, and the "valid" flag of each quadrant in the super block flags.
fn sb_create_plane_mapping(
    sb_maps: &mut [[[isize; 4]; 4]],
    sb_flags: &mut [SbFlags],
    frag0: isize,
    hfrags: i32,
    vfrags: i32,
) {
    // The (macro_block,block) indices for a 4x4 grid of fragments: a 4x4 Hilbert
    // space-filling curve, so that nearby blocks in the curve are also close
    // spatially.
    const SB_MAP: [[[usize; 2]; 4]; 4] = [
        [[0, 0], [0, 1], [3, 2], [3, 3]],
        [[0, 3], [0, 2], [3, 1], [3, 0]],
        [[1, 0], [1, 3], [2, 0], [2, 3]],
        [[1, 1], [1, 2], [2, 1], [2, 2]],
    ];
    let mut sbi = 0;
    let mut yfrag = frag0;
    let mut y = 0;
    loop {
        // Figure out how many columns of blocks in this super block lie within the
        // image.
        let imax = (vfrags - y).min(4);
        if imax <= 0 {
            break;
        }
        let mut x = 0;
        loop {
            // Figure out how many rows of blocks in this super block lie within the image.
            let jmax = (hfrags - x).min(4);
            if jmax <= 0 {
                break;
            }
            // By default, set all fragment indices to -1.
            sb_maps[sbi] = [[-1; 4]; 4];
            // Fill in the fragment map for this super block.
            let mut xfrag = yfrag + x as isize;
            for i in 0..imax as usize {
                for j in 0..jmax as usize {
                    sb_maps[sbi][SB_MAP[i][j][0]][SB_MAP[i][j][1]] = xfrag + j as isize;
                }
                xfrag += hfrags as isize;
            }
            // Mark which quadrants of this super block lie within the image. (Under the
            // Hilbert curve ordering, the upper-left block in each macro block is at index
            // 0, except in macro block 3, where it is at index 2.)
            for quadi in 0..4 {
                sb_flags[sbi].quad_valid |=
                    u8::from(sb_maps[sbi][quadi][quadi & (quadi << 1)] >= 0) << quadi;
            }
            x += 4;
            sbi += 1;
        }
        yfrag += (hfrags as isize) << 2;
        y += 4;
    }
}

/// Fills in the mapping from macro blocks to their corresponding fragment
/// numbers in each plane; macro blocks completely outside the coded region are
/// marked invalid.
fn mb_create_mapping(
    mb_maps: &mut [[[isize; 4]; 3]],
    mb_modes: &mut [i8],
    fplanes: &[FragmentPlane; 3],
    pixel_fmt: usize,
) {
    let mut sbi = 0usize;
    let mut y = 0;
    // Loop through the luma plane super blocks.
    while y < fplanes[0].nvfrags {
        let mut x = 0;
        while x < fplanes[0].nhfrags {
            // Loop through the macro blocks in each super block in display order.
            for ymb in 0..2 {
                for xmb in 0..2 {
                    let mbi = sbi << 2 | usize::from(OC_MB_MAP[ymb][xmb]);
                    let mbx = x | (xmb as i32) << 1;
                    let mby = y | (ymb as i32) << 1;
                    // Initialize fragment indices to -1.
                    mb_maps[mbi] = [[-1; 4]; 3];
                    // Make sure this macro block is within the encoded region.
                    if mbx >= fplanes[0].nhfrags || mby >= fplanes[0].nvfrags {
                        mb_modes[mbi] = OC_MODE_INVALID;
                        continue;
                    }
                    let map = &mut mb_maps[mbi];
                    // Fill in the fragment indices for the luma plane.
                    for i in 0..2 {
                        for j in 0..2 {
                            map[0][i << 1 | j] = (mby as isize + i as isize)
                                * fplanes[0].nhfrags as isize
                                + mbx as isize
                                + j as isize;
                        }
                    }
                    // Fill in the fragment indices for the chroma planes.
                    let chfrags = fplanes[1].nhfrags as isize;
                    match pixel_fmt {
                        // Chroma decimated in the X and Y directions (4:2:0).
                        0 => {
                            let fragi = (mby >> 1) as isize * chfrags + (mbx >> 1) as isize;
                            map[1][0] = fragi + fplanes[1].froffset;
                            map[2][0] = fragi + fplanes[2].froffset;
                        }
                        // Chroma decimated in the Y direction.
                        1 => {
                            let mut fragi = (mby >> 1) as isize * chfrags + mbx as isize;
                            for j in 0..2 {
                                map[1][j] = fragi + fplanes[1].froffset;
                                map[2][j] = fragi + fplanes[2].froffset;
                                fragi += 1;
                            }
                        }
                        // Chroma decimated in the X direction (4:2:2).
                        2 => {
                            let mut fragi = mby as isize * chfrags + (mbx >> 1) as isize;
                            for i in 0..2 {
                                map[1][i << 1] = fragi + fplanes[1].froffset;
                                map[2][i << 1] = fragi + fplanes[2].froffset;
                                fragi += chfrags;
                            }
                        }
                        // No chroma decimation (4:4:4): from the luma plane values.
                        _ => {
                            for k in 0..4 {
                                map[1][k] = map[0][k] + fplanes[1].froffset;
                                map[2][k] = map[0][k] + fplanes[2].froffset;
                            }
                        }
                    }
                }
            }
            x += 4;
            sbi += 1;
        }
        y += 4;
    }
}

/// The reference frames a decoder keeps: the golden frame, the previous one and the one
/// being made.
const NREFS: usize = 3;

impl State {
    /// `oc_state_init`, with the three reference buffers a decoder has.
    pub(crate) fn new(info: &Info) -> Result<State, i32> {
        let layout = compute_layout(info, isize::MAX as usize)?;
        let mut info = info.clone();
        // Invert the sense of pic_y to match Theora's right-handed coordinate system.
        info.pic_y = layout.bottom_pic_y;
        let pixel_fmt = info.pixel_fmt as usize;

        let fplanes = layout.fplanes;
        let sboffsets = [
            0,
            layout.ysbs as usize,
            (layout.ysbs + layout.csbs) as usize,
        ];
        let frags = try_vec(layout.nfrags_u, Fragment::default())?;
        let frag_mvs = try_vec(layout.nfrags_u, [0i8; 2])?;
        let mut sb_maps = try_vec(layout.nsbs_u, [[0isize; 4]; 4])?;
        let mut sb_flags = try_vec(layout.nsbs_u, SbFlags::default())?;
        let mut mb_maps = try_vec(layout.nmbs, [[0isize; 4]; 3])?;
        let mut mb_modes = try_vec(layout.nmbs, 0i8)?;
        let coded_fragis = try_vec(layout.nfrags_u, 0isize)?;
        // Create the mapping from super blocks to fragments.
        for pli in 0..3 {
            let fplane = &fplanes[pli];
            sb_create_plane_mapping(
                &mut sb_maps[sboffsets[pli]..],
                &mut sb_flags[sboffsets[pli]..],
                fplane.froffset,
                fplane.nhfrags,
                fplane.nvfrags,
            );
        }
        // Create the mapping from macro blocks to fragments.
        mb_create_mapping(&mut mb_maps, &mut mb_modes, &fplanes, pixel_fmt);

        // Initialize the buffers used for reconstructed frames. These buffers are
        // padded with 16 extra pixels on each side, to allow unrestricted motion
        // vectors without special casing the boundary. If chroma is decimated in either
        // direction, the padding is reduced by a factor of 2 on the appropriate sides.
        let yhstride = layout.yhstride;
        let chstride = layout.chstride;
        let hdec = layout.hdec;
        let vdec = layout.vdec;
        let yplane_sz = layout.yplane_sz;
        let cplane_sz = layout.cplane_sz;
        let yoffset = OC_UMV_PADDING as isize + OC_UMV_PADDING as isize * yhstride as isize;
        let coffset = (OC_UMV_PADDING >> hdec) as isize
            + (OC_UMV_PADDING >> vdec) as isize * chstride as isize;
        let mut ref_frame_data = Vec::with_capacity(NREFS);
        for _ in 0..NREFS {
            ref_frame_data.push(try_vec(layout.ref_frame_sz, 0u8)?);
        }
        let mut frag_buf_offs = try_vec(layout.nfrags_u, 0isize)?;
        // Set up the width, height and stride for the image buffers, and the data
        // offsets; then flip each buffer upside down. This allows us to decode Theora's
        // bottom-up frames in their natural order, yet return a top-down buffer with a
        // positive stride to the user.
        let cwidth = (info.frame_width >> hdec) as i32;
        let cheight_frame = (info.frame_height >> vdec) as i32;
        let ref_frame_bufs = [
            ImgGeom {
                width: info.frame_width as i32,
                height: info.frame_height as i32,
                stride: yhstride,
                data: yoffset,
            }
            .flip(),
            ImgGeom {
                width: cwidth,
                height: cheight_frame,
                stride: chstride,
                data: yplane_sz as isize + coffset,
            }
            .flip(),
            ImgGeom {
                width: cwidth,
                height: cheight_frame,
                stride: chstride,
                data: (yplane_sz + cplane_sz) as isize + coffset,
            }
            .flip(),
        ];
        let ref_ystride = [-yhstride, -chstride, -chstride];
        // Initialize the fragment buffer offsets.
        let mut fragi = 0isize;
        for pli in 0..3 {
            let iplane = &ref_frame_bufs[pli];
            let fplane = &fplanes[pli];
            let mut vpix = iplane.data;
            let vfragi_end = fplane.froffset + fplane.nfrags;
            let stride = iplane.stride as isize;
            while fragi < vfragi_end {
                let mut hpix = vpix;
                let hfragi_end = fragi + fplane.nhfrags as isize;
                while fragi < hfragi_end {
                    frag_buf_offs[fragi as usize] = hpix;
                    hpix += 8;
                    fragi += 1;
                }
                vpix += stride << 3;
            }
        }

        // If the keyframe_granule_shift is out of range, use the maximum allowable
        // value.
        if info.keyframe_granule_shift < 0 || info.keyframe_granule_shift > 31 {
            info.keyframe_granule_shift = 31;
        }
        // 3.2.0 streams mark the frame index instead of the frame count. This was
        // changed with stream version 3.2.1 to conform to other Ogg codecs. We add an
        // extra bias when computing granule positions for new streams.
        let granpos_bias = u8::from(info.version_check(3, 2, 1));
        Ok(State {
            info,
            pixel_fmt,
            fplanes,
            frags,
            frag_buf_offs,
            frag_mvs,
            nfrags: layout.nfrags,
            sb_maps,
            sb_flags,
            nsbs: layout.nsbs,
            mb_maps,
            mb_modes,
            nmbs: layout.nmbs,
            coded_fragis,
            ncoded_fragis: [0; 3],
            ntotal_coded_fragis: 0,
            // Initialize the reference frame indices.
            ref_frame_idx: [-1, -1, -1, -1],
            ref_frame_bufs,
            ref_frame_data,
            ref_ystride,
            keyframe_num: 0,
            curframe_num: -1,
            granpos: 0,
            frame_type: OC_UNKWN_FRAME,
            granpos_bias,
            nqis: 0,
            qis: [0; 3],
            dequant_tables: Vec::new(),
            loop_filter_limits: [0; 64],
        })
    }

    /// `oc_state_borders_fill_rows`: duplicates the pixels on the border of the
    /// image plane out into the surrounding padding for use by unrestricted motion
    /// vectors. This only adds the left and right borders, and only for the rows
    /// from `y0` up to `yend`.
    pub(crate) fn borders_fill_rows(&self, frame: &mut [u8], pli: usize, y0: i32, yend: i32) {
        let hpadding = (OC_UMV_PADDING >> i32::from(pli != 0 && self.pixel_fmt & 1 == 0)) as usize;
        let iplane = &self.ref_frame_bufs[pli];
        let stride = iplane.stride as isize;
        let mut apix = iplane.data + y0 as isize * stride;
        let mut bpix = apix + iplane.width as isize - 1;
        let epix = iplane.data + yend as isize * stride;
        // Note the use of != instead of <, which allows the stride to be negative.
        while apix != epix {
            let a = apix as usize;
            let b = bpix as usize;
            let left = frame[a];
            frame[a - hpadding..a].fill(left);
            let right = frame[b];
            frame[b + 1..b + 1 + hpadding].fill(right);
            apix += stride;
            bpix += stride;
        }
    }

    /// `oc_state_borders_fill_caps`: adds the top and bottom borders; it must be
    /// called after the left and right borders are added.
    pub(crate) fn borders_fill_caps(&self, frame: &mut [u8], pli: usize) {
        let hpadding = OC_UMV_PADDING >> i32::from(pli != 0 && self.pixel_fmt & 1 == 0);
        let vpadding = OC_UMV_PADDING >> i32::from(pli != 0 && self.pixel_fmt & 2 == 0);
        let iplane = &self.ref_frame_bufs[pli];
        let stride = iplane.stride as isize;
        let fullw = (iplane.width + (hpadding << 1)) as usize;
        let mut apix = iplane.data - hpadding as isize;
        let mut bpix = iplane.data + (iplane.height - 1) as isize * stride - hpadding as isize;
        let epix = apix - stride * vpadding as isize;
        while apix != epix {
            frame.copy_within(
                apix as usize..apix as usize + fullw,
                (apix - stride) as usize,
            );
            frame.copy_within(
                bpix as usize..bpix as usize + fullw,
                (bpix + stride) as usize,
            );
            apix -= stride;
            bpix += stride;
        }
    }

    /// `oc_state_get_mv_offsets`: the offsets in an image buffer to use for motion
    /// compensation: the first always, the second if the motion vector has non-zero
    /// fractional components.
    ///
    /// Motion vector components are specified to half-pixel accuracy in undecimated
    /// directions of each plane, and quarter-pixel accuracy in decimated
    /// directions. Integer parts are extracted by dividing (not shifting) by the
    /// appropriate amount, with truncation towards zero. These integer values are
    /// used to calculate the first offset. If either of the fractional parts are
    /// non-zero, then a second offset is computed, by dividing (not shifting) by
    /// the appropriate amount, always truncating away from zero.
    pub(crate) fn get_mv_offsets(&self, pli: usize, dx: i32, dy: i32) -> (isize, Option<isize>) {
        const OC_MVMAP: [[i8; 64]; 2] = [
            [
                -15, -15, -14, -14, -13, -13, -12, -12, -11, -11, -10, -10, -9, -9, -8, -8, -7, -7,
                -6, -6, -5, -5, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5,
                5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 0,
            ],
            [
                -7, -7, -7, -7, -6, -6, -6, -6, -5, -5, -5, -5, -4, -4, -4, -4, -3, -3, -3, -3, -2,
                -2, -2, -2, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3,
                3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 0,
            ],
        ];
        const OC_MVMAP2: [[i8; 64]; 2] = [
            [
                -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0,
                -1, 0, -1, 0, -1, 0, -1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
            ],
            [
                -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1,
                -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1,
                0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
            ],
        ];
        let ystride = self.ref_ystride[pli] as isize;
        let qpy = usize::from(pli != 0 && self.pixel_fmt & 2 == 0);
        let my = OC_MVMAP[qpy][(dy + 31) as usize] as isize;
        let my2 = OC_MVMAP2[qpy][(dy + 31) as usize] as isize;
        let qpx = usize::from(pli != 0 && self.pixel_fmt & 1 == 0);
        let mx = OC_MVMAP[qpx][(dx + 31) as usize] as isize;
        let mx2 = OC_MVMAP2[qpx][(dx + 31) as usize] as isize;
        let offs = my * ystride + mx;
        if mx2 != 0 || my2 != 0 {
            (offs, Some(offs + my2 * ystride + mx2))
        } else {
            (offs, None)
        }
    }

    /// Reconstructs a DC-only coded fragment (`last_zzi < 2`) directly from its
    /// scalar `dc` component without zeroing or filling a 64-element coefficient
    /// array.
    pub(crate) fn frag_recon_dc(
        &self,
        frame: &mut [u8],
        fragi: usize,
        pli: usize,
        dc: i16,
        dc_quant: u16,
    ) {
        let p = i32::from(((i32::from(dc) * i32::from(dc_quant) + 15) >> 5) as i16);
        let frag_buf_off = self.frag_buf_offs[fragi];
        let mb_mode = i32::from(self.frags[fragi].mb_mode);
        let ystride = self.ref_ystride[pli] as isize;
        let mut dst = frag_buf_off;
        if mb_mode == OC_MODE_INTRA {
            let val = clamp255(p + 128);
            for _ in 0..8 {
                frame[dst as usize..dst as usize + 8].fill(val);
                dst += ystride;
            }
        } else {
            let reference = &self.ref_frame_data
                [self.ref_frame_idx[OC_FRAME_FOR_MODE[mb_mode as usize]] as usize];
            let mv = self.frag_mvs[fragi];
            let (offset0, offset1) = self.get_mv_offsets(pli, i32::from(mv[0]), i32::from(mv[1]));
            let mut src1 = frag_buf_off + offset0;
            if let Some(offset1) = offset1 {
                let mut src2 = frag_buf_off + offset1;
                for _ in 0..8 {
                    let out = &mut frame[dst as usize..dst as usize + 8];
                    let a = &reference[src1 as usize..src1 as usize + 8];
                    let b = &reference[src2 as usize..src2 as usize + 8];
                    for j in 0..8 {
                        out[j] = clamp255(p + ((i32::from(a[j]) + i32::from(b[j])) >> 1));
                    }
                    dst += ystride;
                    src1 += ystride;
                    src2 += ystride;
                }
            } else {
                for _ in 0..8 {
                    let out = &mut frame[dst as usize..dst as usize + 8];
                    let a = &reference[src1 as usize..src1 as usize + 8];
                    for j in 0..8 {
                        out[j] = clamp255(p + i32::from(a[j]));
                    }
                    dst += ystride;
                    src1 += ystride;
                }
            }
        }
    }

    /// `oc_state_frag_recon_c`: the pixels of one coded fragment, from its
    /// coefficients and what its mode predicts it from, into the frame being
    /// decoded.
    pub(crate) fn frag_recon(
        &self,
        frame: &mut [u8],
        fragi: usize,
        pli: usize,
        dct_coeffs: &mut [i16; 64],
        last_zzi: i32,
        dc_quant: u16,
    ) {
        if last_zzi < 2 {
            self.frag_recon_dc(frame, fragi, pli, dct_coeffs[0], dc_quant);
            return;
        }
        // First, dequantize the DC coefficient.
        dct_coeffs[0] = (i32::from(dct_coeffs[0]) * i32::from(dc_quant)) as i16;
        idct8x8(dct_coeffs, last_zzi);
        // Fill in the target buffer.
        let frag_buf_off = self.frag_buf_offs[fragi];
        let mb_mode = i32::from(self.frags[fragi].mb_mode);
        let ystride = self.ref_ystride[pli] as isize;
        let mut dst = frag_buf_off;
        if mb_mode == OC_MODE_INTRA {
            // oc_frag_recon_intra_c
            for row in dct_coeffs.as_chunks::<8>().0 {
                let out = &mut frame[dst as usize..dst as usize + 8];
                for j in 0..8 {
                    out[j] = clamp255(i32::from(row[j]) + 128);
                }
                dst += ystride;
            }
        } else {
            let reference = &self.ref_frame_data
                [self.ref_frame_idx[OC_FRAME_FOR_MODE[mb_mode as usize]] as usize];
            let mv = self.frag_mvs[fragi];
            let (offset0, offset1) = self.get_mv_offsets(pli, i32::from(mv[0]), i32::from(mv[1]));
            let mut src1 = frag_buf_off + offset0;
            if let Some(offset1) = offset1 {
                // oc_frag_recon_inter2_c
                let mut src2 = frag_buf_off + offset1;
                for row in dct_coeffs.as_chunks::<8>().0 {
                    let out = &mut frame[dst as usize..dst as usize + 8];
                    let a = &reference[src1 as usize..src1 as usize + 8];
                    let b = &reference[src2 as usize..src2 as usize + 8];
                    for j in 0..8 {
                        out[j] = clamp255(
                            i32::from(row[j]) + ((i32::from(a[j]) + i32::from(b[j])) >> 1),
                        );
                    }
                    dst += ystride;
                    src1 += ystride;
                    src2 += ystride;
                }
            } else {
                // oc_frag_recon_inter_c
                for row in dct_coeffs.as_chunks::<8>().0 {
                    let out = &mut frame[dst as usize..dst as usize + 8];
                    let a = &reference[src1 as usize..src1 as usize + 8];
                    for j in 0..8 {
                        out[j] = clamp255(i32::from(row[j]) + i32::from(a[j]));
                    }
                    dst += ystride;
                    src1 += ystride;
                }
            }
        }
    }

    /// `oc_state_frag_copy_list_c`: copies the fragments in a list of fragment
    /// indices from one frame to another.
    pub(crate) fn frag_copy_list(
        &self,
        dst_frame: &mut [u8],
        fragis: &[isize],
        src_frame: usize,
        pli: usize,
    ) {
        // (A key frame has no uncoded fragments, and the first one no frame to copy
        // from.)
        if fragis.is_empty() {
            return;
        }
        let src_frame_data = &self.ref_frame_data[self.ref_frame_idx[src_frame] as usize];
        let ystride = self.ref_ystride[pli] as isize;
        for &fragi in fragis {
            let mut off = self.frag_buf_offs[fragi as usize];
            // oc_frag_copy_c
            for _ in 0..8 {
                let at = off as usize;
                dst_frame[at..at + 8].copy_from_slice(&src_frame_data[at..at + 8]);
                off += ystride;
            }
        }
    }

    /// `oc_state_loop_filter_init`: the bounding values array used by the loop
    /// filter. False if no filtering need be applied.
    pub(crate) fn loop_filter_init(&self, bv: &mut [i32; 256]) -> bool {
        let flimit = i32::from(self.loop_filter_limits[usize::from(self.qis[0])]);
        if flimit == 0 {
            return false;
        }
        bv.fill(0);
        for i in 0..flimit {
            if 127 - i - flimit >= 0 {
                bv[(127 - i - flimit) as usize] = i - flimit;
            }
            bv[(127 - i) as usize] = -i;
            bv[(127 + i) as usize] = i;
            if 127 + i + flimit < 256 {
                bv[(127 + i + flimit) as usize] = flimit - i;
            }
        }
        true
    }

    /// `oc_state_loop_filter_frag_rows_c`: applies the loop filter to a given set
    /// of fragment rows in the given plane. The filter may be run on the bottom
    /// edge, affecting pixels in the next row of fragments, so this row also needs
    /// to be available.
    pub(crate) fn loop_filter_frag_rows(
        &self,
        frame: &mut [u8],
        bv: &[i32; 256],
        pli: usize,
        fragy0: i32,
        fragy_end: i32,
    ) {
        let fplane = &self.fplanes[pli];
        let nhfrags = fplane.nhfrags as isize;
        let fragi_top = fplane.froffset;
        let fragi_bot = fragi_top + fplane.nfrags;
        let mut fragi0 = fragi_top + fragy0 as isize * nhfrags;
        let fragi0_end = fragi0 + (fragy_end - fragy0) as isize * nhfrags;
        let ystride = self.ref_ystride[pli] as isize;
        let frags = &self.frags;
        // The following loops are constructed somewhat non-intuitively on purpose. The
        // main idea is: if a block boundary has at least one coded fragment on it, the
        // filter is applied to it. However, the order that the filters are applied in
        // matters, and VP3 chose the somewhat strange ordering used below.
        while fragi0 < fragi0_end {
            let mut fragi = fragi0;
            let fragi_end = fragi + nhfrags;
            while fragi < fragi_end {
                if frags[fragi as usize].coded {
                    let at = self.frag_buf_offs[fragi as usize];
                    if fragi > fragi0 {
                        loop_filter_h(frame, at, ystride, bv);
                    }
                    if fragi0 > fragi_top {
                        loop_filter_v(frame, at, ystride, bv);
                    }
                    if fragi + 1 < fragi_end && !frags[fragi as usize + 1].coded {
                        loop_filter_h(frame, at + 8, ystride, bv);
                    }
                    if fragi + nhfrags < fragi_bot && !frags[(fragi + nhfrags) as usize].coded {
                        loop_filter_v(frame, at + (ystride << 3), ystride, bv);
                    }
                }
                fragi += 1;
            }
            fragi0 += nhfrags;
        }
    }

    /// `th_granule_frame`.
    pub(crate) fn granule_frame(&self, granpos: i64) -> i64 {
        self.info.granule_frame(granpos)
    }

    /// `th_granule_time`.
    pub(crate) fn granule_time(&self, granpos: i64) -> f64 {
        self.info.granule_time(granpos)
    }
}

/// The filter's correction for a value `f`: the bounding values array computes
/// `OC_CLAMPI(OC_MINI(-_2flimit-f,0),f,OC_MAXI(_2flimit-f,0))` where `_2flimit`
/// is twice the loop filter limit. For four `u8` samples `f` is in `-1020..=1020`,
/// so `127 + ((f + 4) >> 3)` is always in `0..=255`.
#[inline(always)]
fn bound(bv: &[i32; 256], f: i32) -> i32 {
    bv[(127 + ((f + 4) >> 3)) as usize & 0xFF]
}

fn loop_filter_h(frame: &mut [u8], pix: isize, ystride: isize, bv: &[i32; 256]) {
    let mut pix = pix - 2;
    for _ in 0..8 {
        let p = &mut frame[pix as usize..pix as usize + 4];
        let f = i32::from(p[0]) - i32::from(p[3]) + 3 * (i32::from(p[2]) - i32::from(p[1]));
        let f = bound(bv, f);
        p[1] = clamp255(i32::from(p[1]) + f);
        p[2] = clamp255(i32::from(p[2]) - f);
        pix += ystride;
    }
}

fn loop_filter_v(frame: &mut [u8], pix: isize, ystride: isize, bv: &[i32; 256]) {
    if ystride <= -8 {
        let s = (-ystride) as usize;
        let base = (pix + ystride) as usize;
        let sub = &mut frame[base..base + 3 * s + 8];
        let (r3, rest) = sub.split_at_mut(s);
        let (r2, rest) = rest.split_at_mut(s);
        let (r1, r0) = rest.split_at_mut(s);
        let p3 = &r3[..8];
        let p2 = &mut r2[..8];
        let p1 = &mut r1[..8];
        let p0 = &r0[..8];
        for x in 0..8 {
            let f = i32::from(p0[x]) - i32::from(p3[x]) + 3 * (i32::from(p2[x]) - i32::from(p1[x]));
            let f = bound(bv, f);
            p1[x] = clamp255(i32::from(p1[x]) + f);
            p2[x] = clamp255(i32::from(p2[x]) - f);
        }
    } else if ystride >= 8 {
        let s = ystride as usize;
        let base = (pix - 2 * ystride) as usize;
        let sub = &mut frame[base..base + 3 * s + 8];
        let (r0, rest) = sub.split_at_mut(s);
        let (r1, rest) = rest.split_at_mut(s);
        let (r2, r3) = rest.split_at_mut(s);
        let p0 = &r0[..8];
        let p1 = &mut r1[..8];
        let p2 = &mut r2[..8];
        let p3 = &r3[..8];
        for x in 0..8 {
            let f = i32::from(p0[x]) - i32::from(p3[x]) + 3 * (i32::from(p2[x]) - i32::from(p1[x]));
            let f = bound(bv, f);
            p1[x] = clamp255(i32::from(p1[x]) + f);
            p2[x] = clamp255(i32::from(p2[x]) - f);
        }
    } else {
        let pix = pix - ystride * 2;
        for x in 0..8 {
            let at = |row: isize| (pix + ystride * row + x) as usize;
            let f = i32::from(frame[at(0)]) - i32::from(frame[at(3)])
                + 3 * (i32::from(frame[at(2)]) - i32::from(frame[at(1)]));
            let f = bound(bv, f);
            frame[at(1)] = clamp255(i32::from(frame[at(1)]) + f);
            frame[at(2)] = clamp255(i32::from(frame[at(2)]) - f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn state(pixel_fmt: crate::PixelFmt) -> State {
        let info = Info {
            frame_width: 64,
            frame_height: 48,
            pic_width: 64,
            pic_height: 48,
            pixel_fmt,
            ..Info::new()
        };
        State::new(&info).unwrap()
    }

    /// The tables of `oc_state_get_mv_offsets` against the arithmetic they stand
    /// for: a motion vector's whole part, towards zero, and whether it has a
    /// fraction.
    #[test]
    fn mv_offsets() {
        for (fmt, xprec, yprec) in [
            (crate::PixelFmt::Pf420, 2, 2),
            (crate::PixelFmt::Pf422, 2, 1),
            (crate::PixelFmt::Pf444, 1, 1),
        ] {
            let state = state(fmt);
            for pli in 0..3 {
                let (xdiv, ydiv) = if pli == 0 {
                    (2, 2)
                } else {
                    (2 * xprec, 2 * yprec)
                };
                let ystride = state.ref_ystride[pli] as isize;
                for dy in -31..=31i32 {
                    for dx in -31..=31i32 {
                        let offs = (dy / ydiv) as isize * ystride + (dx / xdiv) as isize;
                        let second = if dx % xdiv != 0 || dy % ydiv != 0 {
                            let x2 = if dx % xdiv != 0 { dx.signum() } else { 0 };
                            let y2 = if dy % ydiv != 0 { dy.signum() } else { 0 };
                            Some(offs + y2 as isize * ystride + x2 as isize)
                        } else {
                            None
                        };
                        assert_eq!(
                            state.get_mv_offsets(pli, dx, dy),
                            (offs, second),
                            "{fmt:?} plane {pli} ({dx}, {dy})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn frames_of_every_format() {
        for (fmt, cw, ch) in [
            (crate::PixelFmt::Pf420, 4, 3),
            (crate::PixelFmt::Rsvd, 8, 3),
            (crate::PixelFmt::Pf422, 4, 6),
            (crate::PixelFmt::Pf444, 8, 6),
        ] {
            let state = state(fmt);
            assert_eq!((state.fplanes[0].nhfrags, state.fplanes[0].nvfrags), (8, 6));
            assert_eq!(
                (state.fplanes[1].nhfrags, state.fplanes[1].nvfrags),
                (cw, ch),
                "{fmt:?}"
            );
            assert_eq!(state.nfrags, 48 + 2 * (cw * ch) as isize);
            // Every fragment is in exactly one macro block.
            let mut seen = vec![0; state.nfrags as usize];
            for (mbi, map) in state.mb_maps.iter().enumerate() {
                if state.mb_modes[mbi] == OC_MODE_INVALID {
                    continue;
                }
                for &fragi in map.iter().flatten().filter(|&&fragi| fragi >= 0) {
                    seen[fragi as usize] += 1;
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{fmt:?}");
        }
    }

    #[test]
    fn frames_that_cannot_be() {
        let good = Info {
            frame_width: 64,
            frame_height: 48,
            pic_width: 64,
            pic_height: 48,
            ..Info::new()
        };
        assert!(State::new(&good).is_ok());
        for bad in [
            Info {
                frame_width: 60,
                ..good.clone()
            },
            Info {
                frame_height: 0,
                ..good.clone()
            },
            Info {
                frame_width: 0x10_0000,
                ..good.clone()
            },
            Info {
                pic_width: 65,
                ..good.clone()
            },
            Info {
                pic_y: 1,
                ..good.clone()
            },
            Info {
                colorspace: 3,
                ..good.clone()
            },
            // Wrapping-addition / wrapping-subtraction bypasses that previously slipped past:
            Info {
                pic_x: 10,
                pic_width: u32::MAX - 5,
                ..good.clone()
            },
            Info {
                pic_y: 10,
                pic_height: u32::MAX - 5,
                ..good.clone()
            },
            Info {
                pic_y: u32::MAX,
                pic_height: 1,
                ..good.clone()
            },
        ] {
            assert_eq!(State::new(&bad).err(), Some(TH_EINVAL));
        }
        // A granule shift that cannot be is set to the greatest that can.
        let odd = State::new(&Info {
            keyframe_granule_shift: 40,
            ..good.clone()
        })
        .unwrap();
        assert_eq!(odd.info.keyframe_granule_shift, 31);
    }

    #[test]
    fn layout_32bit_overflow_returns_efault() {
        let max_32bit_isize = i32::MAX as usize;
        // 65536x65536 overflows 32-bit `yplane_sz` / `ref_frame_sz` (`isize::MAX`).
        let huge_32 = Info {
            frame_width: 65_536,
            frame_height: 65_536,
            pic_width: 65_536,
            pic_height: 65_536,
            pixel_fmt: crate::PixelFmt::Pf444,
            ..Info::new()
        };
        assert_eq!(
            compute_layout(&huge_32, max_32bit_isize).err(),
            Some(TH_EFAULT)
        );

        // Spec upper limit 1048560x1048560 fails cleanly with TH_EFAULT on both 32-bit and 64-bit.
        let spec_max = Info {
            frame_width: 1_048_560,
            frame_height: 1_048_560,
            pic_width: 1_048_560,
            pic_height: 1_048_560,
            pixel_fmt: crate::PixelFmt::Pf444,
            ..Info::new()
        };
        assert_eq!(
            compute_layout(&spec_max, max_32bit_isize).err(),
            Some(TH_EFAULT)
        );
        assert_eq!(State::new(&spec_max).err(), Some(TH_EFAULT));
    }
}
