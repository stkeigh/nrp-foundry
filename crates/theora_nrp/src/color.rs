//! Cropped picture extraction and ITU-R BT.601 / BT.709 studio- and full-swing
//! Y'CbCr-to-RGB conversion (Theora Specification section 4.3).

use crate::info::{Info, TH_CS_ITU_REC_470BG, TH_CS_ITU_REC_470M};
use crate::internal::clamp255;
use crate::{TheoraError, YCbCrBuffer};

/// Y'CbCr-to-RGB colour matrix and input sample excursion.
///
/// Theora streams carry [`TH_CS_ITU_REC_470M`](crate::TH_CS_ITU_REC_470M),
/// [`TH_CS_ITU_REC_470BG`](crate::TH_CS_ITU_REC_470BG), or
/// [`TH_CS_UNSPECIFIED`](crate::TH_CS_UNSPECIFIED) in [`Info::colorspace`]. Use
/// [`ColorMatrix::for_info`] to pick the standard studio-swing matrix for a
/// stream's colour space and display resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorMatrix {
    /// ITU-R BT.601 (`Kr = 0.299`, `Kb = 0.114`) with studio-swing input
    /// (`Y' in [16, 235]`, `Cb, Cr in [16, 240]`).
    #[default]
    Bt601Studio,
    /// ITU-R BT.601 (`Kr = 0.299`, `Kb = 0.114`) with full-swing input
    /// (`Y', Cb, Cr in [0, 255]`).
    Bt601Full,
    /// ITU-R BT.709 (`Kr = 0.2126`, `Kb = 0.0722`) with studio-swing input
    /// (`Y' in [16, 235]`, `Cb, Cr in [16, 240]`).
    Bt709Studio,
    /// ITU-R BT.709 (`Kr = 0.2126`, `Kb = 0.0722`) with full-swing input
    /// (`Y', Cb, Cr in [0, 255]`).
    Bt709Full,
}

impl ColorMatrix {
    /// Selects the standard studio-swing colour matrix for a Theora stream's
    /// [`Info`] header:
    ///
    /// - [`TH_CS_ITU_REC_470M`] and [`TH_CS_ITU_REC_470BG`] always select
    ///   [`ColorMatrix::Bt601Studio`] (Theora Specification sections 4.3.1–4.3.2).
    /// - When `colorspace` is [`TH_CS_UNSPECIFIED`](crate::TH_CS_UNSPECIFIED) (or
    ///   any other value), HD pictures (`width >= 1280` or `height >= 720`) select
    ///   [`ColorMatrix::Bt709Studio`], and SD pictures (`< 1280` and `< 720`)
    ///   select [`ColorMatrix::Bt601Studio`].
    #[must_use]
    pub const fn for_info(info: &Info) -> Self {
        match info.colorspace {
            TH_CS_ITU_REC_470M | TH_CS_ITU_REC_470BG => Self::Bt601Studio,
            _ => {
                let width = if info.pic_width > 0 {
                    info.pic_width
                } else {
                    info.frame_width
                };
                let height = if info.pic_height > 0 {
                    info.pic_height
                } else {
                    info.frame_height
                };
                if width >= 1280 || height >= 720 {
                    Self::Bt709Studio
                } else {
                    Self::Bt601Studio
                }
            }
        }
    }

    #[inline]
    const fn tables(self) -> &'static ColorTables {
        match self {
            Self::Bt601Studio => &BT601_STUDIO,
            Self::Bt601Full => &BT601_FULL,
            Self::Bt709Studio => &BT709_STUDIO,
            Self::Bt709Full => &BT709_FULL,
        }
    }
}

struct ColorTables {
    y: [i32; 256],
    cr_to_r: [i32; 256],
    cb_to_g: [i32; 256],
    cr_to_g: [i32; 256],
    cb_to_b: [i32; 256],
}

const fn build_y_studio() -> [i32; 256] {
    let mut table = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as i32 - 16) * 76_309 + 32_768;
        i += 1;
    }
    table
}

const fn build_y_full() -> [i32; 256] {
    let mut table = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as i32) * 65_536 + 32_768;
        i += 1;
    }
    table
}

const fn build_chroma(factor: i32) -> [i32; 256] {
    let mut table = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as i32 - 128) * factor;
        i += 1;
    }
    table
}

/// ITU-R BT.601 studio-swing (`Y' in [16, 235]`, `Cb, Cr in [16, 240]`):
/// - `Y`: `((Y' - 16) * 76_309 + 32_768)` (`255 / 219 * 65_536 ~= 76_309`)
/// - `Cr -> R`: `(Cr - 128) * 104_597` (`255 / 224 * 1.402 * 65_536`)
/// - `Cb -> G`: `(Cb - 128) * -25_675` (`-255 / 224 * 1.772 * (0.114 / 0.587) * 65_536`)
/// - `Cr -> G`: `(Cr - 128) * -53_279` (`-255 / 224 * 1.402 * (0.299 / 0.587) * 65_536`)
/// - `Cb -> B`: `(Cb - 128) * 132_201` (`255 / 224 * 1.772 * 65_536`)
static BT601_STUDIO: ColorTables = ColorTables {
    y: build_y_studio(),
    cr_to_r: build_chroma(104_597),
    cb_to_g: build_chroma(-25_675),
    cr_to_g: build_chroma(-53_279),
    cb_to_b: build_chroma(132_201),
};

/// ITU-R BT.601 full-swing (`Y', Cb, Cr in [0, 255]`):
/// - `Cr -> R`: `1.402 * 65_536 ~= 91_881`
/// - `Cb -> G`: `-1.772 * (0.114 / 0.587) * 65_536 ~= -22_553`
/// - `Cr -> G`: `-1.402 * (0.299 / 0.587) * 65_536 ~= -46_802`
/// - `Cb -> B`: `1.772 * 65_536 ~= 116_130`
static BT601_FULL: ColorTables = ColorTables {
    y: build_y_full(),
    cr_to_r: build_chroma(91_881),
    cb_to_g: build_chroma(-22_553),
    cr_to_g: build_chroma(-46_802),
    cb_to_b: build_chroma(116_130),
};

/// ITU-R BT.709 studio-swing (`Y' in [16, 235]`, `Cb, Cr in [16, 240]`):
/// - `Cr -> R`: `255 / 224 * 1.5748 * 65_536 ~= 117_489`
/// - `Cb -> G`: `-255 / 224 * 1.8556 * (0.0722 / 0.7152) * 65_536 ~= -13_975`
/// - `Cr -> G`: `-255 / 224 * 1.5748 * (0.2126 / 0.7152) * 65_536 ~= -34_925`
/// - `Cb -> B`: `255 / 224 * 1.8556 * 65_536 ~= 138_439`
static BT709_STUDIO: ColorTables = ColorTables {
    y: build_y_studio(),
    cr_to_r: build_chroma(117_489),
    cb_to_g: build_chroma(-13_975),
    cr_to_g: build_chroma(-34_925),
    cb_to_b: build_chroma(138_439),
};

/// ITU-R BT.709 full-swing (`Y', Cb, Cr in [0, 255]`):
/// - `Cr -> R`: `1.5748 * 65_536 ~= 103_206`
/// - `Cb -> G`: `-1.8556 * (0.0722 / 0.7152) * 65_536 ~= -12_276`
/// - `Cr -> G`: `-1.5748 * (0.2126 / 0.7152) * 65_536 ~= -30_679`
/// - `Cb -> B`: `1.8556 * 65_536 ~= 121_609`
static BT709_FULL: ColorTables = ColorTables {
    y: build_y_full(),
    cr_to_r: build_chroma(103_206),
    cb_to_g: build_chroma(-12_276),
    cr_to_g: build_chroma(-30_679),
    cb_to_b: build_chroma(121_609),
};

#[inline(always)]
fn write_pixel<const BPP: usize, const R: usize, const G: usize, const B: usize>(
    dst: &mut [u8],
    y_table: &[i32; 256],
    y: u8,
    dr: i32,
    dg: i32,
    db: i32,
) {
    let yv = y_table[usize::from(y)];
    dst[R] = clamp255((yv + dr) >> 16);
    dst[G] = clamp255((yv + dg) >> 16);
    dst[B] = clamp255((yv + db) >> 16);
    if BPP == 4 {
        dst[3] = 255;
    }
}

/// Converts the cropped picture region `(pic_x, top_pic_y, pic_width, pic_height)`
/// of `planes` into packed RGB / RGBA / BGRA pixels using [`ColorMatrix::Bt601Studio`].
pub(crate) fn convert_picture<const BPP: usize, const R: usize, const G: usize, const B: usize>(
    planes: &YCbCrBuffer<'_>,
    pixel_fmt: usize,
    pic_x: u32,
    top_pic_y: u32,
    pic_width: u32,
    pic_height: u32,
    out: &mut [u8],
    stride: usize,
) -> Result<(), TheoraError> {
    convert_picture_with_matrix::<BPP, R, G, B>(
        planes,
        pixel_fmt,
        pic_x,
        top_pic_y,
        pic_width,
        pic_height,
        out,
        stride,
        ColorMatrix::Bt601Studio,
    )
}

/// Converts the cropped picture region `(pic_x, top_pic_y, pic_width, pic_height)`
/// of `planes` into packed RGB / RGBA / BGRA pixels using `matrix`.
#[allow(clippy::similar_names)]
pub(crate) fn convert_picture_with_matrix<
    const BPP: usize,
    const R: usize,
    const G: usize,
    const B: usize,
>(
    planes: &YCbCrBuffer<'_>,
    pixel_fmt: usize,
    pic_x: u32,
    top_pic_y: u32,
    pic_width: u32,
    pic_height: u32,
    out: &mut [u8],
    stride: usize,
    matrix: ColorMatrix,
) -> Result<(), TheoraError> {
    let hdec = usize::from(pixel_fmt & 1 == 0);
    let vdec = usize::from(pixel_fmt & 2 == 0);
    convert_region::<BPP, R, G, B>(
        planes,
        hdec,
        vdec,
        pic_x as usize,
        top_pic_y as usize,
        pic_width as usize,
        pic_height as usize,
        out,
        stride,
        matrix.tables(),
    )
}

#[allow(clippy::similar_names)]
fn convert_region<const BPP: usize, const R: usize, const G: usize, const B: usize>(
    planes: &YCbCrBuffer<'_>,
    hdec: usize,
    vdec: usize,
    fx0: usize,
    fy0: usize,
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    tables: &ColorTables,
) -> Result<(), TheoraError> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let min_stride = width.checked_mul(BPP).ok_or(TheoraError::InvalidArgument)?;
    if stride < min_stride {
        return Err(TheoraError::InvalidArgument);
    }
    let needed = (height - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(min_stride))
        .ok_or(TheoraError::InvalidArgument)?;
    if out.len() < needed {
        return Err(TheoraError::InvalidArgument);
    }

    let y_plane = &planes[0];
    let cb_plane = &planes[1];
    let cr_plane = &planes[2];
    let y_stride = usize::try_from(y_plane.stride).map_err(|_| TheoraError::InvalidArgument)?;
    let cb_stride = usize::try_from(cb_plane.stride).map_err(|_| TheoraError::InvalidArgument)?;
    let cr_stride = usize::try_from(cr_plane.stride).map_err(|_| TheoraError::InvalidArgument)?;

    // Validate input plane slice bounds up front.
    let y_last_row = fy0
        .checked_add(height - 1)
        .ok_or(TheoraError::InvalidArgument)?;
    let y_row_end = fx0.checked_add(width).ok_or(TheoraError::InvalidArgument)?;
    let y_needed = y_last_row
        .checked_mul(y_stride)
        .and_then(|n| n.checked_add(y_row_end))
        .ok_or(TheoraError::InvalidArgument)?;
    if y_plane.data.len() < y_needed {
        return Err(TheoraError::InvalidArgument);
    }

    let c_last_row = y_last_row >> vdec;
    let c_row_end = (y_row_end - 1)
        .checked_shr(hdec as u32)
        .unwrap_or(0)
        .checked_add(1)
        .ok_or(TheoraError::InvalidArgument)?;
    let cb_needed = c_last_row
        .checked_mul(cb_stride)
        .and_then(|n| n.checked_add(c_row_end))
        .ok_or(TheoraError::InvalidArgument)?;
    let cr_needed = c_last_row
        .checked_mul(cr_stride)
        .and_then(|n| n.checked_add(c_row_end))
        .ok_or(TheoraError::InvalidArgument)?;
    if cb_plane.data.len() < cb_needed || cr_plane.data.len() < cr_needed {
        return Err(TheoraError::InvalidArgument);
    }

    for py in 0..height {
        let fy = fy0 + py;
        let cy = fy >> vdec;
        let y_row = &y_plane.data[fy * y_stride + fx0..fy * y_stride + fx0 + width];
        let cb_row = &cb_plane.data[cy * cb_stride..];
        let cr_row = &cr_plane.data[cy * cr_stride..];
        let dst_row = &mut out[py * stride..py * stride + min_stride];

        if hdec == 0 {
            let cb_sub = &cb_row[fx0..fx0 + width];
            let cr_sub = &cr_row[fx0..fx0 + width];
            for px in 0..width {
                let cb = usize::from(cb_sub[px]);
                let cr = usize::from(cr_sub[px]);
                write_pixel::<BPP, R, G, B>(
                    &mut dst_row[px * BPP..px * BPP + BPP],
                    &tables.y,
                    y_row[px],
                    tables.cr_to_r[cr],
                    tables.cb_to_g[cb] + tables.cr_to_g[cr],
                    tables.cb_to_b[cb],
                );
            }
        } else {
            let mut px = 0usize;
            let mut cx = fx0 >> 1;
            // If `pic_x` is odd, the first luma pixel sits on the right half of `cx`.
            if fx0 & 1 != 0 {
                let cb = usize::from(cb_row[cx]);
                let cr = usize::from(cr_row[cx]);
                write_pixel::<BPP, R, G, B>(
                    &mut dst_row[..BPP],
                    &tables.y,
                    y_row[0],
                    tables.cr_to_r[cr],
                    tables.cb_to_g[cb] + tables.cr_to_g[cr],
                    tables.cb_to_b[cb],
                );
                px = 1;
                cx += 1;
            }
            let pairs = (width - px) >> 1;
            let cb_sub = &cb_row[cx..cx + pairs];
            let cr_sub = &cr_row[cx..cx + pairs];
            for i in 0..pairs {
                let cb = usize::from(cb_sub[i]);
                let cr = usize::from(cr_sub[i]);
                let dr = tables.cr_to_r[cr];
                let dg = tables.cb_to_g[cb] + tables.cr_to_g[cr];
                let db = tables.cb_to_b[cb];
                let out_pair = &mut dst_row[px * BPP..px * BPP + 2 * BPP];
                write_pixel::<BPP, R, G, B>(&mut out_pair[..BPP], &tables.y, y_row[px], dr, dg, db);
                write_pixel::<BPP, R, G, B>(
                    &mut out_pair[BPP..2 * BPP],
                    &tables.y,
                    y_row[px + 1],
                    dr,
                    dg,
                    db,
                );
                px += 2;
            }
            if px < width {
                let cb = usize::from(cb_row[cx + pairs]);
                let cr = usize::from(cr_row[cx + pairs]);
                write_pixel::<BPP, R, G, B>(
                    &mut dst_row[px * BPP..px * BPP + BPP],
                    &tables.y,
                    y_row[px],
                    tables.cr_to_r[cr],
                    tables.cb_to_g[cb] + tables.cr_to_g[cr],
                    tables.cb_to_b[cb],
                );
            }
        }
    }
    Ok(())
}

fn infer_planes_geometry(
    planes: &YCbCrBuffer<'_>,
) -> Result<(usize, usize, usize, usize), TheoraError> {
    let y = &planes[0];
    let cb = &planes[1];
    let cr = &planes[2];
    if y.width < 0 || y.height < 0 || cb.width < 0 || cb.height < 0 || cr.width < 0 || cr.height < 0
    {
        return Err(TheoraError::InvalidArgument);
    }
    let yw = y.width as usize;
    let yh = y.height as usize;
    if yw == 0 || yh == 0 {
        return Ok((0, 0, 0, 0));
    }
    if cb.width != cr.width || cb.height != cr.height {
        return Err(TheoraError::InvalidArgument);
    }
    let cw = cb.width as usize;
    let ch = cb.height as usize;
    let hdec = if cw == yw {
        0
    } else if cw == yw.div_ceil(2) {
        1
    } else {
        return Err(TheoraError::InvalidArgument);
    };
    let vdec = if ch == yh {
        0
    } else if ch == yh.div_ceil(2) {
        1
    } else {
        return Err(TheoraError::InvalidArgument);
    };
    Ok((yw, yh, hdec, vdec))
}

/// Converts planar 4:2:0, 4:2:2, or 4:4:4 `planes` into packed 24-bit RGB
/// (`[R, G, B]`) using ITU-R BT.601 studio-swing lookup tables
/// ([`ColorMatrix::Bt601Studio`]).
///
/// Chroma subsampling is inferred from the dimensions of `planes[1]` and
/// `planes[2]` relative to `planes[0]`.
///
/// # Errors
///
/// Returns [`TheoraError::InvalidArgument`] if plane dimensions, strides, or
/// buffer slices are inconsistent or if `stride < width * 3` or `out` is too
/// small.
pub fn ycbcr_to_rgb(
    planes: &YCbCrBuffer<'_>,
    out: &mut [u8],
    stride: usize,
) -> Result<(), TheoraError> {
    ycbcr_to_rgb_matrix(planes, out, stride, ColorMatrix::Bt601Studio)
}

/// Converts planar 4:2:0, 4:2:2, or 4:4:4 `planes` into packed 32-bit RGBA
/// (`[R, G, B, 255]`) using ITU-R BT.601 studio-swing lookup tables
/// ([`ColorMatrix::Bt601Studio`]).
///
/// Chroma subsampling is inferred from the dimensions of `planes[1]` and
/// `planes[2]` relative to `planes[0]`.
///
/// # Errors
///
/// Returns [`TheoraError::InvalidArgument`] if plane dimensions, strides, or
/// buffer slices are inconsistent or if `stride < width * 4` or `out` is too
/// small.
pub fn ycbcr_to_rgba(
    planes: &YCbCrBuffer<'_>,
    out: &mut [u8],
    stride: usize,
) -> Result<(), TheoraError> {
    ycbcr_to_rgba_matrix(planes, out, stride, ColorMatrix::Bt601Studio)
}

/// Converts planar 4:2:0, 4:2:2, or 4:4:4 `planes` into packed 32-bit BGRA
/// (`[B, G, R, 255]`) using ITU-R BT.601 studio-swing lookup tables
/// ([`ColorMatrix::Bt601Studio`]).
///
/// Chroma subsampling is inferred from the dimensions of `planes[1]` and
/// `planes[2]` relative to `planes[0]`.
///
/// # Errors
///
/// Returns [`TheoraError::InvalidArgument`] if plane dimensions, strides, or
/// buffer slices are inconsistent or if `stride < width * 4` or `out` is too
/// small.
pub fn ycbcr_to_bgra(
    planes: &YCbCrBuffer<'_>,
    out: &mut [u8],
    stride: usize,
) -> Result<(), TheoraError> {
    ycbcr_to_bgra_matrix(planes, out, stride, ColorMatrix::Bt601Studio)
}

/// Converts planar 4:2:0, 4:2:2, or 4:4:4 `planes` into packed 24-bit RGB
/// (`[R, G, B]`) using the specified [`ColorMatrix`].
///
/// # Errors
///
/// Returns [`TheoraError::InvalidArgument`] if plane dimensions, strides, or
/// buffer slices are inconsistent or if `stride < width * 3` or `out` is too
/// small.
pub fn ycbcr_to_rgb_matrix(
    planes: &YCbCrBuffer<'_>,
    out: &mut [u8],
    stride: usize,
    matrix: ColorMatrix,
) -> Result<(), TheoraError> {
    let (w, h, hdec, vdec) = infer_planes_geometry(planes)?;
    convert_region::<3, 0, 1, 2>(planes, hdec, vdec, 0, 0, w, h, out, stride, matrix.tables())
}

/// Converts planar 4:2:0, 4:2:2, or 4:4:4 `planes` into packed 32-bit RGBA
/// (`[R, G, B, 255]`) using the specified [`ColorMatrix`].
///
/// # Errors
///
/// Returns [`TheoraError::InvalidArgument`] if plane dimensions, strides, or
/// buffer slices are inconsistent or if `stride < width * 4` or `out` is too
/// small.
pub fn ycbcr_to_rgba_matrix(
    planes: &YCbCrBuffer<'_>,
    out: &mut [u8],
    stride: usize,
    matrix: ColorMatrix,
) -> Result<(), TheoraError> {
    let (w, h, hdec, vdec) = infer_planes_geometry(planes)?;
    convert_region::<4, 0, 1, 2>(planes, hdec, vdec, 0, 0, w, h, out, stride, matrix.tables())
}

/// Converts planar 4:2:0, 4:2:2, or 4:4:4 `planes` into packed 32-bit BGRA
/// (`[B, G, R, 255]`) using the specified [`ColorMatrix`].
///
/// # Errors
///
/// Returns [`TheoraError::InvalidArgument`] if plane dimensions, strides, or
/// buffer slices are inconsistent or if `stride < width * 4` or `out` is too
/// small.
pub fn ycbcr_to_bgra_matrix(
    planes: &YCbCrBuffer<'_>,
    out: &mut [u8],
    stride: usize,
    matrix: ColorMatrix,
) -> Result<(), TheoraError> {
    let (w, h, hdec, vdec) = infer_planes_geometry(planes)?;
    convert_region::<4, 2, 1, 0>(planes, hdec, vdec, 0, 0, w, h, out, stride, matrix.tables())
}
