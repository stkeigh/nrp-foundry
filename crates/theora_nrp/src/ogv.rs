//! High-level `.ogv` demultiplexing Theora video decoder built on
//! [`ogg_nrp::OggDemuxer`] and pull-based [`OgvReader`] with keyframe seeking.

use crate::color::ColorMatrix;
#[cfg(feature = "std")]
use crate::color::{convert_picture, convert_picture_with_matrix};
use crate::decode::DecCtx;
use crate::info::{Comment, Info, SetupInfo, decode_headerin};
#[cfg(feature = "std")]
use crate::{ImgPlane, packet_iskeyframe};
use crate::{TH_DUPFRAME, TheoraError, YCbCrBuffer};
#[cfg(feature = "std")]
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use ogg_nrp::{OggDemuxer, Packet, PacketOut};

#[cfg(feature = "std")]
const READ_CHUNK_SIZE: usize = 8192;

fn is_theora_header_packet(bytes: &[u8]) -> bool {
    bytes.len() >= 7 && matches!(bytes[0], 0x80..=0x82) && &bytes[1..7] == b"theora"
}

/// An event produced by [`OgvDecoder::next_event`] and [`OgvReader::next_event`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OgvEvent<'a> {
    /// All three Theora headers (`0x80` identification, `0x81` comment, and
    /// `0x82` setup) have been parsed and the [`DecCtx`] video decoder is now
    /// initialized.
    Headers {
        /// The stream's video parameters.
        info: &'a Info,
        /// The stream's vendor string and user comments.
        comment: &'a Comment,
    },
    /// A Theora video data packet was decoded into a frame.
    VideoFrame {
        /// The full encoded Y'CbCr frame planes (as from [`DecCtx::ycbcr_out`]).
        ycbcr: YCbCrBuffer<'a>,
        /// The decoded frame's granule position.
        granulepos: i64,
        /// The 0-based frame index (`Info::granule_frame(granulepos)`).
        frame: i64,
        /// The end time of the frame in seconds (`Info::granule_time(granulepos)`).
        time: f64,
        /// `true` when the packet was a 0-byte dropped frame ([`TH_DUPFRAME`]),
        /// leaving the picture unchanged from the previous frame.
        duplicate: bool,
    },
    /// A packet from a non-Theora, non-Skeleton sibling logical stream (such as
    /// a Vorbis audio stream), yielded in container order so callers can pass it
    /// directly to an audio or subtitle decoder.
    Packet {
        /// Logical stream serial number (`ogg_nrp::Page::serialno`).
        serialno: i32,
        /// The demuxed Ogg packet.
        packet: Packet<'a>,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum OgvStep {
    Headers,
    Video {
        granulepos: i64,
        frame: i64,
        time: f64,
        duplicate: bool,
    },
    Sibling {
        serialno: i32,
        b_o_s: i64,
        e_o_s: i64,
        granulepos: i64,
        packetno: i64,
    },
}

/// A high-level `.ogv` container demuxer and Theora video decoder.
///
/// `OgvDecoder` wraps [`ogg_nrp::OggDemuxer`] and [`DecCtx`] to:
/// - discover the primary Theora stream and unpack its three headers,
/// - silently skip Ogg Skeleton (`fishead\0` / `fisbone\0`) metadata streams,
/// - synchronize the decoder's granule position whenever a video packet carries
///   `granulepos >= 0` and decode video frames, and
/// - yield packets belonging to sibling elementary streams (such as Vorbis audio)
///   as [`OgvEvent::Packet`].
#[derive(Debug)]
pub struct OgvDecoder {
    demux: OggDemuxer,
    theora_serial: Option<i32>,
    theora_eos: bool,
    skip_duplicate_headers: bool,
    skeleton_serials: Vec<i32>,
    info: Info,
    comment: Comment,
    setup: Option<SetupInfo>,
    decoder: Option<DecCtx>,
    max_pixels: Option<u64>,
    pp_level: i32,
    sibling_buf: Vec<u8>,
}

impl Default for OgvDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OgvDecoder {
    /// Creates a new `.ogv` demuxing decoder with no custom frame-size cap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            demux: OggDemuxer::new(),
            theora_serial: None,
            theora_eos: false,
            skip_duplicate_headers: false,
            skeleton_serials: Vec::new(),
            info: Info::new(),
            comment: Comment::new(),
            setup: None,
            decoder: None,
            max_pixels: None,
            pp_level: 0,
            sibling_buf: Vec::new(),
        }
    }

    /// Creates a new `.ogv` demuxing decoder that refuses to allocate a Theora
    /// decoder if `frame_width * frame_height > max_pixels`.
    #[must_use]
    pub fn with_max_pixels(max_pixels: u64) -> Self {
        Self {
            max_pixels: Some(max_pixels),
            ..Self::new()
        }
    }

    /// Appends raw `.ogv` container bytes to the internal [`OggDemuxer`].
    /// Returns `0` on success, or `-1` if `bytes` exceeds the sync buffer limit.
    pub fn write(&mut self, bytes: &[u8]) -> i32 {
        self.demux.write(bytes)
    }

    /// Exposes a mutable slice of at least `size` bytes at the end of the
    /// internal [`OggDemuxer`] buffer, to be followed by [`wrote`](Self::wrote).
    #[must_use]
    pub fn buffer(&mut self, size: usize) -> Option<&mut [u8]> {
        self.demux.buffer(size)
    }

    /// Commits `bytes` bytes written into [`buffer`](Self::buffer). Returns `0`
    /// on success, or `-1` if `bytes` exceeds the available room.
    pub fn wrote(&mut self, bytes: usize) -> i32 {
        self.demux.wrote(bytes)
    }

    /// Reads up to `chunk_size` bytes from `reader` into the internal
    /// [`OggDemuxer`], automatically marking EOF when `Ok(0)` is returned for
    /// `chunk_size > 0`.
    ///
    /// # Errors
    ///
    /// Returns any I/O error reported by `reader`, or an error if `chunk_size`
    /// exceeds the maximum sync buffer capacity.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn read_from<R: std::io::Read>(
        &mut self,
        reader: &mut R,
        chunk_size: usize,
    ) -> std::io::Result<usize> {
        self.demux.read_from(reader, chunk_size)
    }

    /// Marks physical end-of-file on the underlying [`OggDemuxer`].
    pub fn mark_eof(&mut self) {
        self.demux.mark_eof();
    }

    /// Resets buffered container pages and stream states (for example before
    /// seeking to a new file offset), keeping the initialized Theora [`DecCtx`].
    pub fn reset(&mut self) {
        self.demux.reset();
        self.theora_eos = false;
        self.skip_duplicate_headers = self.decoder.is_some();
    }

    /// Returns a shared reference to the underlying [`OggDemuxer`].
    #[must_use]
    pub fn demuxer(&self) -> &OggDemuxer {
        &self.demux
    }

    /// Returns a mutable reference to the underlying [`OggDemuxer`].
    #[must_use]
    pub fn demuxer_mut(&mut self) -> &mut OggDemuxer {
        &mut self.demux
    }

    /// Returns the Ogg stream serial number of the active Theora stream, once
    /// its identification header has been seen.
    #[must_use]
    pub fn theora_serial(&self) -> Option<i32> {
        self.theora_serial
    }

    /// Returns `true` once all three Theora headers have been read and the
    /// [`DecCtx`] video decoder has been allocated.
    #[must_use]
    pub fn headers_ready(&self) -> bool {
        self.decoder.is_some()
    }

    /// Returns the parsed Theora [`Info`] once the identification header has been
    /// unpacked.
    #[must_use]
    pub fn info(&self) -> Option<&Info> {
        (self.info.frame_width > 0).then_some(&self.info)
    }

    /// Returns the parsed Theora [`Comment`] once the comment header has been
    /// unpacked.
    #[must_use]
    pub fn comment(&self) -> Option<&Comment> {
        self.comment.vendor.is_some().then_some(&self.comment)
    }

    /// Returns the parsed Theora [`SetupInfo`] once the setup header has been
    /// unpacked.
    #[must_use]
    pub fn setup(&self) -> Option<&SetupInfo> {
        self.setup.as_ref()
    }

    /// Returns a shared reference to the active [`DecCtx`], if headers are complete.
    #[must_use]
    pub fn decoder(&self) -> Option<&DecCtx> {
        self.decoder.as_ref()
    }

    /// Returns a mutable reference to the active [`DecCtx`], if headers are complete.
    #[must_use]
    pub fn decoder_mut(&mut self) -> Option<&mut DecCtx> {
        self.decoder.as_mut()
    }

    /// Sets the post-processing level (`0..=7`). May be called either before or
    /// after headers are parsed. Returns `0` on success, or [`crate::TH_EINVAL`]
    /// if `pp_level` is out of range.
    #[must_use]
    pub fn set_pplevel(&mut self, pp_level: i32) -> i32 {
        if !(0..=7).contains(&pp_level) {
            return crate::TH_EINVAL;
        }
        self.pp_level = pp_level;
        if let Some(dec) = self.decoder.as_mut() {
            return dec.set_pplevel(pp_level);
        }
        0
    }

    /// Returns `(pic_width, pic_height)` of the cropped display picture once
    /// headers are parsed.
    #[must_use]
    pub fn picture_dimensions(&self) -> Option<(u32, u32)> {
        self.decoder.as_ref().map(DecCtx::picture_dimensions)
    }

    /// Returns a cropped planar Y'CbCr view of the current decoded picture, or
    /// `None` if headers have not yet completed.
    #[must_use]
    pub fn picture_ycbcr(&self) -> Option<YCbCrBuffer<'_>> {
        self.decoder.as_ref().map(DecCtx::picture_ycbcr)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 24-bit RGB (`R, G, B`) using BT.601 studio-swing tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not yet
    /// initialized, if `stride < pic_width * 3`, or if `out` is too small.
    pub fn picture_rgb(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        self.decoder
            .as_ref()
            .ok_or(TheoraError::InvalidArgument)?
            .picture_rgb(out, stride)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit RGBA (`R, G, B, 255`) using BT.601 studio-swing tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not yet
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_rgba(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        self.decoder
            .as_ref()
            .ok_or(TheoraError::InvalidArgument)?
            .picture_rgba(out, stride)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit BGRA (`B, G, R, 255`) using BT.601 studio-swing tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not yet
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_bgra(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        self.decoder
            .as_ref()
            .ok_or(TheoraError::InvalidArgument)?
            .picture_bgra(out, stride)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 24-bit RGB (`R, G, B`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not yet
    /// initialized, if `stride < pic_width * 3`, or if `out` is too small.
    pub fn picture_rgb_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        self.decoder
            .as_ref()
            .ok_or(TheoraError::InvalidArgument)?
            .picture_rgb_with_matrix(out, stride, matrix)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit RGBA (`R, G, B, 255`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not yet
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_rgba_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        self.decoder
            .as_ref()
            .ok_or(TheoraError::InvalidArgument)?
            .picture_rgba_with_matrix(out, stride, matrix)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit BGRA (`B, G, R, 255`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not yet
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_bgra_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        self.decoder
            .as_ref()
            .ok_or(TheoraError::InvalidArgument)?
            .picture_bgra_with_matrix(out, stride, matrix)
    }

    pub(crate) fn next_step(&mut self) -> Result<Option<OgvStep>, TheoraError> {
        loop {
            let Some((serialno, out)) = self.demux.next_packet() else {
                return Ok(None);
            };
            let pkt = match out {
                PacketOut::Packet(pkt) => pkt,
                PacketOut::Hole | PacketOut::NeedData => continue,
            };

            if self.skeleton_serials.contains(&serialno) {
                continue;
            }
            if pkt.bos() && pkt.packet.starts_with(b"fishead\0") {
                self.skeleton_serials.push(serialno);
                continue;
            }
            if Some(serialno) != self.theora_serial && pkt.packet.starts_with(b"fisbone\0") {
                continue;
            }

            // Support chained Ogg Theora streams after EOS (when not rewinding the same serial).
            if self.theora_eos
                && Some(serialno) != self.theora_serial
                && pkt.bos()
                && pkt.packet.starts_with(b"\x80theora")
            {
                self.theora_serial = None;
                self.theora_eos = false;
                self.skip_duplicate_headers = false;
                self.info.clear();
                self.comment.clear();
                self.setup = None;
                self.decoder = None;
            }

            if self.theora_serial.is_none() && pkt.bos() && pkt.packet.starts_with(b"\x80theora") {
                let ret = decode_headerin(&mut self.info, &mut self.comment, &mut self.setup, &pkt);
                if ret < 0 {
                    return Err(TheoraError::from_code(ret).unwrap_or(TheoraError::BadHeader));
                }
                self.theora_serial = Some(serialno);
                if pkt.eos() {
                    self.theora_eos = true;
                }
                continue;
            }

            if Some(serialno) == self.theora_serial {
                if self.decoder.is_some()
                    && self.skip_duplicate_headers
                    && is_theora_header_packet(pkt.packet)
                {
                    if pkt.eos() {
                        self.theora_eos = true;
                    }
                    continue;
                }
                if pkt.eos() {
                    self.theora_eos = true;
                }
                if let Some(dec) = self.decoder.as_mut() {
                    self.skip_duplicate_headers = false;
                    if pkt.granulepos >= 0 {
                        let _ = dec.set_granpos(pkt.granulepos);
                    }
                    let mut granpos = -1;
                    let ret = dec.packetin(&pkt, Some(&mut granpos));
                    if ret < 0 {
                        return Err(TheoraError::from_code(ret).unwrap_or(TheoraError::BadPacket));
                    }
                    let duplicate = ret == TH_DUPFRAME;
                    let frame = dec.granule_frame(granpos);
                    let time = dec.granule_time(granpos);
                    return Ok(Some(OgvStep::Video {
                        granulepos: granpos,
                        frame,
                        time,
                        duplicate,
                    }));
                }

                let ret = decode_headerin(&mut self.info, &mut self.comment, &mut self.setup, &pkt);
                if ret < 0 {
                    return Err(TheoraError::from_code(ret).unwrap_or(TheoraError::BadHeader));
                }
                if ret == 1 {
                    let setup = self.setup.as_ref().ok_or(TheoraError::BadHeader)?;
                    if let Some(max) = self.max_pixels
                        && u64::from(self.info.frame_width) * u64::from(self.info.frame_height)
                            > max
                    {
                        return Err(TheoraError::InvalidArgument);
                    }
                    let mut dec = DecCtx::try_alloc(&self.info, setup)?;
                    if self.pp_level > 0 {
                        let _ = dec.set_pplevel(self.pp_level);
                    }
                    self.decoder = Some(dec);
                    return Ok(Some(OgvStep::Headers));
                }
                continue;
            }

            self.sibling_buf.clear();
            self.sibling_buf.extend_from_slice(pkt.packet);
            return Ok(Some(OgvStep::Sibling {
                serialno,
                b_o_s: pkt.b_o_s,
                e_o_s: pkt.e_o_s,
                granulepos: pkt.granulepos,
                packetno: pkt.packetno,
            }));
        }
    }

    pub(crate) fn event_for_step(&self, step: OgvStep) -> Result<OgvEvent<'_>, TheoraError> {
        match step {
            OgvStep::Headers => Ok(OgvEvent::Headers {
                info: &self.info,
                comment: &self.comment,
            }),
            OgvStep::Video {
                granulepos,
                frame,
                time,
                duplicate,
            } => {
                let ycbcr = self.decoder.as_ref().ok_or(TheoraError::Fault)?.ycbcr_out();
                Ok(OgvEvent::VideoFrame {
                    ycbcr,
                    granulepos,
                    frame,
                    time,
                    duplicate,
                })
            }
            OgvStep::Sibling {
                serialno,
                b_o_s,
                e_o_s,
                granulepos,
                packetno,
            } => Ok(OgvEvent::Packet {
                serialno,
                packet: Packet {
                    packet: &self.sibling_buf,
                    b_o_s,
                    e_o_s,
                    granulepos,
                    packetno,
                },
            }),
        }
    }

    /// Advances demultiplexing and decoding to the next [`OgvEvent`], or returns
    /// `Ok(None)` when more container bytes are needed.
    ///
    /// # Errors
    ///
    /// Returns a [`TheoraError`] if a Theora header or video packet fails to
    /// unpack, if the stream parameters exceed `max_pixels` or are invalid, or
    /// if frame buffer allocation fails. After a [`TheoraError::BadPacket`] on a
    /// damaged video packet, callers may continue calling `next_event` to decode
    /// subsequent packets.
    pub fn next_event(&mut self) -> Result<Option<OgvEvent<'_>>, TheoraError> {
        let Some(step) = self.next_step()? else {
            return Ok(None);
        };
        self.event_for_step(step).map(Some)
    }
}

/// Errors returned by [`OgvReader`] when opening, decoding, or seeking an `.ogv`
/// container stream.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
#[non_exhaustive]
#[derive(Debug)]
pub enum OgvReadError {
    /// An I/O error occurred while reading from or seeking the underlying stream.
    Io(std::io::Error),
    /// A Theora header, packet, or parameter error occurred.
    Theora(TheoraError),
    /// No Theora logical stream was found in the container before end-of-stream.
    NoTheoraStream,
    /// The Ogg container structure was invalid or corrupt during scanning or seeking.
    CorruptStream,
}

#[cfg(feature = "std")]
impl core::fmt::Display for OgvReadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error reading Ogg Theora stream: {err}"),
            Self::Theora(err) => write!(f, "{err}"),
            Self::NoTheoraStream => f.write_str("no Theora video stream found in Ogg container"),
            Self::CorruptStream => f.write_str("corrupt or invalid Ogg container stream"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OgvReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Theora(err) => Some(err),
            Self::NoTheoraStream | Self::CorruptStream => None,
        }
    }
}

#[cfg(feature = "std")]
impl From<std::io::Error> for OgvReadError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(feature = "std")]
impl From<TheoraError> for OgvReadError {
    fn from(err: TheoraError) -> Self {
        Self::Theora(err)
    }
}

#[cfg(feature = "std")]
impl From<ogg_nrp::seek::SeekError> for OgvReadError {
    fn from(err: ogg_nrp::seek::SeekError) -> Self {
        match err {
            ogg_nrp::seek::SeekError::Io(io_err) => Self::Io(io_err),
            ogg_nrp::seek::SeekError::CorruptStream => Self::CorruptStream,
            ogg_nrp::seek::SeekError::StreamNotFound => Self::NoTheoraStream,
        }
    }
}

/// A decoded Theora video frame yielded by [`OgvReader::next_video_frame`].
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedFrame<'a> {
    /// The full encoded Y'CbCr frame planes (as from [`DecCtx::ycbcr_out`]).
    pub ycbcr: YCbCrBuffer<'a>,
    /// The decoded frame's granule position.
    pub granulepos: i64,
    /// The 0-based frame index (`Info::granule_frame(granulepos)`).
    pub frame: i64,
    /// The end time of the frame in seconds (`Info::granule_time(granulepos)`).
    pub time: f64,
    /// `true` when the packet was a 0-byte dropped frame ([`TH_DUPFRAME`]),
    /// leaving the picture unchanged from the previous frame.
    pub duplicate: bool,
    pixel_fmt: usize,
    pic_x: u32,
    top_pic_y: u32,
    pic_width: u32,
    pic_height: u32,
}

#[cfg(feature = "std")]
impl<'a> DecodedFrame<'a> {
    /// Returns `(pic_width, pic_height)` of the cropped display picture.
    #[must_use]
    pub const fn picture_dimensions(&self) -> (u32, u32) {
        (self.pic_width, self.pic_height)
    }

    /// Returns a cropped planar [`YCbCrBuffer`] view restricted to the visible
    /// picture region.
    #[must_use]
    pub fn picture_ycbcr(&self) -> YCbCrBuffer<'a> {
        let pic_w = self.pic_width;
        let pic_h = self.pic_height;
        if pic_w == 0 || pic_h == 0 {
            return self.ycbcr.map(|p| ImgPlane {
                width: 0,
                height: 0,
                stride: p.stride,
                data: &[],
            });
        }
        let hdec = u32::from(self.pixel_fmt & 1 == 0);
        let vdec = u32::from(self.pixel_fmt & 2 == 0);
        let crop_plane = |plane: ImgPlane<'a>, x0: u32, y0: u32, w: u32, h: u32| -> ImgPlane<'a> {
            let stride = plane.stride as usize;
            let start = y0 as usize * stride + x0 as usize;
            let len = (h as usize - 1) * stride + w as usize;
            ImgPlane {
                width: w as i32,
                height: h as i32,
                stride: plane.stride,
                data: &plane.data[start..start + len],
            }
        };
        let cx0 = self.pic_x >> hdec;
        let cy0 = self.top_pic_y >> vdec;
        let cw = ((self.pic_x + pic_w + hdec) >> hdec) - cx0;
        let ch = ((self.top_pic_y + pic_h + vdec) >> vdec) - cy0;
        [
            crop_plane(self.ycbcr[0], self.pic_x, self.top_pic_y, pic_w, pic_h),
            crop_plane(self.ycbcr[1], cx0, cy0, cw, ch),
            crop_plane(self.ycbcr[2], cx0, cy0, cw, ch),
        ]
    }

    /// Converts the cropped display picture into packed 24-bit RGB (`[R, G, B]`)
    /// using ITU-R BT.601 studio-swing lookup tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if `stride < pic_width * 3` or
    /// `out` is too small.
    pub fn picture_rgb(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        convert_picture::<3, 0, 1, 2>(
            &self.ycbcr,
            self.pixel_fmt,
            self.pic_x,
            self.top_pic_y,
            self.pic_width,
            self.pic_height,
            out,
            stride,
        )
    }

    /// Converts the cropped display picture into packed 32-bit RGBA
    /// (`[R, G, B, 255]`) using ITU-R BT.601 studio-swing lookup tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if `stride < pic_width * 4` or
    /// `out` is too small.
    pub fn picture_rgba(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        convert_picture::<4, 0, 1, 2>(
            &self.ycbcr,
            self.pixel_fmt,
            self.pic_x,
            self.top_pic_y,
            self.pic_width,
            self.pic_height,
            out,
            stride,
        )
    }

    /// Converts the cropped display picture into packed 32-bit BGRA
    /// (`[B, G, R, 255]`) using ITU-R BT.601 studio-swing lookup tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if `stride < pic_width * 4` or
    /// `out` is too small.
    pub fn picture_bgra(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        convert_picture::<4, 2, 1, 0>(
            &self.ycbcr,
            self.pixel_fmt,
            self.pic_x,
            self.top_pic_y,
            self.pic_width,
            self.pic_height,
            out,
            stride,
        )
    }

    /// Converts the cropped display picture into packed 24-bit RGB (`[R, G, B]`)
    /// using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if `stride < pic_width * 3` or
    /// `out` is too small.
    pub fn picture_rgb_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        convert_picture_with_matrix::<3, 0, 1, 2>(
            &self.ycbcr,
            self.pixel_fmt,
            self.pic_x,
            self.top_pic_y,
            self.pic_width,
            self.pic_height,
            out,
            stride,
            matrix,
        )
    }

    /// Converts the cropped display picture into packed 32-bit RGBA
    /// (`[R, G, B, 255]`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if `stride < pic_width * 4` or
    /// `out` is too small.
    pub fn picture_rgba_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        convert_picture_with_matrix::<4, 0, 1, 2>(
            &self.ycbcr,
            self.pixel_fmt,
            self.pic_x,
            self.top_pic_y,
            self.pic_width,
            self.pic_height,
            out,
            stride,
            matrix,
        )
    }

    /// Converts the cropped display picture into packed 32-bit BGRA
    /// (`[B, G, R, 255]`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if `stride < pic_width * 4` or
    /// `out` is too small.
    pub fn picture_bgra_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        convert_picture_with_matrix::<4, 2, 1, 0>(
            &self.ycbcr,
            self.pixel_fmt,
            self.pic_x,
            self.top_pic_y,
            self.pic_width,
            self.pic_height,
            out,
            stride,
            matrix,
        )
    }
}

#[cfg(feature = "std")]
#[derive(Debug)]
struct QueuedPacket {
    serialno: i32,
    data: Vec<u8>,
    b_o_s: i64,
    e_o_s: i64,
    granulepos: i64,
    packetno: i64,
}

#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
struct PendingVideo {
    granulepos: i64,
    frame: i64,
    time: f64,
    duplicate: bool,
}

/// A turnkey pull-based `.ogv` reader over `R: std::io::Read`, with exact
/// keyframe bisection seeking when `R: std::io::Read + std::io::Seek`.
///
/// Opening an `OgvReader` reads container chunks until all three Theora headers
/// (`0x80` identification, `0x81` comment, and `0x82` setup) are unpacked and
/// the [`DecCtx`] video decoder is initialized. Any interleaved sibling packets
/// (such as Vorbis or Opus audio headers) encountered before the final Theora
/// setup header are queued internally so [`next_event`](Self::next_event) yields
/// every sibling packet without dropping audio headers.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
#[derive(Debug)]
pub struct OgvReader<R> {
    reader: R,
    ogv: OgvDecoder,
    initial_serial: i32,
    pending_packets: VecDeque<QueuedPacket>,
    active_packet: Vec<u8>,
    pending_video: Option<PendingVideo>,
    eof: bool,
}

#[cfg(feature = "std")]
impl OgvReader<std::fs::File> {
    /// Opens an `.ogv` file from `path` and parses its three Theora headers.
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError`] if the file cannot be opened, contains no valid
    /// Theora stream, or has malformed headers.
    pub fn open_filename<P: AsRef<std::path::Path>>(path: P) -> Result<Self, OgvReadError> {
        let file = std::fs::File::open(path)?;
        Self::open(file)
    }
}

#[cfg(feature = "std")]
impl<R: std::io::Read> OgvReader<R> {
    /// Opens an `.ogv` stream from `reader`, reading chunks until all three
    /// Theora headers are parsed and [`DecCtx`] is allocated.
    ///
    /// Any sibling elementary-stream packets (such as Vorbis headers) interleaved
    /// among the Theora headers are buffered and replayed in order by
    /// [`next_event`](Self::next_event).
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError`] on I/O failure, if EOF is reached before all
    /// three Theora headers are found, or if the headers are invalid.
    pub fn open(reader: R) -> Result<Self, OgvReadError> {
        Self::open_inner(reader, None)
    }

    /// Opens an `.ogv` stream like [`open`](Self::open), refusing to allocate a
    /// Theora decoder if `frame_width * frame_height > max_pixels`.
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError::Theora`]`(`[`TheoraError::InvalidArgument`]`)` if
    /// the stream's encoded frame dimensions exceed `max_pixels`, or another
    /// [`OgvReadError`] if reading or header parsing fails.
    pub fn open_with_max_pixels(reader: R, max_pixels: u64) -> Result<Self, OgvReadError> {
        Self::open_inner(reader, Some(max_pixels))
    }

    fn open_inner(mut reader: R, max_pixels: Option<u64>) -> Result<Self, OgvReadError> {
        let mut ogv = match max_pixels {
            Some(max) => OgvDecoder::with_max_pixels(max),
            None => OgvDecoder::new(),
        };
        let mut pending_packets = VecDeque::new();
        let mut eof = false;

        loop {
            while let Some(step) = ogv.next_step()? {
                match step {
                    OgvStep::Headers => {
                        let initial_serial =
                            ogv.theora_serial().ok_or(OgvReadError::NoTheoraStream)?;
                        return Ok(Self {
                            reader,
                            ogv,
                            initial_serial,
                            pending_packets,
                            active_packet: Vec::new(),
                            pending_video: None,
                            eof,
                        });
                    }
                    OgvStep::Sibling {
                        serialno,
                        b_o_s,
                        e_o_s,
                        granulepos,
                        packetno,
                    } => {
                        pending_packets.push_back(QueuedPacket {
                            serialno,
                            data: ogv.sibling_buf.clone(),
                            b_o_s,
                            e_o_s,
                            granulepos,
                            packetno,
                        });
                    }
                    OgvStep::Video { .. } => {}
                }
            }

            if eof {
                if ogv.theora_serial().is_some() {
                    return Err(OgvReadError::Theora(TheoraError::BadHeader));
                }
                return Err(OgvReadError::NoTheoraStream);
            }

            let n = ogv.read_from(&mut reader, READ_CHUNK_SIZE)?;
            if n == 0 {
                eof = true;
            }
        }
    }

    /// Pulls the next container event ([`OgvEvent::VideoFrame`],
    /// [`OgvEvent::Packet`], or chained [`OgvEvent::Headers`]), reading 8 KiB
    /// chunks from the underlying reader until an event is produced or EOF is
    /// reached (`Ok(None)`).
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError::Io`] on read failure or [`OgvReadError::Theora`]
    /// if a Theora packet fails to decode.
    pub fn next_event(&mut self) -> Result<Option<OgvEvent<'_>>, OgvReadError> {
        if let Some(queued) = self.pending_packets.pop_front() {
            self.active_packet = queued.data;
            return Ok(Some(OgvEvent::Packet {
                serialno: queued.serialno,
                packet: Packet {
                    packet: &self.active_packet,
                    b_o_s: queued.b_o_s,
                    e_o_s: queued.e_o_s,
                    granulepos: queued.granulepos,
                    packetno: queued.packetno,
                },
            }));
        }

        if let Some(video) = self.pending_video.take() {
            let ycbcr = self
                .ogv
                .decoder()
                .ok_or(OgvReadError::Theora(TheoraError::Fault))?
                .ycbcr_out();
            return Ok(Some(OgvEvent::VideoFrame {
                ycbcr,
                granulepos: video.granulepos,
                frame: video.frame,
                time: video.time,
                duplicate: video.duplicate,
            }));
        }

        let step = loop {
            if let Some(step) = self.ogv.next_step()? {
                break step;
            }
            if self.eof {
                return Ok(None);
            }
            let n = self.ogv.read_from(&mut self.reader, READ_CHUNK_SIZE)?;
            if n == 0 {
                self.eof = true;
            }
        };

        self.ogv
            .event_for_step(step)
            .map(Some)
            .map_err(OgvReadError::from)
    }

    /// Pulls and decodes the next Theora video frame, skipping any interleaved
    /// sibling packets and reading 8 KiB chunks until a frame is ready or EOF is
    /// reached (`Ok(None)`).
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError::Io`] on read failure or [`OgvReadError::Theora`]
    /// if a Theora packet fails to decode.
    pub fn next_video_frame(&mut self) -> Result<Option<DecodedFrame<'_>>, OgvReadError> {
        self.pending_packets.clear();

        let video = if let Some(pending) = self.pending_video.take() {
            pending
        } else {
            loop {
                if let Some(step) = self.ogv.next_step()? {
                    if let OgvStep::Video {
                        granulepos,
                        frame,
                        time,
                        duplicate,
                    } = step
                    {
                        break PendingVideo {
                            granulepos,
                            frame,
                            time,
                            duplicate,
                        };
                    }
                    continue;
                }
                if self.eof {
                    return Ok(None);
                }
                let n = self.ogv.read_from(&mut self.reader, READ_CHUNK_SIZE)?;
                if n == 0 {
                    self.eof = true;
                }
            }
        };

        let dec = self
            .ogv
            .decoder()
            .ok_or(OgvReadError::Theora(TheoraError::Fault))?;
        let (pixel_fmt, pic_x, top_pic_y, pic_width, pic_height) = dec.crop_params();
        Ok(Some(DecodedFrame {
            ycbcr: dec.ycbcr_out(),
            granulepos: video.granulepos,
            frame: video.frame,
            time: video.time,
            duplicate: video.duplicate,
            pixel_fmt,
            pic_x,
            top_pic_y,
            pic_width,
            pic_height,
        }))
    }
}

#[cfg(feature = "std")]
impl<R> OgvReader<R> {
    /// Returns the parsed Theora [`Info`] stream description.
    #[must_use]
    pub fn info(&self) -> &Info {
        &self.ogv.info
    }

    /// Returns the parsed Theora [`Comment`] metadata.
    #[must_use]
    pub fn comment(&self) -> &Comment {
        &self.ogv.comment
    }

    /// Returns the parsed Theora [`SetupInfo`], if available.
    #[must_use]
    pub fn setup(&self) -> Option<&SetupInfo> {
        self.ogv.setup()
    }

    /// Returns the active Theora logical stream serial number.
    #[must_use]
    pub fn theora_serial(&self) -> i32 {
        self.ogv.theora_serial.unwrap_or(self.initial_serial)
    }

    /// Returns the recommended studio-swing [`ColorMatrix`] for this stream's
    /// colour space and picture resolution (`ColorMatrix::for_info(self.info())`).
    #[must_use]
    pub fn color_matrix(&self) -> ColorMatrix {
        ColorMatrix::for_info(self.info())
    }

    /// Returns `(pic_width, pic_height)` of the cropped display picture.
    #[must_use]
    pub fn picture_dimensions(&self) -> (u32, u32) {
        self.ogv
            .picture_dimensions()
            .unwrap_or((self.ogv.info.pic_width, self.ogv.info.pic_height))
    }

    /// Returns a shared reference to the underlying [`DecCtx`] decoder.
    #[must_use]
    pub fn decoder(&self) -> Option<&DecCtx> {
        self.ogv.decoder()
    }

    /// Returns a mutable reference to the underlying [`DecCtx`] decoder.
    #[must_use]
    pub fn decoder_mut(&mut self) -> Option<&mut DecCtx> {
        self.ogv.decoder_mut()
    }

    /// Sets the post-processing level (`0..=7`), returning `0` on success or
    /// [`crate::TH_EINVAL`] if `level` is out of range.
    #[must_use]
    pub fn set_pplevel(&mut self, level: i32) -> i32 {
        self.ogv.set_pplevel(level)
    }

    /// Returns a cropped planar [`YCbCrBuffer`] view of the most recently decoded
    /// frame, if initialized.
    #[must_use]
    pub fn picture_ycbcr(&self) -> Option<YCbCrBuffer<'_>> {
        self.ogv.picture_ycbcr()
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 24-bit RGB (`R, G, B`) using BT.601 studio-swing tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not
    /// initialized, if `stride < pic_width * 3`, or if `out` is too small.
    pub fn picture_rgb(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        self.ogv.picture_rgb(out, stride)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit RGBA (`R, G, B, 255`) using BT.601 studio-swing tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_rgba(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        self.ogv.picture_rgba(out, stride)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit BGRA (`B, G, R, 255`) using BT.601 studio-swing tables.
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_bgra(&self, out: &mut [u8], stride: usize) -> Result<(), TheoraError> {
        self.ogv.picture_bgra(out, stride)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 24-bit RGB (`R, G, B`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not
    /// initialized, if `stride < pic_width * 3`, or if `out` is too small.
    pub fn picture_rgb_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        self.ogv.picture_rgb_with_matrix(out, stride, matrix)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit RGBA (`R, G, B, 255`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_rgba_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        self.ogv.picture_rgba_with_matrix(out, stride, matrix)
    }

    /// Converts the cropped display picture of the most recently decoded frame
    /// to packed 32-bit BGRA (`B, G, R, 255`) using the specified [`ColorMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TheoraError::InvalidArgument`] if the decoder is not
    /// initialized, if `stride < pic_width * 4`, or if `out` is too small.
    pub fn picture_bgra_with_matrix(
        &self,
        out: &mut [u8],
        stride: usize,
        matrix: ColorMatrix,
    ) -> Result<(), TheoraError> {
        self.ogv.picture_bgra_with_matrix(out, stride, matrix)
    }

    /// Returns a shared reference to the underlying reader `R`.
    #[must_use]
    pub fn get_ref(&self) -> &R {
        &self.reader
    }

    /// Consumes the `OgvReader` and returns the underlying reader `R`.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

#[cfg(feature = "std")]
impl<R: std::io::Read + std::io::Seek> OgvReader<R> {
    fn query_end_granule(&mut self) -> Result<Option<i64>, OgvReadError> {
        let serialno = self.theora_serial();
        let saved_pos = self.reader.stream_position()?;
        let end_res = ogg_nrp::seek::find_end_granule(&mut self.reader, serialno);
        let restore_res = self.reader.seek(std::io::SeekFrom::Start(saved_pos));
        let maybe_gp = end_res?;
        restore_res?;
        Ok(maybe_gp)
    }

    /// Computes the total number of frames in the Theora stream by scanning for
    /// the stream's final granule position via [`ogg_nrp::seek::find_end_granule`],
    /// restoring the underlying reader's stream position before returning.
    ///
    /// Returns `Ok(None)` if no page in the stream carries a non-negative granule
    /// position.
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError`] if seeking or reading the underlying stream fails
    /// or if the Ogg container is corrupt.
    pub fn total_frames(&mut self) -> Result<Option<u64>, OgvReadError> {
        let Some(gp) = self.query_end_granule()? else {
            return Ok(None);
        };
        let frame_idx = self.info().granule_frame(gp);
        if frame_idx < 0 {
            Ok(Some(0))
        } else {
            Ok(Some((frame_idx as u64).saturating_add(1)))
        }
    }

    /// Computes the total playback duration in seconds of the Theora stream via
    /// [`ogg_nrp::seek::find_end_granule`] and [`Info::granule_time`], restoring
    /// the underlying reader's stream position before returning.
    ///
    /// Returns `Ok(None)` if the stream has no non-negative granule position or
    /// if the frame rate is undefined (`fps_numerator == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError`] if seeking or reading the underlying stream fails
    /// or if the Ogg container is corrupt.
    pub fn duration_seconds(&mut self) -> Result<Option<f64>, OgvReadError> {
        if self.info().fps_numerator == 0 || self.info().fps_denominator == 0 {
            return Ok(None);
        }
        let Some(gp) = self.query_end_granule()? else {
            return Ok(None);
        };
        if self.info().granule_frame(gp) < 0 {
            return Ok(Some(0.0));
        }
        let secs = self.info().granule_time(gp);
        Ok((secs >= 0.0).then_some(secs))
    }

    /// Seeks to `target_frame` (0-based) using two-pass Ogg bisection
    /// ([`ogg_nrp::seek::bisect_to_granule`]): locates the keyframe `target_frame`
    /// depends on, resets demuxer and reference-frame buffers, and decodes
    /// forward from that keyframe until landing on `target_frame` (or stream
    /// end), returning the reached 0-based frame index.
    ///
    /// Upon return, the reached frame is already decoded in [`decoder`](Self::decoder)
    /// (accessible via [`picture_rgba`](Self::picture_rgba) /
    /// [`picture_ycbcr`](Self::picture_ycbcr)) and queued as the next item
    /// yielded by [`next_video_frame`](Self::next_video_frame) or
    /// [`next_event`](Self::next_event).
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError`] if seeking or reading fails, if the container is
    /// corrupt, or if decoding a Theora packet fails.
    pub fn seek_to_frame(&mut self, target_frame: u64) -> Result<u64, OgvReadError> {
        let serialno = self.theora_serial();
        let info = self.info().clone();
        let bias = i64::from(info.version_check(3, 2, 1));
        let shift = info.keyframe_granule_shift.clamp(0, 31);

        self.pending_packets.clear();
        self.pending_video = None;

        let frame_of_gp = |gp: i64| -> Option<u64> { u64::try_from(info.granule_frame(gp)).ok() };

        let kf_target = if target_frame == 0 {
            0
        } else {
            // Pass 1: find the last page of `serialno` whose ending frame <= `target_frame`.
            let res1 = ogg_nrp::seek::bisect_to_granule(
                &mut self.reader,
                serialno,
                target_frame,
                frame_of_gp,
            )?;
            if res1.key == Some(target_frame) {
                let gp = res1.granulepos.unwrap_or(0);
                info.granule_keyframe(gp).max(0) as u64
            } else {
                let prev_kf = res1
                    .granulepos
                    .map_or(0, |gp| info.granule_keyframe(gp).max(0) as u64);
                let scan_from = if res1.page.is_some() {
                    res1.next_page_offset
                } else {
                    res1.byte_offset
                };
                self.reader.seek(std::io::SeekFrom::Start(scan_from))?;
                let mut sync = ogg_nrp::SyncState::new();
                let mut next_kf_opt = None;
                while let Some((_off, page)) =
                    ogg_nrp::seek::scan_next_page(&mut self.reader, &mut sync)?
                {
                    if page.serialno() == serialno && frame_of_gp(page.granulepos()).is_some() {
                        next_kf_opt = Some(info.granule_keyframe(page.granulepos()).max(0) as u64);
                        break;
                    }
                }
                match next_kf_opt {
                    Some(next_kf) if next_kf <= target_frame => next_kf,
                    Some(_) | None => prev_kf,
                }
            }
        };

        // Pass 2: position at or immediately before the page containing `kf_target` so
        // any spanning keyframe packet starting on the preceding page is preserved intact.
        self.ogv.reset();
        self.eof = false;
        if let Some(dec) = self.ogv.decoder_mut() {
            dec.reset_for_seek();
        }

        let (mut cur_frame, mut started_decoding) = if kf_target == 0 {
            self.reader.seek(std::io::SeekFrom::Start(0))?;
            if let Some(dec) = self.ogv.decoder_mut() {
                let _ = dec.set_granpos(bias << shift);
            }
            (0i64, true)
        } else {
            let res2 = ogg_nrp::seek::bisect_to_granule(
                &mut self.reader,
                serialno,
                kf_target - 1,
                frame_of_gp,
            )?;
            if let (Some(page_a), Some(gp_a)) = (&res2.page, res2.granulepos)
                && info.granule_frame(gp_a) >= 0
            {
                let f_a = info.granule_frame(gp_a);
                let _ = self.ogv.write(&page_a.header);
                let _ = self.ogv.write(&page_a.body);
                while self.ogv.demuxer_mut().next_packet().is_some() {}
                self.reader
                    .seek(std::io::SeekFrom::Start(res2.next_page_offset))?;
                (f_a.saturating_add(1), false)
            } else {
                self.reader.seek(std::io::SeekFrom::Start(0))?;
                if let Some(dec) = self.ogv.decoder_mut() {
                    let _ = dec.set_granpos(bias << shift);
                }
                (0i64, true)
            }
        };

        let mut last_decoded: Option<PendingVideo> = None;

        loop {
            while let Some((pkt_serial, out)) = self.ogv.demux.next_packet() {
                let pkt = match out {
                    PacketOut::Packet(pkt) => pkt,
                    PacketOut::Hole | PacketOut::NeedData => continue,
                };
                if pkt_serial != serialno {
                    if pkt.bos()
                        && pkt.packet.starts_with(b"fishead\0")
                        && !self.ogv.skeleton_serials.contains(&pkt_serial)
                    {
                        self.ogv.skeleton_serials.push(pkt_serial);
                    }
                    continue;
                }
                if self.ogv.skip_duplicate_headers && is_theora_header_packet(pkt.packet) {
                    if pkt.eos() {
                        self.ogv.theora_eos = true;
                    }
                    continue;
                }
                self.ogv.skip_duplicate_headers = false;
                if pkt.eos() {
                    self.ogv.theora_eos = true;
                }

                if pkt.granulepos >= 0 {
                    let f = info.granule_frame(pkt.granulepos);
                    if f >= 0 {
                        cur_frame = f;
                    }
                }

                let dec = self
                    .ogv
                    .decoder
                    .as_mut()
                    .ok_or(OgvReadError::Theora(TheoraError::Fault))?;

                if !started_decoding {
                    if packet_iskeyframe(&pkt) == 1 || (cur_frame as u64) >= kf_target {
                        started_decoding = true;
                        let gp = if pkt.granulepos >= 0 {
                            pkt.granulepos
                        } else {
                            let kf_i128 = (i128::from(cur_frame) + i128::from(bias)) << shift;
                            i64::try_from(kf_i128).unwrap_or(i64::MAX)
                        };
                        let _ = dec.set_granpos(gp);
                    } else {
                        cur_frame = cur_frame.saturating_add(1);
                        continue;
                    }
                } else if pkt.granulepos >= 0 {
                    let _ = dec.set_granpos(pkt.granulepos);
                }

                let mut granpos = -1;
                let ret = dec.packetin(&pkt, Some(&mut granpos));
                if ret < 0 {
                    return Err(TheoraError::from_code(ret)
                        .unwrap_or(TheoraError::BadPacket)
                        .into());
                }
                let duplicate = ret == TH_DUPFRAME;
                let frame = dec.granule_frame(granpos);
                let time = dec.granule_time(granpos);
                let meta = PendingVideo {
                    granulepos: granpos,
                    frame,
                    time,
                    duplicate,
                };
                last_decoded = Some(meta);
                cur_frame = frame.saturating_add(1);

                if frame >= 0 && (frame as u64) >= target_frame {
                    self.pending_video = Some(meta);
                    return Ok(frame as u64);
                }
            }

            if self.eof {
                if let Some(last) = last_decoded {
                    self.pending_video = Some(last);
                    return Ok(last.frame.max(0) as u64);
                }
                return Ok(0);
            }

            let n = self.ogv.read_from(&mut self.reader, READ_CHUNK_SIZE)?;
            if n == 0 {
                self.eof = true;
            }
        }
    }

    /// Seeks to the video frame covering timestamp `seconds` (`>= 0.0`, clamped
    /// to `0` for negative values) using [`seek_to_frame`](Self::seek_to_frame),
    /// returning the reached 0-based frame index.
    ///
    /// # Errors
    ///
    /// Returns [`OgvReadError::Theora`]`(`[`TheoraError::InvalidArgument`]`)` if
    /// `seconds` is `NaN` or if the stream's frame rate is undefined
    /// (`fps_numerator == 0` or `fps_denominator == 0`), or another
    /// [`OgvReadError`] if seeking or decoding fails.
    pub fn seek_to_time(&mut self, seconds: f64) -> Result<u64, OgvReadError> {
        let info = self.info();
        if seconds.is_nan() || info.fps_numerator == 0 || info.fps_denominator == 0 {
            return Err(OgvReadError::Theora(TheoraError::InvalidArgument));
        }
        if seconds <= 0.0 {
            return self.seek_to_frame(0);
        }
        if !seconds.is_finite() {
            return self.seek_to_frame(u64::MAX);
        }
        let scaled =
            (seconds * f64::from(info.fps_numerator)) / f64::from(info.fps_denominator) + 1e-9;
        let target_frame = if scaled >= u64::MAX as f64 {
            u64::MAX
        } else {
            scaled.floor() as u64
        };
        self.seek_to_frame(target_frame)
    }
}
