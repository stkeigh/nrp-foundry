//! OpenEXR's 16-bit canonical Huffman + run-length coder (`internal_huf.c` of OpenEXR v3.5.4),
//! used by `PIZ` and by `DWAA`/`DWAB` AC coefficients.
//!
//! Includes both of OpenEXRCore's decoders: the fast 64-bit table/left-justified decoder for
//! streams exceeding 128 payload bits (`FastHufDecoder`) and the classic 14-bit table decoder
//! for shorter streams.

use alloc::vec;
use alloc::vec::Vec;

use crate::Error;

const HUF_ENCBITS: u32 = 16;
const HUF_DECBITS: u32 = 14;
const HUF_ENCSIZE: usize = (1 << HUF_ENCBITS) + 1;
const HUF_DECSIZE: usize = 1 << HUF_DECBITS;
const HUF_DECMASK: u64 = HUF_DECSIZE as u64 - 1;

const SHORT_ZEROCODE_RUN: u64 = 59;
const LONG_ZEROCODE_RUN: u64 = 63;
const SHORTEST_LONG_RUN: u64 = 2 + LONG_ZEROCODE_RUN - SHORT_ZEROCODE_RUN;
const LONGEST_LONG_RUN: u64 = 255 + SHORTEST_LONG_RUN;

fn huf_length(code: u64) -> u32 {
    (code & 63) as u32
}

fn huf_code(code: u64) -> u64 {
    code >> 6
}

/// `hufCanonicalCodeTable`: the lengths in `hcode` given their canonical codes.
fn canonical_code_table(hcode: &mut [u64]) {
    let mut n = [0u64; 59];
    for &length in hcode.iter() {
        n[length as usize] += 1;
    }
    let mut c = 0u64;
    for i in (1..=58).rev() {
        let nc = c.midpoint(n[i]);
        n[i] = c;
        c = nc;
    }
    for code in hcode.iter_mut() {
        let l = *code;
        if l > 0 {
            *code = l | (n[l as usize] << 6);
            n[l as usize] += 1;
        }
    }
}

// The heap of `hufBuildEncTable`: indices into the frequencies, the least frequent (and of
// those, the highest index) on top.

fn heap_compare(frq: &[u64], a: usize, b: usize) -> bool {
    frq[a] > frq[b] || (frq[a] == frq[b] && a > b)
}

fn intern_push_heap(
    frq: &[u64],
    first: &mut [usize],
    mut hole_index: usize,
    top_index: usize,
    value: usize,
) {
    let mut parent = hole_index.wrapping_sub(1) / 2;
    while hole_index > top_index && heap_compare(frq, first[parent], value) {
        first[hole_index] = first[parent];
        hole_index = parent;
        parent = hole_index.wrapping_sub(1) / 2;
    }
    first[hole_index] = value;
}

fn adjust_heap(frq: &[u64], first: &mut [usize], mut hole_index: usize, len: usize, value: usize) {
    let top_index = hole_index;
    let mut second_child = hole_index;
    while second_child < (len - 1) / 2 {
        second_child = 2 * (second_child + 1);
        if heap_compare(frq, first[second_child], first[second_child - 1]) {
            second_child -= 1;
        }
        first[hole_index] = first[second_child];
        hole_index = second_child;
    }
    if len & 1 == 0 && second_child == (len - 2) / 2 {
        second_child = 2 * (second_child + 1);
        first[hole_index] = first[second_child - 1];
        hole_index = second_child - 1;
    }
    intern_push_heap(frq, first, hole_index, top_index, value);
}

fn push_heap(frq: &[u64], first: &mut [usize], last: usize) {
    let value = first[last - 1];
    intern_push_heap(frq, first, last - 1, 0, value);
}

fn pop_heap(frq: &[u64], first: &mut [usize], last: usize) {
    if last > 1 {
        let last = last - 1;
        let value = first[last];
        first[last] = first[0];
        adjust_heap(frq, first, 0, last, value);
    }
}

fn make_heap(frq: &[u64], first: &mut [usize], len: usize) {
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = first[parent];
        adjust_heap(frq, first, parent, len, value);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

/// Reusable encoder scratch tables (~1.75 MiB once populated).
#[derive(Default)]
pub(crate) struct EncodeScratch {
    freq: Vec<u64>,
    hlink: Vec<u32>,
    fheap: Vec<usize>,
    scode: Vec<u64>,
}

/// `hufBuildEncTable`: the codes of the frequencies `frq`, in place, with the symbol after
/// the last used one added for runs. The answer is the least and the most symbol used.
fn build_enc_table(scratch: &mut EncodeScratch) -> (u32, u32) {
    scratch.hlink.resize(HUF_ENCSIZE, 0);
    scratch.fheap.resize(HUF_ENCSIZE, 0);
    scratch.scode.clear();
    scratch.scode.resize(HUF_ENCSIZE, 0);

    let frq = &mut scratch.freq;
    let hlink = &mut scratch.hlink;
    let fheap = &mut scratch.fheap;
    let scode = &mut scratch.scode;

    let mut nf = 0usize;
    let mut im = 0usize;
    while frq[im] == 0 {
        im += 1;
    }
    let mut i_max = 0usize;
    for i in im..HUF_ENCSIZE {
        hlink[i] = i as u32;
        if frq[i] != 0 {
            fheap[nf] = i;
            nf += 1;
            i_max = i;
        }
    }
    // A pseudo-symbol, with a frequency count of 1, for runs.
    i_max += 1;
    frq[i_max] = 1;
    fheap[nf] = i_max;
    nf += 1;

    make_heap(frq, fheap, nf);
    while nf > 1 {
        let mm = fheap[0];
        pop_heap(frq, fheap, nf);
        nf -= 1;
        let m = fheap[0];
        pop_heap(frq, fheap, nf);
        frq[m] += frq[mm];
        push_heap(frq, fheap, nf);

        let mut j = m;
        loop {
            scode[j] += 1;
            if hlink[j] as usize == j {
                hlink[j] = mm as u32;
                break;
            }
            j = hlink[j] as usize;
        }
        let mut j = mm;
        loop {
            scode[j] += 1;
            if hlink[j] as usize == j {
                break;
            }
            j = hlink[j] as usize;
        }
    }
    canonical_code_table(scode);
    frq.copy_from_slice(scode);
    (im as u32, i_max as u32)
}

/// Bits written most significant first (`outputBits`), appending into `out` up to `limit`.
struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    limit: usize,
    c: u64,
    lc: u32,
}

impl BitWriter<'_> {
    fn output_bits(&mut self, n_bits: u32, bits: u64) -> Result<(), Error> {
        self.c = (self.c << n_bits) | bits;
        self.lc += n_bits;
        while self.lc >= 8 {
            if self.out.len() >= self.limit {
                return Err(Error::ArgumentOutOfRange);
            }
            self.lc -= 8;
            self.out.push((self.c >> self.lc) as u8);
        }
        Ok(())
    }

    fn output_code(&mut self, code: u64) -> Result<(), Error> {
        self.output_bits(huf_length(code), huf_code(code))
    }

    /// `sendCode`.
    fn send_code(&mut self, s_code: u64, run_count: i32, run_code: u64) -> Result<(), Error> {
        if ((huf_length(s_code) + huf_length(run_code) + 8) as i32)
            < huf_length(s_code) as i32 * run_count
        {
            self.output_code(s_code)?;
            self.output_code(run_code)?;
            self.output_bits(8, run_count as u64)?;
        } else {
            let mut run_count = run_count;
            while run_count >= 0 {
                self.output_code(s_code)?;
                run_count -= 1;
            }
        }
        Ok(())
    }

    /// The last bits, as a byte filled out with zeros.
    fn finish(&mut self) -> Result<(), Error> {
        if self.lc > 0 {
            if self.out.len() >= self.limit {
                return Err(Error::ArgumentOutOfRange);
            }
            self.out.push((self.c << (8 - self.lc)) as u8);
        }
        Ok(())
    }
}

/// `hufPackEncTable`: the lengths of the codes from `im` to `i_max`.
fn pack_enc_table(hcode: &[u64], mut im: u32, i_max: u32, w: &mut BitWriter) -> Result<(), Error> {
    while im <= i_max {
        let l = huf_length(hcode[im as usize]);
        if l == 0 {
            let mut zerun = 1u64;
            while im < i_max && zerun < LONGEST_LONG_RUN {
                if huf_length(hcode[im as usize + 1]) > 0 {
                    break;
                }
                im += 1;
                zerun += 1;
            }
            if zerun >= 2 {
                if zerun >= SHORTEST_LONG_RUN {
                    w.output_bits(6, LONG_ZEROCODE_RUN)?;
                    w.output_bits(8, zerun - SHORTEST_LONG_RUN)?;
                } else {
                    w.output_bits(6, SHORT_ZEROCODE_RUN + zerun - 2)?;
                }
                im += 1;
                continue;
            }
        }
        w.output_bits(6, u64::from(l))?;
        im += 1;
    }
    w.finish()
}

/// Compresses the 16-bit symbol slice `raw` using OpenEXR's canonical Huffman + run-length
/// coder (`internal_huf_compress`).
///
/// An empty `raw` slice produces an empty `Vec<u8>`.
///
/// # Errors
///
/// [`Error::ArgumentOutOfRange`] if the encoded payload exceeds the 32-bit bit-count field of
/// OpenEXR's 20-byte Huffman header (`u32::MAX` bits).
#[must_use = "returns the Huffman-coded stream without modifying `raw`"]
pub fn compress(raw: &[u16]) -> Result<Vec<u8>, Error> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut scratch = EncodeScratch::default();
    compress_into_with_scratch(raw, usize::MAX, &mut out, &mut scratch)?;
    Ok(out)
}

/// `internal_huf_compress`: appends the Huffman-coded stream of `raw` to `out`, writing no
/// more than `outsz` bytes. On error, `out` is truncated back to its starting length.
pub(crate) fn compress_into_with_scratch(
    raw: &[u16],
    outsz: usize,
    out: &mut Vec<u8>,
    scratch: &mut EncodeScratch,
) -> Result<usize, Error> {
    if raw.is_empty() {
        return Ok(0);
    }
    if outsz < 20 {
        return Err(Error::InvalidArgument);
    }
    let base = out.len();
    let limit = base.saturating_add(outsz);

    scratch.freq.clear();
    scratch.freq.resize(HUF_ENCSIZE, 0);
    for &value in raw {
        scratch.freq[value as usize] += 1;
    }
    let (im, i_max) = build_enc_table(scratch);

    out.resize(base + 20, 0);
    let encode_res = (|| -> Result<(usize, u64), Error> {
        let mut w = BitWriter {
            out,
            limit,
            c: 0,
            lc: 0,
        };
        pack_enc_table(&scratch.freq, im, i_max, &mut w)?;
        let table_length = w.out.len() - (base + 20);

        // hufEncode
        let data_start = w.out.len();
        w.c = 0;
        w.lc = 0;
        let run_code = scratch.freq[i_max as usize];
        let mut s = u32::from(raw[0]);
        let mut cs = 0i32;
        for &ns in &raw[1..] {
            let ns = u32::from(ns);
            if cs == 255 || s != ns {
                w.send_code(scratch.freq[s as usize], cs, run_code)?;
                cs = 0;
                s = ns;
            } else {
                cs += 1;
            }
        }
        w.send_code(scratch.freq[s as usize], cs, run_code)?;
        let lc = w.lc;
        if lc != 0 {
            if w.out.len() >= w.limit {
                return Err(Error::ArgumentOutOfRange);
            }
            w.out.push((w.c << (8 - lc)) as u8);
        }
        let n_bits = ((w.out.len() - data_start - usize::from(lc != 0)) * 8) as u64 + u64::from(lc);
        if n_bits > u64::from(u32::MAX) {
            return Err(Error::ArgumentOutOfRange);
        }
        Ok((table_length, n_bits))
    })();

    let (table_length, n_bits) = match encode_res {
        Ok(pair) => pair,
        Err(err) => {
            out.truncate(base);
            return Err(err);
        }
    };

    out[base..base + 4].copy_from_slice(&im.to_le_bytes());
    out[base + 4..base + 8].copy_from_slice(&i_max.to_le_bytes());
    out[base + 8..base + 12].copy_from_slice(&(table_length as u32).to_le_bytes());
    out[base + 12..base + 16].copy_from_slice(&(n_bits as u32).to_le_bytes());
    Ok(out.len() - base)
}

// ---------------------------------------------------------------------------------------
// The table decoder

/// `getBits`: bits most significant first, from `input` at `*at`.
fn get_bits(n_bits: u32, c: &mut u64, lc: &mut u32, input: &[u8], at: &mut usize) -> u64 {
    while *lc < n_bits {
        *c = (*c << 8) | u64::from(input[*at]);
        *at += 1;
        *lc += 8;
    }
    *lc -= n_bits;
    (*c >> *lc) & ((1u64 << n_bits) - 1)
}

/// `hufUnpackEncTable`: the lengths of the codes from `im` to `i_max`, from `input` at
/// `*at`, into `hcode`, as codes. (Where it stops short, as the original's caller does not
/// look, the lengths so far are left as they are, without their codes, and `*at` too.)
fn unpack_enc_table(
    input: &[u8],
    at: &mut usize,
    n_left: &mut u64,
    mut im: u32,
    i_max: u32,
    hcode: &mut [u64],
) -> Result<(), Error> {
    let start = *at;
    let mut p = *at;
    let mut c = 0u64;
    let ni = *n_left;
    let mut lc = 0u32;
    for code in hcode.iter_mut() {
        *code = 0;
    }
    while im <= i_max {
        let nr = (p - start) as u64;
        if lc < 6 && nr >= ni {
            return Err(Error::OutOfMemory);
        }
        let l = get_bits(6, &mut c, &mut lc, input, &mut p);
        hcode[im as usize] = l;
        if l == LONG_ZEROCODE_RUN {
            let nr = (p - start) as u64;
            if lc < 8 && nr >= ni {
                return Err(Error::OutOfMemory);
            }
            let zerun = get_bits(8, &mut c, &mut lc, input, &mut p) + SHORTEST_LONG_RUN;
            if u64::from(im) + zerun > u64::from(i_max) + 1 {
                return Err(Error::CorruptChunk);
            }
            for _ in 0..zerun {
                hcode[im as usize] = 0;
                im += 1;
            }
            im -= 1;
        } else if l >= SHORT_ZEROCODE_RUN {
            let zerun = l - SHORT_ZEROCODE_RUN + 2;
            if u64::from(im) + zerun > u64::from(i_max) + 1 {
                return Err(Error::CorruptChunk);
            }
            for _ in 0..zerun {
                hcode[im as usize] = 0;
                im += 1;
            }
            im -= 1;
        }
        im += 1;
    }
    *n_left -= (p - start) as u64;
    *at = p;
    canonical_code_table(hcode);
    Ok(())
}

/// `HufDec`: a short code's length and symbol, or the symbols of the long codes that start
/// with these bits.
#[derive(Clone, Default)]
struct HufDec {
    len: u32,
    lit: u32,
    p: Option<Vec<u32>>,
}

/// `hufBuildDecTable`.
fn build_dec_table(
    hcode: &[u64],
    mut im: u32,
    i_max: u32,
    hdecod: &mut [HufDec],
) -> Result<(), Error> {
    while im <= i_max {
        let c = huf_code(hcode[im as usize]);
        let l = huf_length(hcode[im as usize]);
        if l < 64 && (c >> l) != 0 {
            return Err(Error::CorruptChunk);
        }
        if l > HUF_DECBITS {
            let pl = &mut hdecod[(c >> (l - HUF_DECBITS)) as usize];
            if pl.len != 0 {
                return Err(Error::CorruptChunk);
            }
            pl.lit += 1;
            pl.p.get_or_insert_with(Vec::new).push(im);
        } else if l != 0 {
            let start = (c << (HUF_DECBITS - l)) as usize;
            for pl in &mut hdecod[start..start + (1usize << (HUF_DECBITS - l))] {
                if pl.len != 0 || pl.p.is_some() {
                    return Err(Error::CorruptChunk);
                }
                pl.len = l;
                pl.lit = im;
            }
        }
        im += 1;
    }
    Ok(())
}

/// The state of the classic decoder (`hufDecode`): the bits not yet decoded, read from the
/// most significant end, and the symbols written so far.
struct HufReader<'a> {
    input: &'a [u8],
    /// The next byte to read, and the end of the input's bytes.
    at: usize,
    end: usize,
    /// `count` bits held in the low end of `bits` (`c` and `lc`).
    bits: u64,
    count: i32,
    out: &'a mut [u16],
    /// The symbols written (`o`).
    written: usize,
    /// The symbol that marks a run of the one before.
    rlc: u32,
}

impl HufReader<'_> {
    /// Reads a byte into the bits held.
    fn refill(&mut self) {
        self.bits = (self.bits << 8) | u64::from(self.input[self.at]);
        self.at += 1;
        self.count += 8;
    }

    /// `getCode`: symbol `po` out, or a run of the one before.
    fn get_code(&mut self, po: u32) -> Result<(), Error> {
        if po == self.rlc {
            if self.count < 8 {
                if self.at >= self.end {
                    return Err(Error::OutOfMemory);
                }
                self.refill();
            }
            self.count -= 8;
            let run = (self.bits >> self.count) as u8 as usize;
            let o = self.written;
            if o + run > self.out.len() {
                return Err(Error::CorruptChunk);
            } else if o == 0 {
                return Err(Error::OutOfMemory);
            }
            let previous = self.out[o - 1];
            self.out[o..o + run].fill(previous);
            self.written += run;
        } else if self.written < self.out.len() {
            self.out[self.written] = po as u16;
            self.written += 1;
        } else {
            return Err(Error::CorruptChunk);
        }
        Ok(())
    }
}

/// `hufDecode`.
fn decode(
    hcode: &[u64],
    hdecod: &[HufDec],
    input: &[u8],
    start: usize,
    ni: u64,
    rlc: u32,
    out: &mut [u16],
) -> Result<(), Error> {
    let mut r = HufReader {
        input,
        at: start,
        end: start + ni.div_ceil(8) as usize,
        bits: 0,
        count: 0,
        out,
        written: 0,
        rlc,
    };
    let decbits = HUF_DECBITS as i32;

    while r.at < r.end {
        r.refill();
        while r.count >= decbits {
            let decoffset = (r.bits >> (r.count - decbits)) & HUF_DECMASK;
            let pl = &hdecod[decoffset as usize];
            if pl.len != 0 {
                if (pl.len as i32) > r.count {
                    return Err(Error::CorruptChunk);
                }
                r.count -= pl.len as i32;
                r.get_code(pl.lit)?;
            } else {
                let Some(decbuf) = &pl.p else {
                    return Err(Error::CorruptChunk);
                };
                let mut found = false;
                for &sym in decbuf.iter().take(pl.lit as usize) {
                    let l = huf_length(hcode[sym as usize]) as i32;
                    while r.count < l && r.at < r.end {
                        r.refill();
                    }
                    if r.count >= l
                        && huf_code(hcode[sym as usize])
                            == ((r.bits >> (r.count - l)) & ((1u64 << l) - 1))
                    {
                        r.count -= l;
                        r.get_code(sym)?;
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Err(Error::CorruptChunk);
                }
            }
        }
    }

    // Get remaining (short) codes
    let i = (8u64.wrapping_sub(ni)) & 7;
    r.bits >>= i;
    r.count -= i as i32;
    while r.count > 0 {
        let decoffset = (r.bits << (decbits - r.count)) & HUF_DECMASK;
        let pl = &hdecod[decoffset as usize];
        if pl.len == 0 || (pl.len as i32) > r.count {
            return Err(Error::CorruptChunk);
        }
        r.count -= pl.len as i32;
        r.get_code(pl.lit)?;
    }
    if r.written != r.out.len() {
        return Err(Error::OutOfMemory);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// The fast decoder

const MAX_CODE_LEN: usize = 58;
const TABLE_LOOKUP_BITS: u32 = 12;
const INDEX_BIT_SHIFT: u32 = 64 - TABLE_LOOKUP_BITS;

/// Reusable decoder scratch tables across blocks.
#[derive(Default)]
pub(crate) struct DecodeScratch {
    fast: FastHufDecoder,
    freq: Vec<u64>,
    hdec: Vec<HufDec>,
}

/// `FastHufDecoder`.
struct FastHufDecoder {
    rle_symbol: i32,
    num_symbols: u32,
    min_code_length: u8,
    max_code_length: u8,
    id_to_symbol: Vec<u32>,
    lj_base: [u64; MAX_CODE_LEN + 2],
    lj_offset: [u64; MAX_CODE_LEN + 1],
    table_symbol: Vec<i32>,
    table_code_len: Vec<u8>,
    table_min: u64,
}

impl Default for FastHufDecoder {
    fn default() -> Self {
        Self {
            rle_symbol: 0,
            num_symbols: 0,
            min_code_length: 255,
            max_code_length: 0,
            id_to_symbol: Vec::new(),
            lj_base: [0; MAX_CODE_LEN + 2],
            lj_offset: [0; MAX_CODE_LEN + 1],
            table_symbol: Vec::new(),
            table_code_len: Vec::new(),
            table_min: 0,
        }
    }
}

fn read64(input: &[u8], at: usize) -> u64 {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(&input[at..at + 8]);
    u64::from_be_bytes(bytes)
}

/// The bits of the fast decoder's code lengths, read from the most significant end
/// (`fasthuf_read_bits`'s state).
struct BitCursor<'a> {
    input: &'a [u8],
    at: usize,
    /// `count` bits held in the low end of `buffer`.
    buffer: u64,
    count: u32,
}

impl<'a> BitCursor<'a> {
    fn new(input: &'a [u8], at: usize) -> Self {
        Self {
            input,
            at,
            buffer: 0,
            count: 0,
        }
    }

    /// `fasthuf_read_bits`: the next `n` bits.
    fn read(&mut self, n: u32) -> u64 {
        while self.count < n {
            self.buffer = (self.buffer << 8) | u64::from(self.input[self.at]);
            self.at += 1;
            self.count += 8;
        }
        self.count -= n;
        (self.buffer >> self.count) & ((1u64 << n) - 1)
    }
}

impl FastHufDecoder {
    /// `fasthuf_initialize`: populates `self` from the code lengths in `input` at `*at`, of
    /// `num_bytes` at most.
    fn initialize_in_place(
        &mut self,
        input: &[u8],
        at: &mut usize,
        num_bytes: u64,
        min_symbol: u32,
        max_symbol: u32,
        rle_symbol: i32,
    ) -> Result<(), Error> {
        let mut base = [u64::MAX; MAX_CODE_LEN + 1];
        let mut offset = [0u64; MAX_CODE_LEN + 1];
        let mut code_count = [0usize; MAX_CODE_LEN + 1];
        let start = *at;
        let top_byte = start as u64 + num_bytes;

        self.rle_symbol = rle_symbol;
        self.num_symbols = 0;
        self.min_code_length = 255;
        self.max_code_length = 0;
        self.id_to_symbol.resize(65537, 0);
        self.lj_base = [0; MAX_CODE_LEN + 2];
        self.lj_offset = [0; MAX_CODE_LEN + 1];
        self.table_symbol.resize(1 << TABLE_LOOKUP_BITS, 0);
        self.table_code_len.resize(1 << TABLE_LOOKUP_BITS, 0);
        self.table_min = 0;

        let mut bits = BitCursor::new(input, start);
        let mut symbol = u64::from(min_symbol);
        while symbol <= u64::from(max_symbol) {
            if bits.at as u64 >= top_byte {
                return Err(Error::CorruptChunk);
            }
            let code_len = bits.read(6);
            if code_len < SHORT_ZEROCODE_RUN {
                if code_len == 0 {
                    symbol += 1;
                    continue;
                }
                self.min_code_length = self.min_code_length.min(code_len as u8);
                self.max_code_length = self.max_code_length.max(code_len as u8);
                code_count[code_len as usize] += 1;
            } else if code_len == LONG_ZEROCODE_RUN {
                if bits.at as u64 >= top_byte {
                    return Err(Error::CorruptChunk);
                }
                symbol += bits.read(8) + SHORTEST_LONG_RUN - 1;
            } else {
                symbol += code_len - SHORT_ZEROCODE_RUN + 1;
            }
            if symbol > u64::from(max_symbol) {
                return Err(Error::CorruptChunk);
            }
            symbol += 1;
        }

        for &count in &code_count[..MAX_CODE_LEN] {
            self.num_symbols = self.num_symbols.wrapping_add(count as u32);
        }
        if self.num_symbols as usize > self.id_to_symbol.len() {
            return Err(Error::CorruptChunk);
        }
        self.id_to_symbol[..self.num_symbols as usize].fill(0);

        // Compute base - once we have the code length counts, there is a closed form
        // solution for this (in doubles, kept in `offset`).
        let (min_len, max_len) = (self.min_code_length as usize, self.max_code_length as usize);
        let mut count_tmp = [0f64; MAX_CODE_LEN + 1];
        for l in min_len..=max_len {
            count_tmp[l] = code_count[l] as f64 * (2i64 << (max_len - l)) as f64;
        }
        for l in min_len..=max_len {
            let mut tmp = 0f64;
            for &count in &count_tmp[l + 1..=max_len] {
                tmp += count;
            }
            tmp /= (2i64 << (max_len - l)) as f64;
            // Non-negative f64 ceiling without libm (`tmp` is in `0.0..=65537.0`).
            let trunc = tmp as u64;
            base[l] = trunc + u64::from((trunc as f64) < tmp);
        }

        // Compute offset - these are the positions of the first id (not symbol) that has
        // length [i]
        offset[max_len] = 0;
        let mut i = max_len as isize - 1;
        while i >= min_len as isize {
            offset[i as usize] = offset[i as usize + 1] + code_count[i as usize + 1] as u64;
            i -= 1;
        }

        let mut mapping = [u64::MAX; MAX_CODE_LEN + 1];
        // (With no code at all, the lengths go from 255 down to 0, and nothing is copied.)
        if min_len <= max_len {
            mapping[min_len..=max_len].copy_from_slice(&offset[min_len..=max_len]);
        }
        let mut bits = BitCursor::new(input, start);
        let mut symbol = u64::from(min_symbol);
        while symbol <= u64::from(max_symbol) {
            let code_len = bits.read(6);
            if code_len < SHORT_ZEROCODE_RUN {
                if code_len == 0 {
                    symbol += 1;
                    continue;
                }
                if mapping[code_len as usize] >= u64::from(self.num_symbols) {
                    return Err(Error::CorruptChunk);
                }
                self.id_to_symbol[mapping[code_len as usize] as usize] = symbol as u32;
                mapping[code_len as usize] += 1;
            } else if code_len == LONG_ZEROCODE_RUN {
                symbol += bits.read(8) + SHORTEST_LONG_RUN - 1;
            } else {
                symbol += code_len - SHORT_ZEROCODE_RUN + 1;
            }
            symbol += 1;
        }
        *at = bits.at;
        self.build_tables(&base, &offset)
    }

    /// `FastHufDecoder_buildTables`.
    fn build_tables(
        &mut self,
        base: &[u64; MAX_CODE_LEN + 1],
        offset: &[u64; MAX_CODE_LEN + 1],
    ) -> Result<(), Error> {
        for (i, (lj_base, &base)) in self.lj_base.iter_mut().zip(base).enumerate() {
            *lj_base = if base == u64::MAX {
                u64::MAX
            } else {
                base.wrapping_shl(64 - i as u32)
            };
        }
        self.lj_base[MAX_CODE_LEN + 1] = 0;

        self.lj_offset[0] = offset[0].wrapping_sub(self.lj_base[0]);
        for (i, (lj_offset, &offset)) in self.lj_offset.iter_mut().zip(offset).enumerate().skip(1) {
            *lj_offset = offset.wrapping_sub(self.lj_base[i] >> (64 - i));
        }

        for i in 0..1u64 << TABLE_LOOKUP_BITS {
            let value = i << INDEX_BIT_SHIFT;
            self.table_symbol[i as usize] = 0xffff;
            self.table_code_len[i as usize] = 0;
            for code_len in self.min_code_length as usize..=self.max_code_length as usize {
                if self.lj_base[code_len] <= value {
                    self.table_code_len[i as usize] = code_len as u8;
                    let id = self.lj_offset[code_len].wrapping_add(value >> (64 - code_len));
                    if id < u64::from(self.num_symbols) {
                        self.table_symbol[i as usize] = self.id_to_symbol[id as usize] as i32;
                    } else {
                        return Err(Error::CorruptChunk);
                    }
                    break;
                }
            }
        }

        let mut min_idx = TABLE_LOOKUP_BITS as usize;
        while min_idx > 0 && self.lj_base[min_idx] == u64::MAX {
            min_idx -= 1;
        }
        self.table_min = self.lj_base[min_idx];
        Ok(())
    }
}

/// The fast decoder's bits (`fasthuf_decode`'s state): `buffer`, the next bits, from its
/// most significant end, with `buffer_bits` of them valid; `back`, the bits read after
/// those, `back_bits` of them; and the input from `at`, `bits_left` bits of it.
struct FastBits<'a> {
    input: &'a [u8],
    at: usize,
    bits_left: u64,
    buffer: u64,
    buffer_bits: i32,
    back: u64,
    back_bits: i32,
}

impl<'a> FastBits<'a> {
    /// The bits of `input` from `src`, `num_src_bits` of them, the first 128 read.
    fn new(input: &'a [u8], src: usize, num_src_bits: u64) -> Self {
        Self {
            input,
            at: src + 16,
            bits_left: num_src_bits - 128,
            buffer: read64(input, src),
            buffer_bits: 64,
            back: read64(input, src + 8),
            back_bits: 64,
        }
    }

    /// `FastHufDecoder_refill`: fills `buffer` from `back`, and `back` from the input.
    fn refill(&mut self) {
        let mut num_bits = self.buffer_bits;
        loop {
            if num_bits > 0 {
                let need_bits = 64 - num_bits;
                self.buffer |= self.back >> num_bits;
                if self.back_bits >= need_bits {
                    self.back = self.back.wrapping_shl(need_bits as u32);
                    self.back_bits -= need_bits;
                    break;
                }
                num_bits += self.back_bits;
                self.back_bits = 0;
            } else {
                self.buffer = self.back;
                num_bits = self.back_bits;
                self.back_bits = 0;
            }
            if self.back_bits <= 0 {
                if self.bits_left >= 64 {
                    self.back = read64(self.input, self.at);
                    self.back_bits = 64;
                    self.at += 8;
                    self.bits_left -= 64;
                } else {
                    let mut shift = 56u32;
                    self.back = 0;
                    self.back_bits = 64;
                    while self.bits_left >= 8 {
                        self.back |= u64::from(self.input[self.at]) << shift;
                        self.at += 1;
                        shift = shift.wrapping_sub(8);
                        self.bits_left -= 8;
                    }
                    if self.bits_left > 0 {
                        self.back |= u64::from(self.input[self.at]).wrapping_shl(shift);
                        self.at += 1;
                        self.bits_left = 0;
                    }
                }
            }
            if num_bits >= 64 {
                break;
            }
        }
        self.buffer_bits = 64;
    }

    /// Drops the first `n` bits of `buffer`.
    fn consume(&mut self, n: u32) {
        self.buffer = self.buffer.wrapping_shl(n);
        self.buffer_bits -= n as i32;
    }
}

impl FastHufDecoder {
    /// `fasthuf_decode`.
    fn decode(
        &self,
        input: &[u8],
        src: usize,
        num_src_bits: u64,
        dst: &mut [u16],
    ) -> Result<(), Error> {
        let mut bits = FastBits::new(input, src, num_src_bits);
        let mut dst_idx = 0usize;
        let t_min = self.table_min;
        let rle_sym = self.rle_symbol as u32;

        while dst_idx < dst.len() {
            let (symbol, code_len);
            if t_min <= bits.buffer {
                let table_idx = (bits.buffer >> INDEX_BIT_SHIFT) as usize;
                code_len = u32::from(self.table_code_len[table_idx]);
                symbol = self.table_symbol[table_idx];
            } else {
                if bits.buffer_bits < 64 {
                    bits.refill();
                }
                let mut len = TABLE_LOOKUP_BITS as usize + 1;
                while self.lj_base[len] > bits.buffer {
                    len += 1;
                }
                if len > self.max_code_length as usize {
                    return Err(Error::CorruptChunk);
                }
                let id = self.lj_offset[len].wrapping_add(bits.buffer >> (64 - len));
                if id < u64::from(self.num_symbols) {
                    symbol = self.id_to_symbol[id as usize] as i32;
                } else {
                    return Err(Error::CorruptChunk);
                }
                code_len = len as u32;
            }
            bits.consume(code_len);

            if symbol == rle_sym as i32 {
                if bits.buffer_bits < 8 {
                    bits.refill();
                }
                let rle_count = (bits.buffer >> 56) as u32;
                if dst_idx < 1 {
                    return Err(Error::CorruptChunk);
                }
                if dst_idx as u64 + u64::from(rle_count) > dst.len() as u64 {
                    return Err(Error::CorruptChunk);
                }
                if rle_count == 0 || rle_count >= i32::MAX as u32 {
                    return Err(Error::CorruptChunk);
                }
                let previous = dst[dst_idx - 1];
                dst[dst_idx..dst_idx + rle_count as usize].fill(previous);
                dst_idx += rle_count as usize;
                bits.buffer <<= 8;
                bits.buffer_bits -= 8;
            } else {
                dst[dst_idx] = symbol as u16;
                dst_idx += 1;
            }

            if bits.buffer_bits < TABLE_LOOKUP_BITS as i32 {
                bits.refill();
            }
        }
        if bits.bits_left != 0 {
            return Err(Error::CorruptChunk);
        }
        Ok(())
    }
}

/// Decompresses the OpenEXR 16-bit Huffman stream `compressed` into `out`
/// (`internal_huf_decompress`).
///
/// `out` must have the exact uncompressed symbol count of the stream.
///
/// # Errors
///
/// - [`Error::InvalidArgument`] if `compressed.len() < 20` while `out` is non-empty.
/// - [`Error::OutOfMemory`] or [`Error::CorruptChunk`] if the header, code table or bit stream
///   is truncated or damaged, matching OpenEXRCore's `internal_huf_decompress`.
pub fn decompress(compressed: &[u8], out: &mut [u16]) -> Result<(), Error> {
    let mut scratch = DecodeScratch::default();
    decompress_with_scratch(compressed, out, &mut scratch)
}

/// `internal_huf_decompress`: `compressed` into `raw`, reusing `scratch`.
pub(crate) fn decompress_with_scratch(
    compressed: &[u8],
    raw: &mut [u16],
    scratch: &mut DecodeScratch,
) -> Result<(), Error> {
    let n_compressed = compressed.len() as u64;
    let huf_info_block_size = 20u64;
    if n_compressed < 20 {
        if !raw.is_empty() {
            return Err(Error::InvalidArgument);
        }
        return Ok(());
    }
    let read_uint =
        |at: usize| u32::from_le_bytes(compressed[at..at + 4].try_into().expect("four bytes"));
    let im = read_uint(0);
    let i_max = read_uint(4);
    let n_bits = read_uint(12);
    if im as usize >= HUF_ENCSIZE || i_max as usize >= HUF_ENCSIZE {
        return Err(Error::CorruptChunk);
    }
    let mut ptr = 20usize;
    let n_bytes = u64::from(n_bits).div_ceil(8);
    if huf_info_block_size + n_bytes > n_compressed {
        return Err(Error::OutOfMemory);
    }

    if n_bits > 128 {
        scratch.fast.initialize_in_place(
            compressed,
            &mut ptr,
            n_compressed - huf_info_block_size,
            im,
            i_max,
            i_max as i32,
        )?;
        if ptr as u64 + n_bytes > n_compressed {
            return Err(Error::OutOfMemory);
        }
        scratch.fast.decode(compressed, ptr, u64::from(n_bits), raw)
    } else {
        scratch.freq.clear();
        scratch.freq.resize(HUF_ENCSIZE, 0);
        if scratch.hdec.len() < HUF_DECSIZE {
            scratch.hdec = vec![HufDec::default(); HUF_DECSIZE];
        } else {
            for pl in &mut scratch.hdec[..HUF_DECSIZE] {
                pl.len = 0;
                pl.lit = 0;
                pl.p = None;
            }
        }
        let mut n_left = n_compressed - 20;
        // (Its answer is not looked at.)
        let _ = unpack_enc_table(
            compressed,
            &mut ptr,
            &mut n_left,
            im,
            i_max,
            &mut scratch.freq,
        );
        if u64::from(n_bits) > 8 * n_left {
            return Err(Error::CorruptChunk);
        }
        build_dec_table(&scratch.freq, im, i_max, &mut scratch.hdec[..HUF_DECSIZE])?;
        decode(
            &scratch.freq,
            &scratch.hdec[..HUF_DECSIZE],
            compressed,
            ptr,
            u64::from(n_bits),
            i_max,
            raw,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_short_long_rle_and_full_alphabet() {
        // Empty slice.
        let empty = compress(&[]).unwrap();
        assert_eq!(empty, [] as [u8; 0]);
        decompress(&empty, &mut []).unwrap();
        assert_eq!(
            decompress(&empty, &mut [0u16; 1]),
            Err(Error::InvalidArgument)
        );

        // Short stream (<= 128 bits -> table decoder) and single-symbol RLE runs (> 255).
        let short = [0x3c00u16, 0x3c00, 0x0000, 0xff00, 0x3c00];
        let enc_short = compress(&short).unwrap();
        let mut dec_short = [0u16; 5];
        decompress(&enc_short, &mut dec_short).unwrap();
        assert_eq!(dec_short, short);

        let repeated = vec![0x1234u16; 1000];
        let enc_rep = compress(&repeated).unwrap();
        let mut dec_rep = vec![0u16; repeated.len()];
        decompress(&enc_rep, &mut dec_rep).unwrap();
        assert_eq!(dec_rep, repeated);

        // Full 16-bit alphabet (0..=65535 -> FastHufDecoder + deep codes > 14 bits).
        let mut full: Vec<u16> = (0..=u16::MAX).collect();
        // Skew frequencies to generate long codewords (> 12 and > 14 bits).
        for s in 0..30u16 {
            full.resize(full.len() + (1usize << (s / 2)), s);
        }
        let enc_full = compress(&full).unwrap();
        let mut dec_full = vec![0u16; full.len()];
        decompress(&enc_full, &mut dec_full).unwrap();
        assert_eq!(dec_full, full);
    }
}
