//! Pure-Rust Zstandard formatted dictionary training (`FASTCOVER`-inspired `d = 8` segment
//! selection + RFC 8878 entropy table generation).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use super::Level;
use super::common::{read64, write_le32};
use super::fse_compress;
use super::huf_compress::{self, HufCTable, HufCompressTables};
use super::zstd_compress::{CCtx, get_cparams_with_dict};
use super::zstd_compress_sequences::{
    DEFAULT_MAX_OFF, LL_FSE_LOG, MAX_LL, MAX_ML, ML_FSE_LOG, OFF_FSE_LOG,
};
use super::zstd_decompress::Dictionary;
use super::zstd_ldm::xxh64;

/// Minimum `max_dict_size` accepted by [`Dictionary::train`] (256 bytes, matching `ZDICT_DICTSIZE_MIN`).
const MIN_DICT_SIZE: usize = 256;

/// Formatted Zstandard dictionary magic number (`0xEC30A437`, RFC 8878 Section 5).
const ZSTD_DICT_MAGIC: u32 = 0xEC30_A437;

/// Hash prime for 8-byte `d`-mers (`PRIME8BYTES` from `fastcover.c`).
const PRIME_8_BYTES: u64 = 0xCF1B_BCDC_B7A5_6463;

/// Log2 of the `FASTCOVER` d-mer frequency table (`65,536` entries).
const DMER_TABLE_LOG: u32 = 16;
const DMER_TABLE_SIZE: usize = 1 << DMER_TABLE_LOG;

/// Maximum total corpus bytes sampled during training to keep training fast and bounded.
const MAX_CORPUS_BYTES: usize = 4 * 1024 * 1024;

/// Why training a Zstandard [`Dictionary`] with [`Dictionary::train`] or
/// [`Dictionary::from_samples`] could not proceed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrainError {
    /// Fewer than 2 training samples were provided.
    TooFewSamples,
    /// `max_dict_size` is smaller than 256 bytes (`ZDICT_DICTSIZE_MIN`), which cannot hold a
    /// valid RFC 8878 formatted dictionary header and content suffix.
    SmallBuffer,
    /// All samples were empty or contained fewer than 8 total bytes.
    EmptySamples,
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TrainError::TooFewSamples => {
                "too few training samples provided (at least 2 samples are required)"
            }
            TrainError::SmallBuffer => {
                "dictionary buffer capacity is too small (must be at least 256 bytes)"
            }
            TrainError::EmptySamples => {
                "training samples are empty or contain fewer than 8 bytes in total"
            }
        })
    }
}

impl core::error::Error for TrainError {}

#[inline]
fn hash_dmer8(data: &[u8], pos: usize) -> usize {
    (read64(data, pos).wrapping_mul(PRIME_8_BYTES) >> (64 - DMER_TABLE_LOG)) as usize
}

fn build_dmer_corpus(samples: &[&[u8]]) -> (Vec<u8>, Vec<u32>) {
    let mut corpus = Vec::new();
    let mut freqs = vec![0u32; DMER_TABLE_SIZE];
    let mut seen_stamp = vec![0u16; DMER_TABLE_SIZE];
    let mut sample_id = 0u16;

    for &sample in samples {
        if sample.is_empty() {
            continue;
        }
        let take = sample.len().min(MAX_CORPUS_BYTES - corpus.len());
        if take == 0 {
            break;
        }
        let start = corpus.len();
        corpus.extend_from_slice(&sample[..take]);
        sample_id = sample_id.wrapping_add(1);
        if sample_id == 0 {
            seen_stamp.fill(0);
            sample_id = 1;
        }
        let slice = &corpus[start..];
        if slice.len() >= 8 {
            for pos in 0..=slice.len() - 8 {
                let h = hash_dmer8(slice, pos);
                if seen_stamp[h] == sample_id {
                    freqs[h] = freqs[h].saturating_add(1);
                } else {
                    seen_stamp[h] = sample_id;
                    // Cross-sample presence carries primary weight; intra-sample repeats add 1.
                    freqs[h] = freqs[h].saturating_add(4);
                }
            }
        }
    }
    (corpus, freqs)
}

/// Selects recurring substrings across `samples` using `FASTCOVER`-inspired `d = 8` d-mer
/// frequency scoring and deduplication, placing the highest-scoring segments at the suffix of
/// the returned raw content buffer (where Zstandard backreference offsets are smallest).
fn select_fastcover_content(samples: &[&[u8]], raw_budget: usize) -> Vec<u8> {
    let (corpus, mut freqs) = build_dmer_corpus(samples);
    if corpus.len() <= 8 || raw_budget == 0 {
        return corpus;
    }

    let num_dmers = corpus.len() - 7;
    let seg_dmers = raw_budget.div_ceil(8).clamp(24, 256).min(num_dmers);
    let step = (num_dmers / 32_768).max(1);

    let mut chosen_segments: Vec<&[u8]> = Vec::new();
    let mut total_selected = 0usize;

    while total_selected < raw_budget && chosen_segments.len() < 256 {
        let mut best_score = 0u64;
        let mut best_pos = 0usize;

        if step == 1 {
            let mut window_score = 0u64;
            for p in 0..seg_dmers {
                window_score += u64::from(freqs[hash_dmer8(&corpus, p)]);
            }
            best_score = window_score;
            for p in 1..=num_dmers - seg_dmers {
                window_score -= u64::from(freqs[hash_dmer8(&corpus, p - 1)]);
                window_score += u64::from(freqs[hash_dmer8(&corpus, p + seg_dmers - 1)]);
                if window_score > best_score {
                    best_score = window_score;
                    best_pos = p;
                }
            }
        } else {
            let mut p = 0usize;
            while p + seg_dmers <= num_dmers {
                let mut score = 0u64;
                for i in 0..seg_dmers {
                    score += u64::from(freqs[hash_dmer8(&corpus, p + i)]);
                }
                if score > best_score {
                    best_score = score;
                    best_pos = p;
                }
                p += step;
            }
        }

        if best_score <= 4 {
            break;
        }

        let mut trim_start = best_pos;
        let mut trim_end_dmer = best_pos + seg_dmers - 1;
        while trim_start < trim_end_dmer && freqs[hash_dmer8(&corpus, trim_start)] == 0 {
            trim_start += 1;
        }
        while trim_end_dmer > trim_start && freqs[hash_dmer8(&corpus, trim_end_dmer)] == 0 {
            trim_end_dmer -= 1;
        }

        for p in trim_start..=trim_end_dmer {
            freqs[hash_dmer8(&corpus, p)] = 0;
        }

        let byte_end = (trim_end_dmer + 8).min(corpus.len());
        let seg = &corpus[trim_start..byte_end];
        let keep = seg.len().min(raw_budget - total_selected);
        chosen_segments.push(&seg[seg.len() - keep..]);
        total_selected += keep;
    }

    let mut raw = Vec::with_capacity(raw_budget);
    if chosen_segments.is_empty() {
        let take = corpus.len().min(raw_budget);
        raw.extend_from_slice(&corpus[corpus.len() - take..]);
        return raw;
    }

    for seg in chosen_segments.into_iter().rev() {
        raw.extend_from_slice(seg);
    }
    if raw.len() < 8 {
        let pad = (8 - raw.len()).min(corpus.len());
        let mut padded = corpus[corpus.len() - pad..].to_vec();
        padded.extend_from_slice(&raw);
        raw = padded;
    }
    raw
}

fn write_trained_fse_table(
    counts: &[u32],
    max_symbol: u32,
    max_log: u32,
    out: &mut Vec<u8>,
) -> Result<(), ()> {
    let mut scaled = [0u32; 64];
    let symbols = max_symbol as usize + 1;
    let mut sum: usize = counts[..symbols].iter().map(|&c| c as usize).sum();
    // Ensure `sum` is large enough that `optimal_table_log` picks `>= min_table_log` cleanly.
    let factor = if sum < 2048 {
        (2048 / sum.max(1)).max(1) as u32
    } else {
        1
    };
    sum = 0;
    for s in 0..symbols {
        scaled[s] = counts[s].max(1).saturating_mul(factor);
        sum += scaled[s] as usize;
    }

    let table_log = fse_compress::optimal_table_log(max_log, sum, max_symbol);
    let mut norm = [0i16; 64];
    let actual_log =
        fse_compress::normalize_count(&mut norm, table_log, &scaled, sum, max_symbol, true)
            .map_err(|_| ())?;
    if actual_log == 0 {
        return Err(());
    }
    let mut buf = [0u8; 256];
    let n = fse_compress::write_ncount(&mut buf, &norm, max_symbol, actual_log).map_err(|_| ())?;
    out.extend_from_slice(&buf[..n]);
    Ok(())
}

fn build_trained_entropy_bytes(
    lit_counts: &[u32; 256],
    of_counts: &[u32; 32],
    ml_counts: &[u32; 53],
    ll_counts: &[u32; 36],
) -> Result<Vec<u8>, TrainError> {
    let mut huf_wksp = HufCompressTables::new();
    let mut flat_lits = Vec::with_capacity(4096);
    let max_lit_c = lit_counts.iter().copied().max().unwrap_or(1);
    let lit_shift = if max_lit_c > 512 {
        32 - (max_lit_c / 256).leading_zeros()
    } else {
        0
    };
    let mut max_reps = 0usize;
    let mut max_sym_idx = 0usize;
    for (sym, &c) in lit_counts.iter().enumerate() {
        let reps = ((c >> lit_shift).max(1)) as usize;
        if reps > max_reps {
            max_reps = reps;
            max_sym_idx = sym;
        }
        flat_lits.resize(flat_lits.len() + reps, sym as u8);
    }
    // Ensure at least two distinct Huffman weights exist across 0..=255 so `HUF_writeCTable`
    // always FSE-compresses the 255 weights instead of hitting the uniform-8-bit RLE edge case.
    if max_reps <= 2 {
        flat_lits.resize(flat_lits.len() + 8, max_sym_idx as u8);
    }
    let (_, max_sym) = huf_compress::count_literals(&mut huf_wksp, &flat_lits);
    let mut huf_ctable: HufCTable = [0; 257];
    let huf_log = huf_compress::build_table_for_counts(
        &mut huf_wksp,
        &mut huf_ctable,
        flat_lits.len(),
        max_sym,
        11,
        true,
    )
    .map_err(|_| TrainError::SmallBuffer)?;
    let mut huf_header = [0u8; 128];
    let huf_size = huf_compress::write_table(&mut huf_header, &huf_ctable, max_sym, huf_log)
        .map_err(|_| TrainError::SmallBuffer)?;

    // Build FSE normalized count tables in RFC 8878 Section 5 order: OF, ML, LL.
    let mut entropy_bytes = Vec::with_capacity(huf_size + 128);
    entropy_bytes.extend_from_slice(&huf_header[..huf_size]);
    write_trained_fse_table(of_counts, DEFAULT_MAX_OFF, OFF_FSE_LOG, &mut entropy_bytes)
        .map_err(|()| TrainError::SmallBuffer)?;
    write_trained_fse_table(ml_counts, MAX_ML, ML_FSE_LOG, &mut entropy_bytes)
        .map_err(|()| TrainError::SmallBuffer)?;
    write_trained_fse_table(ll_counts, MAX_LL, LL_FSE_LOG, &mut entropy_bytes)
        .map_err(|()| TrainError::SmallBuffer)?;
    Ok(entropy_bytes)
}

impl Dictionary {
    /// Trains a formatted RFC 8878 Zstandard dictionary (`<= max_dict_size` bytes) from
    /// representative `samples` in pure, safe Rust.
    ///
    /// Uses `FASTCOVER`-inspired `d = 8` d-mer frequency scoring and deduplication to extract
    /// recurring substrings across `samples`, trial-parses `samples` against the selected raw
    /// dictionary content to gather literal and sequence distributions, builds valid Zstandard
    /// Huffman literal weights and normalized FSE tables (`OF`, `ML`, `LL`) with `[1, 4, 8]`
    /// repeat offsets, and serializes a deterministic formatted dictionary (`0xEC30A437` magic +
    /// non-zero `XXH64` `Dictionary_ID`).
    ///
    /// # Errors
    ///
    /// - [`TrainError::TooFewSamples`] if `samples.len() < 2`.
    /// - [`TrainError::EmptySamples`] if the samples contain fewer than 8 total bytes.
    /// - [`TrainError::SmallBuffer`] if `max_dict_size < 256`.
    pub fn train(samples: &[&[u8]], max_dict_size: usize) -> Result<Vec<u8>, TrainError> {
        if samples.len() < 2 {
            return Err(TrainError::TooFewSamples);
        }
        let total_bytes: usize = samples.iter().map(|s| s.len()).sum();
        if total_bytes < 8 {
            return Err(TrainError::EmptySamples);
        }
        if max_dict_size < MIN_DICT_SIZE {
            return Err(TrainError::SmallBuffer);
        }

        let initial_raw_budget = max_dict_size.saturating_sub(140).max(8);
        let raw_candidates = select_fastcover_content(samples, initial_raw_budget);

        let mut lit_counts = [1u32; 256];
        let mut of_counts = [1u32; 32];
        let mut ml_counts = [1u32; 53];
        let mut ll_counts = [1u32; 36];

        let dict_stub = Dictionary::parse(&raw_candidates).unwrap_or_default();
        let stride = (samples.len() / 128).max(1);
        let mut combined = Vec::new();
        let cparams = get_cparams_with_dict(Level::DEFAULT.get(), 4096, raw_candidates.len());
        let mut cctx = CCtx::new_streaming(
            Level::DEFAULT,
            Some(cparams.window_log.max(14)),
            raw_candidates.len(),
        );

        for (idx, &sample) in samples.iter().enumerate() {
            if !idx.is_multiple_of(stride) || sample.is_empty() {
                continue;
            }
            let sample_cap = sample.len().min(65_536);
            for &b in &sample[..sample_cap] {
                lit_counts[b as usize] = lit_counts[b as usize].saturating_add(1);
            }
            cctx.reset_streaming(
                Level::DEFAULT,
                Some(cparams.window_log.max(14)),
                raw_candidates.len(),
            );
            combined.clear();
            combined.extend_from_slice(&raw_candidates);
            combined.extend_from_slice(&sample[..sample_cap]);
            cctx.load_dictionary(&dict_stub, &combined[..raw_candidates.len()]);
            cctx.collect_sample_stats(
                &combined,
                raw_candidates.len(),
                &mut lit_counts,
                &mut of_counts,
                &mut ml_counts,
                &mut ll_counts,
            );
        }

        let entropy_bytes =
            build_trained_entropy_bytes(&lit_counts, &of_counts, &ml_counts, &ll_counts)?;

        let fixed_overhead = 8 + entropy_bytes.len() + 12;
        if fixed_overhead + 8 > max_dict_size {
            return Err(TrainError::SmallBuffer);
        }
        let max_raw_len = max_dict_size - fixed_overhead;
        let final_raw = if raw_candidates.len() > max_raw_len {
            &raw_candidates[raw_candidates.len() - max_raw_len..]
        } else {
            &raw_candidates[..]
        };

        let dict_id = ((xxh64(final_raw, 0) as u32) & 0x7FFF_FFFF).max(32_768);

        let mut out = Vec::with_capacity(fixed_overhead + final_raw.len());
        out.resize(8, 0);
        write_le32(&mut out, 0, ZSTD_DICT_MAGIC);
        write_le32(&mut out, 4, dict_id);
        out.extend_from_slice(&entropy_bytes);
        let rep_pos = out.len();
        out.resize(rep_pos + 12, 0);
        write_le32(&mut out, rep_pos, 1);
        write_le32(&mut out, rep_pos + 4, 4);
        write_le32(&mut out, rep_pos + 8, 8);
        out.extend_from_slice(final_raw);

        Ok(out)
    }

    /// Trains a formatted RFC 8878 Zstandard dictionary from `samples` (`<= max_dict_size` bytes)
    /// and immediately parses it into a ready-to-use [`Dictionary`].
    ///
    /// # Errors
    ///
    /// Returns a [`TrainError`] under the same conditions as [`Dictionary::train`].
    pub fn from_samples(samples: &[&[u8]], max_dict_size: usize) -> Result<Dictionary, TrainError> {
        let bytes = Self::train(samples, max_dict_size)?;
        Dictionary::new(&bytes).map_err(|_| TrainError::SmallBuffer)
    }
}
