//! Generator of random but valid streams.
//!
//! Encoders use a fraction of what the format allows. To cover the rest, the
//! decoder itself runs with a [`Generator`] in place of the arithmetic
//! decoder: whenever the syntax asks for a bin, the generator draws one and
//! encodes it. The result is a stream with random contents that exercises
//! tiles, wavefronts, dependent slices, PCM blocks, all kinds of motion and
//! so on.
//!
//! The streams mean something only if an independent decoder agrees on the
//! pictures. `tests/data` holds a selection with the checksums of such
//! decoders; to make more, run
//!
//! `STRESS_DIR=/some/dir STRESS_SEEDS=0..500 cargo test --release generate -- --ignored`

use crate::cabac::{Cabac, Context};
use crate::ctu::{Carry, SliceDecoder};
use crate::params::{CtbLayout, Pps, Sps};
use crate::picture::Picture;
use crate::reference::RefPicture;
use crate::slice::SliceHeader;
use crate::work::RefLists;
use crate::{split_annex_b, Decoder, Options};
use std::collections::VecDeque;
use std::sync::Arc;

/// SplitMix64
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() % n as u64) as u32
    }

    fn range(&mut self, min: i32, max: i32) -> i32 {
        min + self.below((max - min + 1) as u32) as i32
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    used: u32,
}

impl BitWriter {
    fn bit(&mut self, b: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        if let Some(last) = self.bytes.last_mut() {
            *last |= (b as u8) << (7 - self.used);
        }
        self.used = (self.used + 1) % 8;
    }

    fn bits(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.bit(v >> i & 1 == 1);
        }
    }

    fn ue(&mut self, v: u32) {
        let n = 32 - (v + 1).leading_zeros();
        self.bits(0, n - 1);
        self.bits(v + 1, n);
    }

    fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { 2 * v.unsigned_abs() });
    }

    /// A one bit and zeros up to the byte boundary.
    fn trailing(&mut self) {
        self.bit(true);
        self.used = 0;
    }
}

/// Draws bins and encodes them (H.265 9.3.4.x, the encoder side of CABAC).
pub(crate) struct Generator {
    rng: Rng,
    out: BitWriter,
    low: u32,
    range: u32,
    outstanding: u32,
    first_bit: bool,
    /// Ends of all substreams but the last one, in bytes.
    substream_ends: Vec<usize>,
    /// CTBs left in the slice segment.
    ctbs: usize,
    pcm_percent: u32,
}

impl Generator {
    fn new(rng: Rng, ctbs: usize, pcm_percent: u32) -> Generator {
        Generator {
            rng,
            out: BitWriter::default(),
            low: 0,
            range: 510,
            outstanding: 0,
            first_bit: true,
            substream_ends: Vec::new(),
            ctbs,
            pcm_percent,
        }
    }

    fn put(&mut self, b: bool) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.out.bit(b);
        }
        for _ in 0..std::mem::take(&mut self.outstanding) {
            self.out.bit(!b);
        }
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put(false);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put(true);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    pub fn bin(&mut self, ctx: &mut Context) -> bool {
        // Draw with the probability that the context assumes.
        let lps_probability = 0.5 * 0.949_2_f64.powi(ctx.state() as i32);
        let lps = (self.rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < lps_probability;
        let bin = ctx.most_probable() ^ lps;
        let lps_range = ctx.range_lps(self.range);
        self.range -= lps_range;
        if lps {
            self.low += self.range;
            self.range = lps_range;
        }
        ctx.update(bin);
        self.renormalize();
        bin
    }

    pub fn bypass(&mut self) -> bool {
        let bin = self.rng.chance(50);
        self.low <<= 1;
        if bin {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put(true);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put(false);
        } else {
            self.low -= 512;
            self.outstanding += 1;
        }
        bin
    }

    pub fn align_bypass(&mut self) {
        self.range = 256;
    }

    pub fn terminate(&mut self, bin: bool) -> bool {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
            self.renormalize();
            self.put(self.low >> 9 & 1 == 1);
            self.out.bits((self.low >> 7 & 3) | 1, 2);
            self.out.used = 0;
            (self.low, self.range, self.first_bit) = (0, 510, true);
        } else {
            self.renormalize();
        }
        bin
    }

    pub fn pcm_flag(&mut self) -> bool {
        let bin = self.rng.chance(self.pcm_percent);
        self.terminate(bin)
    }

    pub fn end_of_slice_segment(&mut self) -> bool {
        self.ctbs -= 1;
        self.terminate(self.ctbs == 0)
    }

    pub fn next_substream(&mut self) {
        self.substream_ends.push(self.out.bytes.len());
    }

    pub fn raw_bytes(&mut self, len: usize) -> &'static [u8] {
        let base = self.rng.next() as u8;
        let raw: Vec<u8> = (0..len).map(|_| base ^ (self.rng.next() & 0x33) as u8).collect();
        self.out.bytes.extend(&raw);
        raw.leak()
    }
}

fn escape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut zeros = 0;
    for &b in data {
        if zeros == 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

fn push_nal(stream: &mut Vec<u8>, kind: u8, payload: &[u8]) {
    stream.extend([0, 0, 0, 1, kind << 1, 1]);
    stream.extend(escape(payload));
}

fn scaling_lists(w: &mut BitWriter, rng: &mut Rng) {
    for size in 0..4 {
        let count = if size == 3 { 2 } else { 6 };
        for matrix in 0..count {
            let explicit = rng.chance(60);
            w.bit(explicit);
            if !explicit {
                w.ue(rng.below(matrix + 1));
                continue;
            }
            let mut last = 8;
            if size > 1 {
                last = rng.range(1, 60);
                w.se(last - 8);
            }
            for _ in 0..if size == 0 { 16 } else { 64 } {
                let next = (last + rng.range(-6, 8)).clamp(1, 255);
                w.se(next - last);
                last = next;
            }
        }
    }
}

/// Seeds from here on use the coding tools of the range extensions.
const FIRST_EXTENDED: u64 = 100_000;
/// Seeds from here on have more than 12 bits per sample as well.
const FIRST_DEEP: u64 = 200_000;

struct Config {
    /// Range extension tools are in use, except for those that FFmpeg and
    /// libde265 ignore: extended precision and bypass alignment.
    extended: bool,
    /// Those two as well.
    all_tools: bool,
    ctb_log2: u32,
    wavefront: bool,
    tiles: Option<(Vec<u32>, Vec<u32>)>,
    chroma: u32,
    depth_luma: u32,
    sao: bool,
    dependent_slices: bool,
    filter_across_slices: bool,
    pcm: bool,
    init_qp: i32,
    poc_bits: u32,
    long_term: bool,
    temporal_mvp: bool,
    cabac_init: bool,
    /// For P and for B slices.
    weighted: [bool; 2],
    lists_modification: bool,
}

fn write_profile(w: &mut BitWriter) {
    // Format range extensions profile, which allows all of this.
    w.bits(4, 8);
    w.bits(1 << 27, 32);
    w.bits(0b1000, 4);
    w.bits(0, 32);
    w.bits(0, 12);
    w.bits(153, 8);
}

fn vps() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.bits(0b0000_1100_0000_0001, 16);
    w.bits(0xffff, 16);
    write_profile(&mut w);
    w.bit(true);
    w.ue(1);
    w.ue(0);
    w.ue(0);
    w.bits(0, 6);
    w.ue(0);
    w.bits(0, 2);
    w.trailing();
    w.bytes
}

fn sps(rng: &mut Rng, c: &Config, width: u32, height: u32, min_cb: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.bits(1, 8);
    write_profile(&mut w);
    w.ue(0);
    w.ue(c.chroma);
    if c.chroma == 3 {
        w.bit(false);
    }
    w.ue(width);
    w.ue(height);
    w.bit(false);
    w.ue(c.depth_luma - 8);
    w.ue(c.depth_luma - 8);
    w.ue(c.poc_bits - 4);
    w.bit(true);
    w.ue(7);
    w.ue(4);
    w.ue(0);
    w.ue(min_cb - 3);
    w.ue(c.ctb_log2 - min_cb);
    let min_tb = 2 + rng.below(min_cb - 2);
    let max_tb = rng.range(min_tb as i32, c.ctb_log2.min(5) as i32) as u32;
    w.ue(min_tb - 2);
    w.ue(max_tb - min_tb);
    w.ue(rng.below(c.ctb_log2 - min_tb + 1));
    w.ue(rng.below(c.ctb_log2 - min_tb + 1));
    let scaling = rng.chance(35);
    w.bit(scaling);
    if scaling {
        let explicit = rng.chance(60);
        w.bit(explicit);
        if explicit {
            scaling_lists(&mut w, rng);
        }
    }
    w.bit(rng.chance(70)); // asymmetric partitions
    w.bit(c.sao);
    w.bit(c.pcm);
    if c.pcm {
        w.bits(rng.below(c.depth_luma), 4);
        w.bits(rng.below(c.depth_luma), 4);
        let min = min_cb.min(5);
        let max = rng.range(min as i32, c.ctb_log2.min(5) as i32) as u32;
        w.ue(min - 3);
        w.ue(max - min);
        w.bit(rng.chance(50));
    }
    w.ue(0);
    w.bit(c.long_term);
    if c.long_term {
        w.ue(0);
    }
    w.bit(c.temporal_mvp);
    w.bit(rng.chance(50));
    w.bit(false);
    w.bit(c.extended);
    if c.extended {
        w.bits(0b1000_0000, 8);
        for tool in 0..9 {
            // extended_precision_processing_flag, cabac_bypass_alignment_enabled_flag
            let allowed = c.all_tools || !matches!(tool, 4 | 8);
            w.bit(allowed && rng.chance(50));
        }
    }
    w.trailing();
    w.bytes
}

fn pps(rng: &mut Rng, c: &Config, sps: &Sps, min_cb: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.ue(0);
    w.ue(0);
    w.bit(c.dependent_slices);
    w.bit(false);
    w.bits(0, 3);
    w.bit(rng.chance(50));
    w.bit(c.cabac_init);
    w.ue(0);
    w.ue(0);
    w.se(c.init_qp - 26);
    w.bit(rng.chance(50));
    let transform_skip = rng.chance(50);
    w.bit(transform_skip);
    let qp_delta = rng.chance(60);
    w.bit(qp_delta);
    if qp_delta {
        w.ue(rng.below(c.ctb_log2 - min_cb + 1));
    }
    w.se(rng.range(-12, 12));
    w.se(rng.range(-12, 12));
    w.bit(true); // slice chroma QP offsets
    w.bit(c.weighted[0]);
    w.bit(c.weighted[1]);
    w.bit(rng.chance(30));
    w.bit(c.tiles.is_some());
    w.bit(c.wavefront);
    if let Some((columns, rows)) = &c.tiles {
        w.ue(columns.len() as u32 - 1);
        w.ue(rows.len() as u32 - 1);
        w.bit(false);
        for v in columns[..columns.len() - 1].iter().chain(&rows[..rows.len() - 1]) {
            w.ue(v - 1);
        }
        w.bit(rng.chance(50));
    }
    w.bit(c.filter_across_slices);
    w.bit(true); // deblocking control
    w.bit(true); // override enabled
    let disabled = rng.chance(20);
    w.bit(disabled);
    if !disabled {
        w.se(rng.range(-6, 6));
        w.se(rng.range(-6, 6));
    }
    // libde265 refuses lists that the SPS does not enable.
    let scaling = sps.scaling.is_some() && rng.chance(50);
    w.bit(scaling);
    if scaling {
        scaling_lists(&mut w, rng);
    }
    w.bit(c.lists_modification);
    w.ue(rng.below(c.ctb_log2 - 1)); // parallel merge level
    w.bit(false);
    w.bit(c.extended);
    if c.extended {
        w.bits(0b1000_0000, 8);
        if transform_skip {
            w.ue(rng.below(sps.max_tb_log2 - 1));
        }
        w.bit(c.chroma == 3 && rng.chance(60));
        let qp_offsets = c.chroma != 0 && rng.chance(50);
        w.bit(qp_offsets);
        if qp_offsets {
            w.ue(rng.below(c.ctb_log2 - min_cb + 1));
            let count = rng.below(6);
            w.ue(count);
            for _ in 0..2 * (count + 1) {
                w.se(rng.range(-12, 12));
            }
        }
        w.ue(rng.below(c.depth_luma.max(10) - 9));
        w.ue(rng.below(c.depth_luma.max(10) - 9));
    }
    w.trailing();
    w.bytes
}

/// Splits `total` into random positive parts.
fn split(rng: &mut Rng, total: u32) -> Vec<u32> {
    let mut left = total;
    let mut parts = Vec::new();
    while left > 0 && parts.len() < 5 {
        let part = 1 + rng.below(left);
        parts.push(part);
        left -= part;
    }
    if let Some(last) = parts.last_mut() {
        *last += left;
    }
    parts
}

/// Chooses the slice segments of a picture as (CTB count, dependent).
fn plan_segments(
    rng: &mut Rng,
    c: &Config,
    layout: &CtbLayout,
    width: usize,
) -> VecDeque<(usize, bool)> {
    let total = layout.ts_to_rs.len();
    let end_percent = [0, 2, 10, 40][rng.below(4) as usize];
    let whole_tiles = rng.chance(50);
    let mut segments = VecDeque::new();
    let mut count = 0;
    let mut dependent = false;
    let mut segment_mid_row = false;
    let mut slice_mid_row = false;
    for ts in 0..total {
        count += 1;
        let next = layout.ts_to_rs.get(ts + 1).map(|&rs| rs as usize);
        let rs = layout.ts_to_rs[ts] as usize;
        let tile_end = next.map_or(true, |n| layout.tile_id[n] != layout.tile_id[rs]);
        let row_end = (rs + 1) % width == 0;
        let mut end = rng.chance(end_percent);
        let mut next_independent = false;
        if c.tiles.is_some() {
            if whole_tiles {
                end &= tile_end;
            } else if tile_end {
                (end, next_independent) = (true, true);
            }
        }
        if c.wavefront && row_end {
            end |= segment_mid_row || slice_mid_row;
            next_independent = slice_mid_row;
        }
        if end || next.is_none() {
            segments.push_back((count, dependent));
            count = 0;
            dependent = c.dependent_slices && !next_independent && rng.chance(60);
            segment_mid_row = !row_end;
            if !dependent {
                slice_mid_row = !row_end;
            }
        }
    }
    segments
}

/// A picture that is kept as a reference.
#[derive(Clone, Copy)]
struct Kept {
    poc: i32,
    long_term: bool,
}

/// The choices of a picture that all of its slices share.
struct PicturePlan {
    poc: i32,
    /// References with a flag whether the current picture uses them, in the
    /// order of the initial list 0: before, after, long-term.
    refs: Vec<(Kept, bool)>,
    /// POC of the collocated picture.
    collocated: Option<i32>,
}

impl PicturePlan {
    fn used(&self, list: u32) -> Vec<i32> {
        let group = |test: &dyn Fn(&Kept) -> bool| -> Vec<i32> {
            let picked = self.refs.iter().filter(|(k, used)| *used && test(k));
            picked.map(|(k, _)| k.poc).collect()
        };
        let before = group(&|k| !k.long_term && k.poc < self.poc);
        let after = group(&|k| !k.long_term && k.poc > self.poc);
        let long = group(&|k| k.long_term);
        if list == 0 {
            [before, after, long].concat()
        } else {
            [after, before, long].concat()
        }
    }
}

/// Writes the short-term set and the long-term pictures of a slice header.
fn write_references(w: &mut BitWriter, c: &Config, plan: &PicturePlan) {
    w.bits(plan.poc as u32 & ((1 << c.poc_bits) - 1), c.poc_bits);
    w.bit(false); // no set from the SPS
    let short = |after: bool| {
        plan.refs.iter().filter(move |(k, _)| !k.long_term && (k.poc > plan.poc) == after)
    };
    w.ue(short(false).count() as u32);
    w.ue(short(true).count() as u32);
    for after in [false, true] {
        let mut last = plan.poc;
        for (k, used) in short(after) {
            w.ue(k.poc.abs_diff(last) - 1);
            w.bit(*used);
            last = k.poc;
        }
    }
    if c.long_term {
        let long = || plan.refs.iter().filter(|(k, _)| k.long_term);
        w.ue(long().count() as u32);
        let mut last_cycle = 0;
        for (k, used) in long() {
            w.bits(k.poc as u32 & ((1 << c.poc_bits) - 1), c.poc_bits);
            w.bit(*used);
            let cycle = ((plan.poc >> c.poc_bits) - (k.poc >> c.poc_bits)) as u32;
            w.bit(true);
            w.ue(cycle - last_cycle);
            last_cycle = cycle;
        }
    }
    if c.temporal_mvp {
        w.bit(plan.collocated.is_some());
    }
}

/// Writes the part of a slice header that only P and B slices have.
fn write_inter_fields(
    w: &mut BitWriter,
    rng: &mut Rng,
    c: &Config,
    sps: &Sps,
    plan: &PicturePlan,
    b: bool,
) {
    let total = plan.used(0).len() as u32;
    let lists = if b { 2 } else { 1 };
    // Draw lists until the collocated picture is in one of them.
    let (counts, orders, collocated) = loop {
        let counts = [1 + rng.below(6), 1 + rng.below(6)];
        let mut orders: [Option<Vec<u32>>; 2] = [None, None];
        let mut found = Vec::new();
        for l in 0..lists {
            let modified = c.lists_modification && total > 1 && rng.chance(50);
            if modified {
                orders[l] = Some((0..counts[l]).map(|_| rng.below(total)).collect());
            }
            let initial = plan.used(l as u32);
            for i in 0..counts[l] {
                let entry = orders[l].as_ref().map_or(i % total, |o| o[i as usize]);
                if Some(initial[entry as usize]) == plan.collocated {
                    found.push((l, i));
                }
            }
        }
        if plan.collocated.is_none() {
            break (counts, orders, (0, 0));
        }
        if !found.is_empty() {
            break (counts, orders, found[rng.below(found.len() as u32) as usize]);
        }
    };
    w.bit(true);
    for n in &counts[..lists] {
        w.ue(n - 1);
    }
    if c.lists_modification && total > 1 {
        for order in &orders[..lists] {
            w.bit(order.is_some());
            for entry in order.iter().flatten() {
                w.bits(*entry, total.next_power_of_two().trailing_zeros());
            }
        }
    }
    if b {
        w.bit(rng.chance(30)); // mvd_l1_zero_flag
    }
    if c.cabac_init {
        w.bit(rng.chance(50));
    }
    if plan.collocated.is_some() {
        if b {
            w.bit(collocated.0 == 0);
        }
        if counts[collocated.0] > 1 {
            w.ue(collocated.1);
        }
    }
    if c.weighted[b as usize] {
        let has_chroma = c.chroma != 0;
        let high_precision = sps.tools.high_precision_offsets;
        let half = if high_precision { 1 << (c.depth_luma - 1) } else { 128 };
        let luma = rng.below(8);
        w.ue(luma);
        if has_chroma {
            w.se(rng.below(8) as i32 - luma as i32);
        }
        for n in &counts[..lists] {
            let flags: Vec<_> =
                (0..*n).map(|_| [rng.chance(50), has_chroma && rng.chance(50)]).collect();
            flags.iter().for_each(|f| w.bit(f[0]));
            if has_chroma {
                flags.iter().for_each(|f| w.bit(f[1]));
            }
            for [luma, chroma] in flags {
                if luma {
                    w.se(rng.range(-60, 60));
                    w.se(rng.range(-half, half - 1));
                }
                if chroma {
                    for _ in 0..2 {
                        w.se(rng.range(-60, 60));
                        w.se(rng.range(-4 * half, 4 * half - 1));
                    }
                }
            }
        }
    }
    w.ue(rng.below(5)); // five_minus_max_num_merge_cand
}

/// Produces one stream, or `None` if the random contents break a limit of
/// the format.
fn generate(seed: u64) -> Option<Vec<u8>> {
    let rng = &mut Rng(seed);
    let ctb_log2 = 4 + rng.below(3);
    let min_cb = 3 + rng.below((ctb_log2 - 2).min(2));
    let unit = 1 << min_cb;
    let width = (8 + rng.below(200)).div_ceil(unit) * unit;
    let height = (8 + rng.below(200)).div_ceil(unit) * unit;
    let in_ctbs = |v: u32| v.div_ceil(1 << ctb_log2);
    let parallel = rng.below(3);
    let extended = seed >= FIRST_EXTENDED;
    let deep = seed >= FIRST_DEEP;
    let config = Config {
        extended,
        all_tools: extended && seed % 4 == 0,
        ctb_log2,
        wavefront: parallel == 1,
        tiles: (parallel == 2 && in_ctbs(width) * in_ctbs(height) > 1)
            .then(|| (split(rng, in_ctbs(width)), split(rng, in_ctbs(height)))),
        chroma: if extended { [0, 1, 2, 3, 3, 3] } else { [1, 1, 1, 0, 2, 3] }
            [rng.below(6) as usize],
        depth_luma: if deep { [13, 14, 15, 16] } else { [8, 8, 10, 12] }[rng.below(4) as usize],
        sao: rng.chance(60),
        dependent_slices: rng.chance(50),
        filter_across_slices: rng.chance(60),
        pcm: rng.chance(40),
        // High QPs turn random levels into coefficients that saturate, where
        // decoders optimized for real streams go separate ways.
        init_qp: rng.range(8, 18),
        poc_bits: 4 + rng.below(5),
        long_term: rng.chance(40),
        temporal_mvp: rng.chance(75),
        cabac_init: rng.chance(50),
        weighted: [rng.chance(40), rng.chance(40)],
        lists_modification: rng.chance(50),
    };
    let config = Config {
        // A single tile must not be signalled as tiles.
        tiles: config.tiles.clone().filter(|(c, r)| c.len() * r.len() > 1),
        ..config
    };
    let sps_bytes = sps(rng, &config, width, height, min_cb);
    let sps = Arc::new(Sps::parse(&sps_bytes).unwrap());
    let pps_bytes = pps(rng, &config, &sps, min_cb);
    let pps = Pps::parse(&pps_bytes).unwrap();
    let layout = CtbLayout::new(&sps, &pps).unwrap();
    let mut stream = Vec::new();
    push_nal(&mut stream, 32, &vps());
    push_nal(&mut stream, 33, &sps_bytes);
    push_nal(&mut stream, 34, &pps_bytes);

    // Nothing that is written depends on the samples or the motion of the
    // reference pictures, so any picture can stand in for them here.
    let grey = Arc::new(RefPicture::grey(&sps, 0));
    let refs = [vec![grey.clone(); 16], vec![grey; 16]];
    let mut kept: Vec<Kept> = Vec::new();
    let mut base = 0;
    let mut pending: Vec<i32> = Vec::new();
    for picture in 0..1 + rng.below(8) {
        let mut plan = PicturePlan { poc: 0, refs: Vec::new(), collocated: None };
        if picture > 0 {
            if pending.is_empty() {
                // The next few pictures in output order, in random order.
                pending = (1..=1 + rng.below(3) as i32).map(|i| base + i).collect();
                base += pending.len() as i32;
            }
            plan.poc = pending.swap_remove(rng.below(pending.len() as u32) as usize);
            while kept.len() > 4 || kept.len() > 1 && rng.chance(20) {
                kept.remove(rng.below(kept.len() as u32) as usize);
            }
            for k in &mut kept {
                k.long_term |= config.long_term && k.poc < plan.poc && rng.chance(20);
            }
            plan.refs = kept.iter().map(|k| (*k, rng.chance(75))).collect();
            // Nearest first; long-term pictures by falling distance in MSBs.
            plan.refs.sort_by_key(|(k, _)| {
                let after = !k.long_term && k.poc > plan.poc;
                (k.long_term, after, k.poc.abs_diff(plan.poc))
            });
            let used = plan.used(0);
            if config.temporal_mvp && !used.is_empty() && rng.chance(80) {
                plan.collocated = Some(used[rng.below(used.len() as u32) as usize]);
            }
        }
        kept.push(Kept { poc: plan.poc, long_term: false });
        let nal_type = if picture == 0 { 19 } else { 1 };
        // All slices have to be inter slices if there is a collocated picture,
        // since it must be the same for all of them.
        let intra_percent =
            if plan.used(0).is_empty() { 100 } else { [0, 10, 50][rng.below(3) as usize] };
        write_picture(
            rng,
            &config,
            &sps,
            &pps,
            &layout,
            &refs,
            &plan,
            nal_type,
            intra_percent,
            &mut stream,
        )?;
    }
    Some(stream)
}

#[allow(clippy::too_many_arguments)]
fn write_picture(
    rng: &mut Rng,
    config: &Config,
    sps: &Arc<Sps>,
    pps: &Pps,
    layout: &CtbLayout,
    refs: &RefLists,
    plan: &PicturePlan,
    nal_type: u8,
    intra_percent: u32,
    stream: &mut Vec<u8>,
) -> Option<()> {
    let mut pic = Picture::new(sps, plan.poc, false);
    let mut carry: Option<Carry> = None;
    let mut ts = 0;
    let mut previous: Option<SliceHeader> = None;
    for (ctbs, dependent) in plan_segments(rng, config, layout, sps.width_in_ctbs()) {
        let address = layout.ts_to_rs[ts];
        let mut w = BitWriter::default();
        w.bit(ts == 0);
        if nal_type == 19 {
            w.bit(false);
        }
        w.ue(0);
        if ts > 0 {
            if config.dependent_slices {
                w.bit(dependent);
            }
            w.bits(address, layout.ts_to_rs.len().next_power_of_two().trailing_zeros());
        }
        if !dependent {
            let slice_type = if rng.chance(intra_percent) { 2 } else { rng.below(2) };
            w.ue(slice_type);
            if nal_type != 19 {
                write_references(&mut w, config, plan);
            }
            let sao_luma = rng.chance(70);
            let sao_chroma = rng.chance(70);
            if config.sao {
                w.bit(sao_luma);
                if config.chroma != 0 {
                    w.bit(sao_chroma);
                }
            }
            if slice_type != 2 {
                write_inter_fields(&mut w, rng, config, sps, plan, slice_type == 0);
            }
            w.se(rng.range(-8, 8));
            let limits = |pps: i32| ((-12 - pps).max(-12), (12 - pps).min(12));
            for offset in [pps.cb_qp_offset, pps.cr_qp_offset] {
                let (min, max) = limits(offset);
                w.se(rng.range(min, max));
            }
            if pps.tools.chroma_qp_offsets.is_some() {
                w.bit(rng.chance(80));
            }
            let deblocking_override = rng.chance(50);
            w.bit(deblocking_override);
            let mut disabled = pps.deblocking_disabled;
            if deblocking_override {
                disabled = rng.chance(30);
                w.bit(disabled);
                if !disabled {
                    w.se(rng.range(-6, 6));
                    w.se(rng.range(-6, 6));
                }
            }
            let sao = config.sao && (sao_luma || (sao_chroma && config.chroma != 0));
            if config.filter_across_slices && (sao || !disabled) {
                w.bit(rng.chance(50));
            }
        }
        // Parse the header so far as the decoder would, with no entry points.
        let mut probe = BitWriter { bytes: w.bytes.clone(), used: w.used };
        let parallel = config.wavefront || config.tiles.is_some();
        if parallel {
            probe.ue(0);
        }
        probe.trailing();
        let header =
            SliceHeader::parse(nal_type, &probe.bytes, sps, pps, previous.as_ref(), None).unwrap();
        pic.slices.push(header.clone());

        let mut cabac = Cabac::new(&[], 0);
        let pcm_percent = [5, 50][rng.below(2) as usize];
        let seed = rng.next();
        cabac.generator = Some(Box::new(Generator::new(Rng(seed), ctbs, pcm_percent)));
        let mut decoder =
            SliceDecoder::new(sps, pps, layout, &header, refs, None, &mut pic, cabac, carry.take())
                .unwrap();
        let next = decoder.slice_data(&mut |_| Ok(())).ok()?;
        let generator = decoder.cabac.generator.take().unwrap();
        assert_eq!(next.next_ts(), ts + ctbs);
        ts += ctbs;
        carry = Some(next);
        previous = Some(header);

        if parallel {
            // The entry points count the emulation prevention bytes. The
            // header ends in a nonzero byte, so they do not depend on it.
            let data = &generator.out.bytes;
            let escaped = |end: usize| escape(&data[..end]).len() as u32;
            let ends = &generator.substream_ends;
            w.ue(ends.len() as u32);
            if !ends.is_empty() {
                w.ue(31);
                let mut start = 0;
                for &end in ends {
                    w.bits(escaped(end) - start - 1, 32);
                    start = escaped(end);
                }
            }
        }
        w.trailing();
        w.bytes.extend(&generator.out.bytes);
        push_nal(stream, nal_type, &w.bytes);
    }
    Some(())
}

/// The decoder must read back exactly what the generator wrote.
#[test]
fn round_trip() {
    let extended = FIRST_EXTENDED..FIRST_EXTENDED + 300;
    let deep = FIRST_DEEP..FIRST_DEEP + 150;
    for seed in (0..300).chain(extended).chain(deep) {
        let Some(stream) = generate(seed) else { continue };
        let mut decoder = Decoder::new(Options::default());
        let mut pictures = 0;
        for nal in split_annex_b(&stream) {
            decoder.push_nal(nal).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            pictures += (nal[0] >> 1 < 32 && nal[2] >> 7 == 1) as usize;
        }
        decoder.flush();
        let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
        assert_eq!(frames.len(), pictures, "seed {seed}");
        assert!(frames.iter().all(|f| !f.damaged), "seed {seed}");
        assert!(frames.windows(2).all(|f| f[0].poc < f[1].poc), "seed {seed}");
    }
}

#[test]
#[ignore = "writes files for comparison with other decoders"]
fn generate_files() {
    let dir = std::env::var("STRESS_DIR").expect("STRESS_DIR is not set");
    let seeds = std::env::var("STRESS_SEEDS").unwrap_or("0..100".into());
    let (first, last) = seeds.split_once("..").expect("STRESS_SEEDS is not a range");
    for seed in first.parse().unwrap()..last.parse().unwrap() {
        if let Some(stream) = generate(seed) {
            std::fs::write(format!("{dir}/stress{seed}.hevc"), stream).unwrap();
        }
    }
}
