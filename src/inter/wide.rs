//! Inter prediction of samples with more than 12 bits, whose predictions do
//! not fit into 16 bits.

use super::{gather_block, split_vector, Scratch, CHROMA, LUMA};
use crate::motion::{Block, Motion};
use crate::picture::Picture;
use crate::slice::SliceHeader;
use crate::work::RefLists;

/// Buffers for the prediction of one block.
#[derive(Default)]
pub(super) struct WideScratch {
    /// Output of the horizontal filter.
    rows: Vec<i32>,
    /// Prediction from each list with 2 bits more than samples have.
    predictions: [Vec<i32>; 2],
}

/// Predicts one component of an inter block.
pub(super) fn predict(
    pic: &mut Picture,
    refs: &RefLists,
    header: &SliceHeader,
    block: &Block,
    motion: &Motion,
    c: usize,
    scratch: &mut Scratch,
) {
    let (sx, sy) = if c == 0 { (1, 1) } else { pic.sps.chroma.subsampling() };
    let (width, height) = (block.width / sx, block.height / sy);
    let (x, y) = (block.x / sx, block.y / sy);
    let bit_depth = pic.sps.bit_depth(c);
    let Scratch { sources, wide: WideScratch { rows, predictions }, .. } = scratch;
    for l in (0..2).filter(|&l| motion.uses(l)) {
        let reference = &*refs[l][motion.ref_idx[l] as usize];
        let mv = (motion.mv[l].0 as i32, motion.mv[l].1 as i32);
        let ((dx, dy), fractions) = split_vector(mv, c, (sx, sy));
        let filters = [fractions.0, fractions.1].map(|fraction| match (fraction, c) {
            (0, _) => &[][..],
            (_, 0) => &LUMA[fraction][..],
            _ => &CHROMA[fraction][..],
        });
        // The filters start with samples on the left and above.
        let lead = filters.map(|taps| (taps.len() / 2).saturating_sub(1) as isize);
        let extend = filters.map(|taps| taps.len().saturating_sub(1));
        let at = (x as isize + dx - lead[0], y as isize + dy - lead[1]);
        let size = (width + extend[0], height + extend[1]);
        let source = gather_block(reference, c, at, size, &mut sources.words);

        rows.clear();
        for row in source.chunks_exact(size.0).take(size.1) {
            rows.extend((0..width).map(|x| match filters[0] {
                [] => row[x] as i32,
                taps => sum(taps, |k| row[x + k] as i32) >> 4,
            }));
        }
        let out = &mut predictions[l];
        out.clear();
        // What the first filter has already dropped.
        let shift = if filters[0].is_empty() { 4 } else { 6 };
        out.extend((0..width * height).map(|at| match (filters[1], filters[0]) {
            ([], []) => rows[at] << 2,
            ([], _) => rows[at],
            (taps, _) => sum(taps, |k| rows[at + k * width]) >> shift,
        }));
    }

    let plane = &mut pic.planes[c];
    let stride = plane.width;
    let rows = plane.data[y * stride + x..].chunks_mut(stride).take(height);
    let samples = rows.flat_map(|row| &mut row[..width]);
    let max = (1i32 << bit_depth) - 1;
    let [p0, p1] = &*predictions;
    let bi = motion.uses(0) && motion.uses(1);
    let entry = |l: usize| match &header.weights {
        Some(weights) => weights.entries[l][motion.ref_idx[l].max(0) as usize][c],
        None => (1, 0),
    };
    let denominator = header.weights.as_ref().map_or(0, |w| w.denominator[(c > 0) as usize]);
    let shift = denominator + 2;
    if bi {
        let ((w0, o0), (w1, o1)) = (entry(0), entry(1));
        let round = (o0 + o1 + 1) << shift;
        for ((d, a), b) in samples.zip(p0).zip(p1) {
            *d = ((a * w0 + b * w1 + round) >> (shift + 1)).clamp(0, max) as u16;
        }
    } else {
        let l = motion.uses(1) as usize;
        let (w, o) = entry(l);
        for (d, a) in samples.zip(&predictions[l]) {
            *d = (((a * w + (1 << (shift - 1))) >> shift) + o).clamp(0, max) as u16;
        }
    }
}

#[inline(always)]
fn sum(taps: &[i16], input: impl Fn(usize) -> i32) -> i32 {
    taps.iter().enumerate().map(|(k, &f)| f as i32 * input(k)).sum()
}
