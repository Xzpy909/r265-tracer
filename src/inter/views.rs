//! Inter prediction in 3D-HEVC with the help of other views (H.265 I.8.5.3.3).

use super::{gather, Extras, Scratch, MARGIN, MAX, OFFSET};
use crate::motion::views::ViewUnit;
use crate::motion::{scale, Block, Motion, Mv};
use crate::params::Sps;
use crate::reference::RefPicture;
use crate::slice::SliceHeader;
use crate::views::ViewRefs;
use crate::work::RefLists;
use std::sync::Arc;

/// Buffers for the prediction of residuals.
pub(super) struct ResidualScratch {
    source: Vec<u16>,
    residual: [Vec<i16>; 2],
}

impl Default for ResidualScratch {
    fn default() -> ResidualScratch {
        let extended = (MAX + MARGIN) * (MAX + MARGIN);
        ResidualScratch {
            source: vec![0; extended],
            residual: [vec![0; MAX * MAX], vec![0; MAX * MAX]],
        }
    }
}

/// How one list predicts a block together with its residual.
pub(super) struct ResidualSource<'a> {
    pub reference: &'a RefPicture,
    pub mv: (i32, i32),
    /// The two pictures whose difference is the residual, and the vector from
    /// the block to the first one.
    residual: Option<(&'a RefPicture, &'a RefPicture, (i32, i32))>,
    /// Drops bits of the residual.
    shift: u32,
}

fn whole(mv: Mv) -> (i32, i32) {
    (mv.0 as i32, mv.1 as i32)
}

/// Keeps a vector from leading further than a bit out of the picture. The
/// standard does not ask for it, but the reference software and the official
/// streams do it before the disparity is added.
fn limited(mv: Mv, (x, y): (usize, usize), sps: &Sps) -> (i32, i32) {
    let limit = |v: i16, start: usize, size: usize| {
        let (start, size) = (start as i32, size as i32);
        (v as i32).clamp((-(1 << sps.ctb_log2) - 7 - start) * 4, (size + 7 - start) * 4)
    };
    (limit(mv.0, x, sps.width), limit(mv.1, y, sps.height))
}

impl<'a> Extras<'a> {
    /// Has residuals predicted if the unit, which starts at `place`, says so.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_residual(
        &mut self,
        refs: &'a RefLists,
        header: &SliceHeader,
        views: &'a ViewRefs,
        unit: &ViewUnit,
        place: (usize, usize),
        poc: i32,
        block: &Block,
        motion: &Motion,
    ) {
        for l in (0..2).filter(|&l| motion.uses(l) && unit.residual_weight > 0) {
            let source = residual_source(refs, header, views, unit, place, poc, block, motion, l);
            self.residual[l] = Some(source);
        }
    }
}

/// Finds out where the residual of a block comes from (I.8.5.3.3.3.1).
#[allow(clippy::too_many_arguments)]
fn residual_source<'a>(
    refs: &'a RefLists,
    header: &SliceHeader,
    views: &'a ViewRefs,
    unit: &ViewUnit,
    place: (usize, usize),
    poc: i32,
    block: &Block,
    motion: &Motion,
    l: usize,
) -> ResidualSource<'a> {
    let info = |l: usize| &header.refs[l][motion.ref_idx[l] as usize];
    let scaled = |l: usize, mv: Mv, from: i32| {
        let to = views.residual_refs[l].map_or(from, |index| header.refs[l][index].poc);
        scale(mv, poc.wrapping_sub(from), poc.wrapping_sub(to))
    };
    let shift = unit.residual_weight - 1;
    let own = info(l);
    if own.poc != poc {
        let index = views.residual_refs[l].unwrap_or(motion.ref_idx[l] as usize);
        let mv = scaled(l, motion.mv[l], own.poc);
        let pictures = views.component(unit.view).zip(views.residual_component(unit.view, l));
        let residual = pictures.map(|(a, b)| (&**a, &**b, whole(unit.disparity)));
        let reference = &*refs[l][index];
        let mv = limited(mv, place, &reference.sps);
        return ResidualSource { reference, mv, residual, shift };
    }
    let reference = &*refs[l][motion.ref_idx[l] as usize];
    let other = 1 - l;
    let found = if motion.uses(other) && info(other).poc != poc {
        Some((other, scaled(other, motion.mv[other], info(other).poc)))
    } else {
        let base = if motion.uses(other) { 0 } else { l };
        let source = &refs[base][motion.ref_idx[base] as usize];
        let found = block_motion(source, block, motion.mv[base], |l, mv, from| {
            views.residual_refs[l].map(|_| (l, scaled(l, mv, from)))
        });
        found.or_else(|| views.residual_refs[base].map(|_| (base, Mv::default())))
    };
    let residual = found.and_then(|(z, mv)| {
        let first: &Arc<RefPicture> = refs[z].get(views.residual_refs[z]?)?;
        let second = views.residual_component(own.view as u32, z)?;
        Some((&**first, &**second, whole(mv)))
    });
    ResidualSource { reference, mv: whole(motion.mv[l]), residual, shift }
}

/// Motion over time of the block in another view that a disparity vector
/// leads to (I.8.5.3.3.3.5).
fn block_motion<T>(
    source: &RefPicture,
    block: &Block,
    disparity: Mv,
    accept: impl Fn(usize, Mv, i32) -> Option<T>,
) -> Option<T> {
    let place = |start: usize, size: usize, disparity: i16, limit: usize| {
        let full = (start + size / 2) as i32 + ((disparity as i32 + 2) >> 2);
        ((full >> 3) << 3).clamp(0, limit as i32 - 1) as usize
    };
    let x = place(block.x, block.width, disparity.0, source.sps.width);
    let y = place(block.y, block.height, disparity.1, source.sps.height);
    let lists = source.detail(x, y).motion.lists;
    lists.into_iter().enumerate().find_map(|(l, entry)| {
        let (mv, reference) = entry?;
        if reference.poc == source.poc {
            return None;
        }
        accept(l, mv, reference.poc)
    })
}

/// Predicts one component of a block. The result has the same form as that
/// of `interpolate`.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_with_residual(
    source: &ResidualSource,
    c: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    stride: usize,
    with_residual: bool,
    scratch: &mut ResidualScratch,
    out: &mut [i16],
) {
    let ResidualScratch { source: buffer, residual: [first, second] } = scratch;
    let mut predict = |reference: &RefPicture, (mx, my): (i32, i32), out: &mut [i16]| {
        bilinear(reference, c, (x, y), (width, height), (mx, my), stride, buffer, out);
    };
    predict(source.reference, source.mv, out);
    let Some((a, b, mv)) = source.residual.filter(|_| with_residual) else { return };
    predict(a, mv, first);
    predict(b, (source.mv.0 + mv.0, source.mv.1 + mv.1), second);
    for ((d, &a), &b) in out.iter_mut().zip(&*first).zip(&*second) {
        // What lies behind the end of the rows does not matter.
        *d = d.wrapping_add(a.wrapping_sub(b) >> source.shift);
    }
}

/// Interpolates between the two or four nearest samples (I.8.5.3.3.3.3).
#[allow(clippy::too_many_arguments)]
fn bilinear(
    reference: &RefPicture,
    c: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    (mx, my): (i32, i32),
    stride: usize,
    buffer: &mut [u16],
    out: &mut [i16],
) {
    let sps = &*reference.sps;
    let bit_depth = sps.bit_depth(c);
    let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
    // Position in full samples and in eighths.
    let split = |v: i32, step: usize| {
        let shift = 1 + step as u32;
        ((v >> shift) as isize, (v & ((1 << shift) - 1)) << (3 - shift))
    };
    let ((dx, fx), (dy, fy)) = (split(mx, sx), split(my, sy));
    let (wide, high) = (width + 1, height + 1);
    let at = (x as isize + dx, y as isize + dy);
    let samples = &mut buffer[..wide * high];
    gather(reference, c, at, wide, samples.chunks_exact_mut(wide));
    let shift = 4.min(bit_depth - 8);
    let across = |row: &[u16], x: usize| {
        ((8 * (8 - fx)) * row[x] as i32 + 8 * fx * row[x + 1] as i32) >> shift
    };
    for (y, line) in out.chunks_exact_mut(stride).take(height).enumerate() {
        let (row, below) = (&samples[y * wide..][..wide], &samples[(y + 1) * wide..][..wide]);
        for (x, d) in line[..width].iter_mut().enumerate() {
            let v = match (fx, fy) {
                (0, 0) => (row[x] as i32) << (14 - bit_depth),
                (_, 0) => across(row, x),
                (0, _) => ((8 * (8 - fy)) * row[x] as i32 + 8 * fy * below[x] as i32) >> shift,
                _ => (8 * (8 - fy) * across(row, x) + 8 * fy * across(below, x)) >> 6,
            };
            *d = (v - OFFSET) as i16;
        }
    }
}

/// Linear change of brightness between two views.
#[derive(Clone, Copy)]
pub(crate) struct Illumination {
    /// Counts 1/32.
    pub weight: i32,
    pub offset: i32,
}

/// Compares samples next to a block with those next to its reference block
/// (I.8.5.3.3.2.3). Both lists have every other one of them.
pub(crate) fn illumination(
    current: &[u16],
    reference: &[u16],
    bit_depth: u32,
    is_luma: bool,
) -> Illumination {
    let sum = |list: &[u16]| list.iter().map(|&v| v as i64).sum::<i64>();
    let (sum_current, sum_reference) = (sum(current), sum(reference));
    let shift = current.len().max(1).ilog2();
    let round = 1i64 << shift >> 1;
    if !is_luma {
        let offset = (sum_current - sum_reference + round) >> shift;
        return Illumination { weight: 32, offset: offset as i32 };
    }
    let precision = bit_depth.saturating_sub(12);
    let products = |other: &[u16]| {
        let products =
            reference.iter().zip(other).map(|(&a, &b)| (a as i64 * b as i64) >> precision);
        products.sum::<i64>()
    };
    let (squares, products) = (products(reference), products(current));
    let extra = squares >> 7;
    let denominator = ((squares + extra) << shift) - ((sum_reference * sum_reference) >> precision);
    let numerator = ((products + extra) << shift) - ((sum_reference * sum_current) >> precision);
    let numerator = numerator.clamp(0, (2 * denominator).max(0));
    let shift_denominator = denominator.abs().max(1).ilog2().saturating_sub(5);
    let shift_numerator = shift_denominator.saturating_sub(12);
    let denominator = denominator >> shift_denominator;
    // Rounded quotient (table I.3).
    let factor = if denominator > 0 { (32768 + denominator / 2) / denominator } else { 0 };
    let weight =
        ((numerator >> shift_numerator) * factor) >> (shift_denominator - shift_numerator + 10);
    let offset = (sum_current - ((weight * sum_reference) >> 5) + round) >> shift;
    Illumination { weight: weight as i32, offset: offset as i32 }
}

/// Turns predictions into samples and adapts their brightness
/// (I.8.5.3.3.2.1).
#[allow(clippy::too_many_arguments)]
pub(super) fn compensate(
    scratch: &Scratch,
    motion: &Motion,
    parameters: [Option<Illumination>; 2],
    bit_depth: u32,
    (width, height): (usize, usize),
    padded: usize,
    out: &mut [u16],
    stride: usize,
) {
    let max = (1i32 << bit_depth) - 1;
    let shift = 14 - bit_depth;
    let round = 1 << (shift - 1);
    // In the precision of predictions. The specification also limits the
    // product with the weight and rounds what is not adapted, the reference
    // software and the official streams do neither.
    let value = |l: usize, at: usize| {
        let sample = scratch.predictions[l][at] as i32 + OFFSET;
        parameters[l].map_or(sample, |p| {
            let sample = ((sample + round) >> shift).clamp(0, max);
            (((sample * p.weight) >> 5) + p.offset).clamp(0, max) << shift
        })
    };
    for (y, row) in out.chunks_mut(stride).take(height).enumerate() {
        for (x, d) in row[..width].iter_mut().enumerate() {
            let at = y * padded + x;
            let v = match (motion.uses(0), motion.uses(1)) {
                (true, true) => (value(0, at) + value(1, at) + (1 << shift)) >> (shift + 1),
                (true, false) => (value(0, at) + round) >> shift,
                _ => (value(1, at) + round) >> shift,
            };
            *d = v.clamp(0, max) as u16;
        }
    }
}

/// Collects every other sample next to a block of a reference picture, first
/// above and then on the left.
pub(crate) fn reference_neighbours(
    reference: &RefPicture,
    c: usize,
    (x, y): (isize, isize),
    (width, height): (usize, usize),
    above: bool,
    left: bool,
    out: &mut Vec<u16>,
) {
    out.clear();
    if above {
        let mut line = [0u16; MAX];
        let line = &mut line[..width];
        gather(reference, c, (x, y - 1), width, std::iter::once(&mut *line));
        out.extend(line.iter().step_by(2));
    }
    if left {
        for i in (0..height).step_by(2) {
            let mut sample = [0u16];
            gather(reference, c, (x - 1, y + i as isize), 1, std::iter::once(&mut sample[..]));
            out.push(sample[0]);
        }
    }
}
