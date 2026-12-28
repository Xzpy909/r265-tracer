//! Sample adaptive offset (H.265 8.7.3).

use crate::params::{CtbLayout, Pps, Sps};
use crate::picture::{Picture, Sao, SaoMode};

/// Puts a filtered row of coding tree blocks into `out`. The rows above and
/// below must have gone through the deblocking filter.
pub(crate) fn filter_row(
    pic: &Picture,
    sps: &Sps,
    pps: &Pps,
    layout: &CtbLayout,
    c: usize,
    row: usize,
    out: &mut Vec<u16>,
) {
    let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
    let plane = &pic.planes[c];
    let size = 1usize << sps.ctb_log2;
    let (ctb_width, ctb_height) = (size / sx, size / sy);
    let y = row * ctb_height;
    let height = ctb_height.min(plane.height - y);
    out.clear();
    out.extend_from_slice(&plane.data[y * plane.width..][..height * plane.width]);
    for column in 0..pic.width_in_ctbs {
        let ctb = row * pic.width_in_ctbs + column;
        let sao = pic.sao[ctb][c];
        if sao.mode == SaoMode::Off {
            continue;
        }
        let x = column * ctb_width;
        let area = Area { x, y, width: ctb_width.min(plane.width - x), height };
        filter_ctb(pic, sps, pps, layout, c, ctb, sao, &area, &mut out[x..]);
    }
}

/// Position and size of a coding tree block in samples of a plane.
struct Area {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

/// Whether samples of CTB `current` may be compared with those of the CTB
/// `dx`, `dy` away.
fn usable(
    pic: &Picture,
    pps: &Pps,
    layout: &CtbLayout,
    current: usize,
    dx: isize,
    dy: isize,
) -> bool {
    let width = pic.width_in_ctbs as isize;
    let height = pic.sao.len() as isize / width;
    let x = current as isize % width + dx;
    let y = current as isize / width + dy;
    if x < 0 || y < 0 || x >= width || y >= height {
        return false;
    }
    let other = (y * width + x) as usize;
    if pic.slice_addr[other] != pic.slice_addr[current] {
        // The flag of the later slice governs the common boundary.
        let later = if layout.rs_to_ts[other] > layout.rs_to_ts[current] { other } else { current };
        if !pic.slices[pic.slice_index[later] as usize].loop_filter_across_slices {
            return false;
        }
    }
    pps.loop_filter_across_tiles || layout.tile_id[other] == layout.tile_id[current]
}

/// Filters one coding tree block of which `out` holds a copy.
#[allow(clippy::too_many_arguments)]
fn filter_ctb(
    pic: &Picture,
    sps: &Sps,
    pps: &Pps,
    layout: &CtbLayout,
    c: usize,
    ctb: usize,
    sao: Sao,
    area: &Area,
    out: &mut [u16],
) {
    let bit_depth = sps.bit_depth(c);
    let max = ((1u32 << bit_depth) - 1) as u16;
    let source = &pic.planes[c].data[..];
    let stride = pic.planes[c].width;
    let &Area { x: x0, y: y0, width, height } = area;
    let rows = out.chunks_mut(stride).map(|row| &mut row[..width]);

    match sao.mode {
        SaoMode::Off => {}
        SaoMode::Band(position) => {
            for row in rows {
                for d in row {
                    let band = (*d >> (bit_depth - 5)).wrapping_sub(position as u16) & 31;
                    *d = add(*d, choose(sao.offsets, band), max);
                }
            }
        }
        SaoMode::Edge(class) => {
            let (dx, dy): (isize, isize) = [(1, 0), (0, 1), (1, 1), (-1, 1)][class as usize & 3];
            let step = (dy * stride as isize + dx) as usize;
            let mut allowed = [[true; 3]; 3];
            for (j, row) in allowed.iter_mut().enumerate() {
                for (i, flag) in row.iter_mut().enumerate() {
                    if (i, j) != (1, 1) {
                        *flag = usable(pic, pps, layout, ctb, i as isize - 1, j as isize - 1);
                    }
                }
            }
            let side = |v: isize, size: usize| {
                if v < 0 {
                    0
                } else if v >= size as isize {
                    2
                } else {
                    1
                }
            };
            for (y, row) in rows.enumerate() {
                let start = (y0 + y) * stride + x0;
                let y = y as isize;
                let permitted = |x: usize| {
                    let x = x as isize;
                    allowed[side(y + dy, height)][side(x + dx, width)]
                        && allowed[side(y - dy, height)][side(x - dx, width)]
                };
                // Coding tree blocks are at least 8 samples wide, but the
                // last one may be cut to 4 samples of a chroma plane.
                let first = !permitted(0) as usize;
                let last = width - !permitted(width - 1) as usize;
                if !permitted(1) {
                    // Only the corners may still have neighbours.
                    for x in [0, width - 1] {
                        if permitted(x) {
                            edge_row(&mut row[x..=x], source, start + x, step, sao.offsets, max);
                        }
                    }
                    continue;
                }
                edge_row(&mut row[first..last], source, start + first, step, sao.offsets, max);
            }
        }
    }

    if pic.any_keep {
        let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
        for (y, row) in (y0..y0 + height).zip(out.chunks_mut(stride)) {
            for (x, d) in (x0..x0 + width).zip(row) {
                if pic.keep[pic.unit(x * sx, y * sy)] {
                    *d = source[y * stride + x];
                }
            }
        }
    }
}

/// The offset with an index, or 0. Compilers can vectorize this, unlike
/// access to a table.
#[inline(always)]
fn choose(offsets: [i16; 4], index: u16) -> i16 {
    let mut offset = 0;
    for (i, &o) in offsets.iter().enumerate() {
        offset |= if index == i as u16 { o } else { 0 };
    }
    offset
}

/// Adds an offset to a sample. With the middle of the range as zero, any
/// sample fits into a signed number, and only the upper limit remains to do.
#[inline(always)]
fn add(sample: u16, offset: i16, max: u16) -> u16 {
    let signed = |v: u16| (v ^ 0x8000) as i16;
    signed(sample).saturating_add(offset).min(signed(max)) as u16 ^ 0x8000
}

/// Filters samples from `start` on by comparing each with those `step` before
/// and after it.
fn edge_row(
    row: &mut [u16],
    source: &[u16],
    start: usize,
    step: usize,
    offsets: [i16; 4],
    max: u16,
) {
    let width = row.len();
    let before = &source[start - step..][..width];
    let after = &source[start + step..][..width];
    for ((d, &a), &b) in row.iter_mut().zip(before).zip(after) {
        let v = *d;
        let sign = |other: u16| (v > other) as i16 - (v < other) as i16;
        // Sums of -2, -1, 1 and 2 have offsets.
        let sum = sign(a) + sign(b);
        let index = if sum > 0 { sum + 1 } else { sum + 2 };
        let offset = if sum == 0 { 0 } else { choose(offsets, index as u16) };
        *d = add(v, offset, max);
    }
}
