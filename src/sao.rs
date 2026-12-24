//! Sample adaptive offset (H.265 8.7.3).

use crate::params::{CtbLayout, Pps, Sps};
use crate::picture::{Picture, Sao, SaoMode};

pub(crate) fn filter(pic: &mut Picture, sps: &Sps, pps: &Pps, layout: &CtbLayout) {
    for c in 0..pic.planes.len() {
        if pic.sao.iter().all(|s| s[c].mode == SaoMode::Off) {
            continue;
        }
        let source = pic.planes[c].data.clone();
        for ctb in 0..pic.sao.len() {
            let sao = pic.sao[ctb][c];
            if sao.mode != SaoMode::Off {
                filter_ctb(pic, sps, pps, layout, c, ctb, sao, &source);
            }
        }
    }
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

#[allow(clippy::too_many_arguments)]
fn filter_ctb(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    layout: &CtbLayout,
    c: usize,
    ctb: usize,
    sao: Sao,
    source: &[u16],
) {
    let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
    let bit_depth = sps.bit_depth(c);
    let max = (1i32 << bit_depth) - 1;
    let ctb_size = 1usize << sps.ctb_log2;
    let stride = pic.planes[c].width;
    let x0 = (ctb % pic.width_in_ctbs) * ctb_size / sx;
    let y0 = (ctb / pic.width_in_ctbs) * ctb_size / sy;
    let width = (ctb_size / sx).min(stride - x0);
    let height = (ctb_size / sy).min(pic.planes[c].height - y0);

    match sao.mode {
        SaoMode::Off => {}
        SaoMode::Band(position) => {
            let mut table = [0i32; 32];
            for (k, &offset) in sao.offsets.iter().enumerate() {
                table[(position as usize + k) & 31] = offset as i32;
            }
            let data = &mut pic.planes[c].data;
            for y in y0..y0 + height {
                for d in &mut data[y * stride + x0..][..width] {
                    let offset = table[(*d >> (bit_depth - 5)) as usize & 31];
                    *d = (*d as i32 + offset).clamp(0, max) as u16;
                }
            }
        }
        SaoMode::Edge(class) => {
            let (dx, dy): (isize, isize) = [(1, 0), (0, 1), (1, 1), (-1, 1)][class as usize & 3];
            let step = dy * stride as isize + dx;
            // Indexed by the sum of the two comparisons plus 2.
            let o = sao.offsets.map(i32::from);
            let table = [o[0], o[1], 0, o[2], o[3]];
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
            let data = &mut pic.planes[c].data;
            for y in 0..height {
                let row = (y0 + y) * stride + x0;
                let y = y as isize;
                let permitted = |x: isize| {
                    allowed[side(y + dy, height)][side(x + dx, width)]
                        && allowed[side(y - dy, height)][side(x - dx, width)]
                };
                let inner = permitted(1.min(width as isize - 1));
                for x in 0..width {
                    let ok = if x == 0 || x == width - 1 { permitted(x as isize) } else { inner };
                    if !ok {
                        continue;
                    }
                    let at = row + x;
                    let v = source[at] as i32;
                    let a = source[(at as isize - step) as usize] as i32;
                    let b = source[(at as isize + step) as usize] as i32;
                    let index = (v - a).signum() + (v - b).signum() + 2;
                    data[at] = (v + table[index as usize]).clamp(0, max) as u16;
                }
            }
        }
    }

    if pic.any_keep {
        for y in y0..y0 + height {
            for x in x0..x0 + width {
                if pic.keep[pic.unit(x * sx, y * sy)] {
                    pic.planes[c].data[y * stride + x] = source[y * stride + x];
                }
            }
        }
    }
}
