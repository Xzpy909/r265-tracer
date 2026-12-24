//! Deblocking filter (H.265 8.7.2). The boundary strengths have been
//! stored during decoding.

use crate::ctu::chroma_qp;
use crate::params::{Pps, Sps};
use crate::picture::Picture;

#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56,
    58, 60, 62, 64,
];

#[rustfmt::skip]
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

/// Filters the edges in the next row of coding tree blocks, including the one
/// to the row above.
pub(crate) fn filter_row(pic: &mut Picture, sps: &Sps, pps: &Pps) {
    let row = pic.filtered_rows;
    pic.filtered_rows += 1;
    let height = 1 << (pic.ctb_log2 - 2);
    let rows = row * height..((row + 1) * height).min(pic.height4);
    // The planes are taken out so that the block data stays readable.
    let mut planes = std::mem::take(&mut pic.planes);
    for (c, plane) in planes.iter_mut().enumerate() {
        let sy = if c == 0 { 1 } else { sps.chroma.subsampling().1 };
        let end = (rows.end * 4 / sy) * plane.width;
        pic.unfiltered[c].clear();
        pic.unfiltered[c].extend_from_slice(&plane.data[end - plane.width..end]);
        for vertical in [true, false] {
            filter_edges(pic, sps, pps, c, vertical, rows.clone(), &mut plane.data, plane.width);
        }
    }
    pic.planes = planes;
}

/// Filters the vertical or horizontal edges in some rows of 4x4 units.
#[allow(clippy::too_many_arguments)]
fn filter_edges(
    pic: &Picture,
    sps: &Sps,
    pps: &Pps,
    c: usize,
    vertical: bool,
    rows: std::ops::Range<usize>,
    data: &mut [u16],
    stride: usize,
) {
    let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
    let bit_depth = sps.bit_depth(c);
    let scale = 1i32 << (bit_depth - 8);
    let max = (1i32 << bit_depth) - 1;
    let edges = if vertical { &pic.edge_left } else { &pic.edge_top };
    // Edges lie on a grid of 8 samples of the component.
    let (grid_x, grid_y) = if vertical { (2 * sx, 1) } else { (1, 2 * sy) };
    let (across, along) = if vertical { (1, stride) } else { (stride, 1) };
    let lines = if vertical { 4 / sy } else { 4 / sx };

    for uy in rows.step_by(grid_y) {
        for ux in (0..pic.stride4).step_by(grid_x) {
            let q_unit = uy * pic.stride4 + ux;
            let strength = edges[q_unit] as i32;
            if strength == 0 || c > 0 && strength < 2 {
                continue;
            }
            let p_unit = if vertical { q_unit - 1 } else { q_unit - pic.stride4 };
            let qp = (pic.qp[q_unit] as i32 + pic.qp[p_unit] as i32 + 1) >> 1;
            let slice = pic.slice_at(ux * 4, uy * 4);
            let keep = [pic.keep[p_unit], pic.keep[q_unit]];
            let start = (uy * 4 / sy) * stride + ux * 4 / sx;
            if c == 0 {
                let beta = BETA[(qp + slice.beta_offset).clamp(0, 51) as usize] as i32 * scale;
                let tc = (qp + 2 * (strength - 1) + slice.tc_offset).clamp(0, 53);
                let tc = TC[tc as usize] as i32 * scale;
                luma_edge(data, start, across, along, beta, tc, max, keep);
            } else {
                let offset = if c == 1 { pps.cb_qp_offset } else { pps.cr_qp_offset };
                let qp = chroma_qp(sps.chroma, qp + offset);
                let tc = TC[(qp + 2 + slice.tc_offset).clamp(0, 53) as usize] as i32 * scale;
                for line in 0..lines {
                    chroma_line(data, start + line * along, across, tc, max, keep);
                }
            }
        }
    }
}

/// Filters four lines across a luma edge. `start` is the first sample of the
/// Q side; `across` leads away from the edge and `along` follows it.
#[allow(clippy::too_many_arguments)]
fn luma_edge(
    data: &mut [u16],
    start: usize,
    across: usize,
    along: usize,
    beta: i32,
    tc: i32,
    max: i32,
    keep: [bool; 2],
) {
    let p =
        |data: &[u16], line: usize, i: usize| data[start + line * along - (i + 1) * across] as i32;
    let q = |data: &[u16], line: usize, i: usize| data[start + line * along + i * across] as i32;
    let second = |a: i32, b: i32, c: i32| (a - 2 * b + c).abs();

    let dp0 = second(p(data, 0, 2), p(data, 0, 1), p(data, 0, 0));
    let dp3 = second(p(data, 3, 2), p(data, 3, 1), p(data, 3, 0));
    let dq0 = second(q(data, 0, 2), q(data, 0, 1), q(data, 0, 0));
    let dq3 = second(q(data, 3, 2), q(data, 3, 1), q(data, 3, 0));
    if dp0 + dq0 + dp3 + dq3 >= beta {
        return;
    }
    let is_strong = |line: usize, d: i32| {
        let (p0, q0) = (p(data, line, 0), q(data, line, 0));
        2 * d < beta >> 2
            && (p(data, line, 3) - p0).abs() + (q0 - q(data, line, 3)).abs() < beta >> 3
            && (p0 - q0).abs() < (5 * tc + 1) >> 1
    };
    let strong = is_strong(0, dp0 + dq0) && is_strong(3, dp3 + dq3);
    let side_threshold = (beta + (beta >> 1)) >> 3;
    let modify_p1 = dp0 + dp3 < side_threshold;
    let modify_q1 = dq0 + dq3 < side_threshold;

    for line in 0..4 {
        let [p0, p1, p2, p3] = std::array::from_fn(|i| p(data, line, i));
        let [q0, q1, q2, q3] = std::array::from_fn(|i| q(data, line, i));
        let at = start + line * along;
        let mut set_p = |i: usize, v: i32| {
            if !keep[0] {
                data[at - (i + 1) * across] = v as u16;
            }
        };
        if strong {
            let limit = |v: i32, old: i32| v.clamp(old - 2 * tc, old + 2 * tc);
            set_p(0, limit((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0));
            set_p(1, limit((p2 + p1 + p0 + q0 + 2) >> 2, p1));
            set_p(2, limit((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2));
            if !keep[1] {
                data[at] = limit((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0) as u16;
                data[at + across] = limit((p0 + q0 + q1 + q2 + 2) >> 2, q1) as u16;
                data[at + 2 * across] = limit((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2) as u16;
            }
            continue;
        }
        let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        if delta.abs() >= tc * 10 {
            continue;
        }
        let delta = delta.clamp(-tc, tc);
        let half = tc >> 1;
        set_p(0, (p0 + delta).clamp(0, max));
        if modify_p1 {
            let d = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-half, half);
            set_p(1, (p1 + d).clamp(0, max));
        }
        if !keep[1] {
            data[at] = (q0 - delta).clamp(0, max) as u16;
            if modify_q1 {
                let d = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-half, half);
                data[at + across] = (q1 + d).clamp(0, max) as u16;
            }
        }
    }
}

fn chroma_line(data: &mut [u16], at: usize, across: usize, tc: i32, max: i32, keep: [bool; 2]) {
    let p1 = data[at - 2 * across] as i32;
    let p0 = data[at - across] as i32;
    let q0 = data[at] as i32;
    let q1 = data[at + across] as i32;
    let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
    if !keep[0] {
        data[at - across] = (p0 + delta).clamp(0, max) as u16;
    }
    if !keep[1] {
        data[at] = (q0 - delta).clamp(0, max) as u16;
    }
}
