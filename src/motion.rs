//! Motion vector prediction (H.265 8.5.3.2).

use crate::params::{CtbLayout, Pps};
use crate::picture::Picture;
use crate::reference::RefPicture;
use crate::slice::{RefInfo, SliceHeader, SliceType};

pub(crate) mod views;

/// Motion vector in quarter luma samples, as (x, y).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Mv(pub i16, pub i16);

/// Motion of a prediction block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Motion {
    /// Motion vector for each reference picture list. Zero if unused.
    pub mv: [Mv; 2],
    /// Index into each list, or -1 if the list is not used.
    pub ref_idx: [i8; 2],
}

impl Motion {
    /// Marks intra blocks, which use neither list.
    pub const INTRA: Motion = Motion { mv: [Mv(0, 0); 2], ref_idx: [-1; 2] };

    pub fn is_intra(&self) -> bool {
        self.ref_idx == [-1; 2]
    }

    pub fn uses(&self, list: usize) -> bool {
        self.ref_idx[list] >= 0
    }

    /// Restricts motion with two references to the first one.
    pub fn make_single(&mut self) {
        if self.uses(0) {
            self.ref_idx[1] = -1;
            self.mv[1] = Mv::default();
        }
    }
}

/// Position and size of a prediction block in luma samples.
#[derive(Clone, Copy)]
pub(crate) struct Block {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    /// The block is the second one of a unit split into left and right.
    pub second_column: bool,
    /// The block is the second one of a unit split into top and bottom.
    pub second_row: bool,
}

/// What motion vector prediction looks at.
pub(crate) struct Context<'a> {
    pub pps: &'a Pps,
    pub layout: &'a CtbLayout,
    pub header: &'a SliceHeader,
    pub pic: &'a Picture,
    /// Picture that temporal candidates come from, if they are enabled.
    pub collocated: Option<&'a RefPicture>,
    /// Address of the current CTB.
    pub ctb: usize,
}

pub(crate) fn scale(mv: Mv, from: i32, to: i32) -> Mv {
    let td = from.clamp(-128, 127);
    let tb = to.clamp(-128, 127);
    if td == 0 {
        return mv;
    }
    let tx = (16384 + td.abs() / 2) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let component = |v: i16| {
        let product = factor * v as i32;
        (product.signum() * ((product.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    };
    Mv(component(mv.0), component(mv.1))
}

/// Fills the list with pairs of its candidates, up to the number that the
/// slice uses (8.5.3.2.4). Returns how many it has then.
fn combine(header: &SliceHeader, list: &mut [Motion], mut count: usize) -> usize {
    const PAIRS: [(usize, usize); 12] = [
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (1, 2),
        (2, 1),
        (0, 3),
        (3, 0),
        (1, 3),
        (3, 1),
        (2, 3),
        (3, 2),
    ];
    let max = header.max_merge_candidates;
    let original = count;
    if original < 2 {
        return count;
    }
    for &(a, b) in PAIRS.iter().take(original * (original - 1)) {
        if count >= max {
            break;
        }
        let (a, b) = (list[a], list[b]);
        if !a.uses(0) || !b.uses(1) {
            continue;
        }
        let poc = |l: usize, m: &Motion| header.refs[l][m.ref_idx[l] as usize].poc;
        if poc(0, &a) != poc(1, &b) || a.mv[0] != b.mv[1] {
            list[count] = Motion { mv: [a.mv[0], b.mv[1]], ref_idx: [a.ref_idx[0], b.ref_idx[1]] };
            count += 1;
        }
    }
    count
}

/// Candidate `zero` without motion: there is one for each reference index
/// (8.5.3.2.5).
fn zero_motion(header: &SliceHeader, zero: usize) -> Motion {
    let [l0, l1] = header.num_refs;
    let bi = header.slice_type == SliceType::B;
    let refs = if bi { l0.min(l1) } else { l0 };
    let ref_idx = if zero < refs { zero as i8 } else { 0 };
    Motion { mv: [Mv(0, 0); 2], ref_idx: [ref_idx, if bi { ref_idx } else { -1 }] }
}

impl Context<'_> {
    /// Motion of the inter block at a position, if it can be used (6.4.2).
    ///
    /// Later prediction blocks of the current unit are not marked as decoded
    /// yet, so the general rule covers them as well.
    fn neighbour(&self, x: isize, y: isize) -> Option<Motion> {
        if !self.pic.available(self.layout, self.ctb, x, y) {
            return None;
        }
        let motion = self.pic.motion[self.pic.unit(x as usize, y as usize)];
        (!motion.is_intra()).then_some(motion)
    }

    /// Motion of merge candidate `index` (8.5.3.2.2 to 8.5.3.2.5).
    pub fn merge(&self, block: &Block, index: usize) -> Motion {
        let header = self.header;
        let max = header.max_merge_candidates;
        let mut list = [Motion::INTRA; 6];
        let mut count = 0;
        for motion in self.spatial_merge_candidates(block).into_iter().flatten() {
            list[count] = motion;
            count += 1;
        }
        if count > index {
            return list[index];
        }
        if count < max {
            let mut motion = Motion::INTRA;
            for l in 0..if header.slice_type == SliceType::B { 2 } else { 1 } {
                if let Some(mv) = self.temporal(block, l, 0) {
                    motion.mv[l] = mv;
                    motion.ref_idx[l] = 0;
                }
            }
            if !motion.is_intra() {
                list[count] = motion;
                count += 1;
            }
        }
        if count > index {
            return list[index];
        }
        if header.slice_type == SliceType::B {
            count = combine(header, &mut list, count);
        }
        if count > index {
            return list[index];
        }
        zero_motion(header, index - count)
    }

    /// Candidates A1, B1, B0, A0 and B2 (8.5.3.2.3).
    fn spatial_merge_candidates(&self, b: &Block) -> [Option<Motion>; 5] {
        let (x, y) = (b.x as isize, b.y as isize);
        let (right, bottom) = (x + b.width as isize, y + b.height as isize);
        let level = self.pps.parallel_merge_log2;
        let candidate = |nx: isize, ny: isize| {
            // Blocks of the same merge region cannot refer to each other.
            if x >> level == nx >> level && y >> level == ny >> level {
                return None;
            }
            self.neighbour(nx, ny)
        };
        let a1 = if b.second_column { None } else { candidate(x - 1, bottom - 1) };
        let b1 = if b.second_row { None } else { candidate(right - 1, y - 1) };
        let b0 = candidate(right, y - 1).filter(|m| b1 != Some(*m));
        let a0 = candidate(x - 1, bottom).filter(|m| a1 != Some(*m));
        // Comparisons are with what is there, whether it is a candidate or not.
        let other_b1 = b1.filter(|m| a1 != Some(*m));
        let mut list = [a1, other_b1, b0, a0, None];
        if list.iter().flatten().count() < 4 {
            list[4] = candidate(x - 1, y - 1).filter(|m| a1 != Some(*m) && b1 != Some(*m));
        }
        list
    }

    /// Temporal candidate for a reference index of list `l` (8.5.3.2.8).
    fn temporal(&self, b: &Block, l: usize, ref_idx: usize) -> Option<Mv> {
        let col = self.collocated?;
        self.collocated_places(b, |x, y| self.collocated_mv(col, x, y, l, ref_idx))
    }

    /// Tries the place next to the bottom right corner and the middle.
    fn collocated_places<T>(
        &self,
        b: &Block,
        find: impl Fn(usize, usize) -> Option<T>,
    ) -> Option<T> {
        let (x, y) = (b.x + b.width, b.y + b.height);
        let ctb_log2 = self.pic.ctb_log2;
        let in_picture = x < self.pic.stride4 * 4 && y < self.pic.height4 * 4;
        if in_picture && b.y >> ctb_log2 == y >> ctb_log2 {
            if let Some(found) = find(x, y) {
                return Some(found);
            }
        }
        find(b.x + b.width / 2, b.y + b.height / 2)
    }

    /// Vector of the collocated picture at a place, and what it refers to.
    fn collocated_vector(
        &self,
        col: &RefPicture,
        x: usize,
        y: usize,
        l: usize,
    ) -> Option<(Mv, RefInfo)> {
        match col.motion(x, y).lists {
            [None, None] => None,
            [Some(only), None] | [None, Some(only)] => Some(only),
            lists @ [Some(_), Some(_)] => {
                // Otherwise the list opposite to the one the collocated
                // picture is in.
                let backward = !self.header.no_backward_refs;
                lists[if backward { 1 - self.header.collocated_list } else { l }]
            }
        }
    }

    fn collocated_mv(
        &self,
        col: &RefPicture,
        x: usize,
        y: usize,
        l: usize,
        ref_idx: usize,
    ) -> Option<Mv> {
        let (mv, col_ref) = self.collocated_vector(col, x, y, l)?;
        let target = self.header.refs[l][ref_idx];
        if col_ref.long_term != target.long_term {
            return None;
        }
        let col_distance = col.poc.wrapping_sub(col_ref.poc);
        let distance = self.pic.poc.wrapping_sub(target.poc);
        if target.long_term || col_distance == distance {
            return Some(mv);
        }
        Some(scale(mv, col_distance, distance))
    }

    /// Motion vector predictor `index` (0 or 1) for a reference index of
    /// list `l` (8.5.3.2.6, 8.5.3.2.7).
    pub fn predict(&self, b: &Block, l: usize, ref_idx: usize, index: usize) -> Mv {
        let (x, y) = (b.x as isize, b.y as isize);
        let (right, bottom) = (x + b.width as isize, y + b.height as isize);
        let target = self.header.refs[l][ref_idx];
        // Vector of a neighbour that refers to the same picture.
        let same = |n: &Option<Motion>| {
            let n = n.as_ref()?;
            [l, 1 - l].into_iter().find_map(|k| {
                let same =
                    n.uses(k) && self.header.refs[k][n.ref_idx[k] as usize].poc == target.poc;
                same.then_some(n.mv[k])
            })
        };
        // Vector of a neighbour that refers to another one, scaled.
        let scaled = |n: &Option<Motion>| {
            let n = n.as_ref()?;
            [l, 1 - l].into_iter().find_map(|k| {
                if !n.uses(k) {
                    return None;
                }
                let other = self.header.refs[k][n.ref_idx[k] as usize];
                if other.long_term != target.long_term {
                    return None;
                }
                if other.long_term {
                    return Some(n.mv[k]);
                }
                let poc = self.pic.poc;
                Some(scale(n.mv[k], poc.wrapping_sub(other.poc), poc.wrapping_sub(target.poc)))
            })
        };
        let left = [self.neighbour(x - 1, bottom), self.neighbour(x - 1, bottom - 1)];
        let above = [
            self.neighbour(right, y - 1),
            self.neighbour(right - 1, y - 1),
            self.neighbour(x - 1, y - 1),
        ];
        let mut a = left.iter().find_map(same).or_else(|| left.iter().find_map(scaled));
        let mut b_mv = above.iter().find_map(same);
        if left.iter().all(Option::is_none) {
            // Only one of the two directions may be scaled.
            a = b_mv;
            b_mv = above.iter().find_map(scaled);
        }
        let mut candidates = [Mv::default(); 2];
        let mut count = 0;
        for mv in [a, b_mv].into_iter().flatten() {
            if count == 0 || candidates[0] != mv {
                candidates[count] = mv;
                count += 1;
            }
        }
        if count <= index && count < 2 {
            if let Some(mv) = self.temporal(b, l, ref_idx) {
                candidates[count] = mv;
            }
        }
        candidates[index]
    }
}

/// Whether motion differs enough across an edge to filter it (8.7.2.4).
pub(crate) fn discontinuous(
    (a, a_slice): (&Motion, &SliceHeader),
    (b, b_slice): (&Motion, &SliceHeader),
) -> bool {
    let vectors = |m: &Motion, slice: &SliceHeader| {
        let mut out = [((0, 0), Mv::default()); 2];
        let mut n = 0;
        for l in 0..2 {
            if m.uses(l) {
                let picture = &slice.refs[l][m.ref_idx[l] as usize];
                out[n] = ((picture.poc, picture.layer), m.mv[l]);
                n += 1;
            }
        }
        (out, n)
    };
    let far =
        |a: Mv, b: Mv| (a.0 as i32 - b.0 as i32).abs() >= 4 || (a.1 as i32 - b.1 as i32).abs() >= 4;
    let ([a0, a1], a_count) = vectors(a, a_slice);
    let ([b0, b1], b_count) = vectors(b, b_slice);
    if a_count != b_count {
        return true;
    }
    if a_count == 1 {
        return a0.0 != b0.0 || far(a0.1, b0.1);
    }
    let straight = a0.0 == b0.0 && a1.0 == b1.0;
    let crossed = a0.0 == b1.0 && a1.0 == b0.0;
    // If both pairings match the reference pictures, either may be close.
    !(straight && !far(a0.1, b0.1) && !far(a1.1, b1.1)
        || crossed && !far(a0.1, b1.1) && !far(a1.1, b0.1))
}
