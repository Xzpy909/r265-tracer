//! Motion that comes from other views and from the other component in
//! 3D-HEVC (H.265 I.8.5.3.2 and I.8.5.5).

use super::{combine, scale, zero_motion, Block, Context, Motion, Mv};
use crate::reference::{RefPicture, StoredMotion};
use crate::slice::{RefInfo, SliceType};
use crate::views::ViewRefs;

/// How a coding unit of a 3D-HEVC stream is predicted.
#[derive(Clone, Copy, Default)]
pub(crate) struct ViewUnit {
    /// ViewIdx that the disparity vectors lead to (RefViewIdx).
    pub view: u32,
    /// DispVec
    pub disparity: Mv,
    /// The same after a look at the depth map (DispRefVec).
    pub refined: Mv,
    /// Divided along the edges of the depth map (dbbp_flag).
    pub depth_partitions: bool,
    /// illu_comp_flag
    pub illumination: bool,
    /// iv_res_pred_weight_idx
    pub residual_weight: u32,
}

/// Where the motion of a merged block is from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    Usual,
    /// Another view (IV).
    View,
    /// The place next to that (IVShift).
    ShiftedView,
    /// Depth map (VSP).
    Synthesis,
    Texture,
}

/// Largest depth in the corners of a block of a depth map.
fn deepest(map: &RefPicture, x: isize, y: isize, width: usize, height: usize) -> u16 {
    let (right, bottom) = (x + width as isize - 1, y + height as isize - 1);
    let corners = [(x, y), (right, y), (x, bottom), (right, bottom)];
    corners.map(|(x, y)| map.nearest_luma(x, y)).into_iter().max().unwrap_or(0)
}

/// The bit depth of a damaged stream may differ from that of the table.
fn disparity_at(table: &[i16], depth: u16) -> i16 {
    table.get(depth as usize).copied().unwrap_or(0)
}

/// Full samples that a vector covers.
fn rounded(v: i16) -> isize {
    (v as isize + 2) >> 2
}

impl Context<'_> {
    /// Finds the disparity vectors of a coding unit (I.8.5.5, I.8.5.6).
    /// `merged` is set if its first block is merged.
    pub fn disparity(
        &self,
        views: &ViewRefs,
        (x, y): (usize, usize),
        size: usize,
        merged: bool,
    ) -> ViewUnit {
        let mut unit = ViewUnit::default();
        let Some(default) = views.default_view else { return unit };
        if views.header.depth {
            let middle = 1u16 << (self.pic.sps.bit_depth_luma - 1);
            let table = views.disparities(default);
            unit.view = default;
            unit.disparity.0 = table.map_or(0, |table| disparity_at(table, middle));
            unit.refined = unit.disparity;
            return unit;
        }
        let found = self.temporal_disparity(views, x + size / 2, y + size / 2);
        let found = found.or_else(|| self.spatial_disparity((x, y), size, merged));
        (unit.disparity, unit.view) = found.unwrap_or((Mv::default(), default));
        unit.refined = unit.disparity;
        // The reference software and with it the official streams only do this
        // if units can also be divided by depth.
        let tools = &views.header.tools;
        if tools.depth_refinement {
            unit.refined.1 = 0;
        }
        if tools.depth_refinement && tools.depth_partitions {
            let map = views.depth_map(unit.view);
            if let (Some(map), Some(table)) = (map, views.disparities(unit.view)) {
                let x = x as isize + rounded(unit.disparity.0);
                let y = y as isize + rounded(unit.disparity.1);
                unit.refined = Mv(disparity_at(table, deepest(map, x, y, size, size)), 0);
            }
        }
        unit
    }

    fn temporal_disparity(&self, views: &ViewRefs, x: usize, y: usize) -> Option<(Mv, u32)> {
        let entries = |l: usize| &self.header.refs[l][..self.header.num_refs[l]];
        let known = |view: u8| (0..2).any(|l| entries(l).iter().any(|r| r.view == view));
        views.disparity_sources.iter().find_map(|source| {
            let lists = source.motion(x, y).lists.into_iter().flatten();
            let mut lists = lists.filter(|(_, r)| r.view != source.view && known(r.view));
            lists.next().map(|(mv, r)| (mv, r.view as u32))
        })
    }

    fn spatial_disparity(
        &self,
        (x, y): (usize, usize),
        size: usize,
        merged: bool,
    ) -> Option<(Mv, u32)> {
        let (x, y) = (x as isize, y as isize);
        let last = size as isize - 1;
        let level = self.pps.parallel_merge_log2;
        // Vectors that led to motion in another view count less.
        let mut second = None;
        for (nx, ny) in [(x - 1, y + last), (x + last, y - 1)] {
            if merged && x >> level == nx >> level && y >> level == ny >> level {
                continue;
            }
            let Some(motion) = self.neighbour(nx, ny) else { continue };
            for l in (0..2).filter(|&l| motion.uses(l)) {
                let reference = &self.header.refs[l][motion.ref_idx[l] as usize];
                if reference.poc == self.pic.poc {
                    return Some((motion.mv[l], reference.view as u32));
                }
            }
            let same_row = ny >> self.pic.ctb_log2 == y >> self.pic.ctb_log2;
            let unit = self.pic.unit(nx as usize, ny as usize);
            if let Some(maps) = &self.pic.views {
                if second.is_none() && same_row && self.pic.skipped[unit] && maps.inter_view[unit] {
                    let (mv, view) = maps.disparities[unit];
                    second = Some((mv, view as u32));
                }
            }
        }
        second
    }

    /// Finds the motion of a merged block (I.8.5.3.2.7) and adds it to
    /// `parts`, divided if parts of the block move in different ways.
    /// `block` is where the candidates come from.
    pub fn merge_views(
        &self,
        views: &ViewRefs,
        unit: &ViewUnit,
        block: &Block,
        original: &Block,
        index: usize,
        parts: &mut Vec<(Block, Motion)>,
    ) -> Origin {
        let tools = &views.header.tools;
        let depth = views.header.depth;
        let has_disparity = views.default_view.is_some();
        let small = original.width + original.height == 12;
        let max = self.header.max_merge_candidates;

        let spatial = self.spatial_merge_candidates(block);
        let mut initial: Vec<Motion> = spatial.iter().flatten().copied().collect();
        let spatial_count = initial.len();
        initial.extend(self.temporal_merge(views, block));
        if self.header.slice_type == SliceType::B && initial.len() < 5 {
            let mut list = [Motion::INTRA; 6];
            let count = initial.len();
            list[..count].copy_from_slice(&initial);
            let count = combine(self.header, &mut list, count);
            initial.clear();
            initial.extend(&list[..count]);
        }
        let zeros = (0..max).map(|zero| zero_motion(self.header, zero));
        initial.extend(zeros);
        let [a1, b1, b0, a0, b2] = spatial;
        let may_synthesize = tools.view_synthesis
            && has_disparity
            && !unit.illumination
            && unit.residual_weight == 0
            && !unit.depth_partitions;
        let synthesis = if may_synthesize { self.disparity_motion(unit, true) } else { None };
        let a1_synthesized = a1.is_some()
            && self.pic.views.as_ref().is_some_and(|maps| {
                maps.synthesized[self.pic.unit(block.x - 1, block.y + block.height - 1)]
            });
        let map = views.depth_map(unit.view);
        let synthesize = |motion: Motion, parts: &mut Vec<(Block, Motion)>| {
            let Some(map) = map else { return parts.push((*original, motion)) };
            synthesize(map, views.disparities(unit.view), unit, block, motion, parts);
        };
        if small {
            // Candidates are the usual ones here.
            if let Some(motion) = synthesis.filter(|_| a1_synthesized && index == 0) {
                synthesize(motion, parts);
                return Origin::Synthesis;
            }
            let mut motion = initial[index];
            motion.make_single();
            parts.push((*original, motion));
            return Origin::Usual;
        }

        let mut list: Vec<(Motion, Origin)> = Vec::with_capacity(12);
        let texture = views.texture.as_ref().filter(|_| tools.texture_merge);
        let texture = texture.map(|texture| {
            let motion = |b: &Block| self.texture_motion(texture, b);
            let size = 1 << tools.texture_block_log2;
            (motion(&middle_part(block, size)), size)
        });
        let from_texture = texture.map(|(motion, _)| motion).filter(|m| !m.is_intra());
        list.extend(from_texture.map(|motion| (motion, Origin::Texture)));

        let inter_view = tools.inter_view_merge && has_disparity;
        let source = views.component(unit.view).filter(|_| inter_view && !unit.illumination);
        let divided = !depth && !unit.depth_partitions;
        let size = 1usize << tools.motion_block_log2;
        let view_motion = |source: &RefPicture, block: &Block, offset: Mv| {
            let x = unit.refined.0 as isize + offset.0 as isize;
            let y = unit.refined.1 as isize + offset.1 as isize;
            self.view_motion(source, block, (x, y))
        };
        let from_view = source.and_then(|source| {
            let part = if divided { middle_part(block, size) } else { *block };
            Some(view_motion(source, &part, Mv::default())).filter(|m| !m.is_intra())
        });
        let shifted = source.filter(|_| !depth).and_then(|source| {
            let offset = Mv(block.width as i16 * 2, block.height as i16 * 2);
            Some(view_motion(source, block, offset)).filter(|m| !m.is_intra())
        });
        if from_view != from_texture {
            list.extend(from_view.map(|motion| (motion, Origin::View)));
        }
        let first = if depth { from_texture } else { from_view };
        list.extend(a1.filter(|_| a1 != first).map(|motion| (motion, Origin::Usual)));
        list.extend(b1.filter(|_| b1 != first).map(|motion| (motion, Origin::Usual)));

        if let Some(motion) = synthesis.filter(|_| !a1_synthesized && list.len() < max) {
            list.push((motion, Origin::Synthesis));
        }
        list.extend(b0.map(|motion| (motion, Origin::Usual)));
        let disparity =
            if inter_view && !depth { self.disparity_motion(unit, false) } else { None };
        if disparity != a1 && disparity != b1 && list.len() < max {
            list.extend(disparity.map(|motion| (motion, Origin::Usual)));
        }
        for candidate in [a0, b2] {
            if list.len() < max {
                list.extend(candidate.map(|motion| (motion, Origin::Usual)));
            }
        }
        if shifted != from_view && list.len() < max {
            list.extend(shifted.map(|motion| (motion, Origin::ShiftedView)));
        }
        if let (None, Some(mut motion)) = (shifted, disparity.filter(|_| list.len() < max)) {
            for (mv, ref_idx) in motion.mv.iter_mut().zip(motion.ref_idx) {
                mv.0 = if ref_idx >= 0 { mv.0.wrapping_add(4) } else { 0 };
            }
            list.push((motion, Origin::Usual));
        }
        let rest = initial[spatial_count..].iter().map(|&motion| (motion, Origin::Usual));
        list.extend(rest);

        let (mut motion, mut origin) = list[index];
        let a1_place = a1.is_some() && a1 != first;
        if a1_place && a1_synthesized && synthesis.is_some() {
            // Its position follows from what precedes it.
            let position = list.iter().position(|&(m, o)| o == Origin::Usual && Some(m) == a1);
            if position == Some(index) {
                origin = Origin::Synthesis;
            }
        }
        match (origin, source, texture) {
            (Origin::View, Some(source), _) if divided => {
                self.divide(block, size, motion, parts, |b| view_motion(source, b, Mv::default()));
            }
            (Origin::Texture, _, Some((_, size))) => {
                if let Some(texture) = &views.texture {
                    self.divide(block, size, motion, parts, |b| self.texture_motion(texture, b));
                }
            }
            (Origin::Synthesis, ..) => synthesize(synthesis.unwrap_or(motion), parts),
            _ => {
                if unit.depth_partitions {
                    motion.make_single();
                }
                parts.push((*original, motion));
            }
        }
        origin
    }

    /// Divides a block into parts of a size with their own motion. Those
    /// without any get the one of the whole block (I.8.5.3.2.9).
    fn divide(
        &self,
        block: &Block,
        size: usize,
        whole: Motion,
        parts: &mut Vec<(Block, Motion)>,
        motion: impl Fn(&Block) -> Motion,
    ) {
        let (width, height) = part_size(block, size);
        for y in (block.y..block.y + block.height).step_by(height) {
            for x in (block.x..block.x + block.width).step_by(width) {
                let part = Block { x, y, width, height, ..*block };
                let own = motion(&part);
                parts.push((part, if own.is_intra() { whole } else { own }));
            }
        }
    }

    /// Temporal merge candidate. If the kind of reference does not fit, there
    /// is a second choice (I.8.5.3.2.6).
    fn temporal_merge(&self, views: &ViewRefs, block: &Block) -> Option<Motion> {
        let col = self.collocated?;
        let mut motion = Motion::INTRA;
        let lists = if self.header.slice_type == SliceType::B { 2 } else { 1 };
        for l in 0..lists {
            let found = self.collocated_places(block, |x, y| {
                let (mv, from) = self.collocated_vector(col, x, y, l)?;
                let fits = |index: &usize| self.header.refs[l][*index].long_term == from.long_term;
                let index = Some(0).filter(fits).or(views.alternative_refs[l])?;
                let to = &self.header.refs[l][index];
                let (from, to) = if !to.long_term {
                    (col.poc.wrapping_sub(from.poc), self.pic.poc.wrapping_sub(to.poc))
                } else if views.header.tools.scaled_disparity {
                    let id = |view: u8| views.view_id(view as u32);
                    let own = views.view_id(views.header.view);
                    (id(col.view) - id(from.view), own - id(to.view))
                } else {
                    (0, 0)
                };
                let same = from == to || from == 0 || to == 0;
                Some((if same { mv } else { scale(mv, from, to) }, index))
            });
            if let Some((mv, index)) = found {
                motion.mv[l] = mv;
                motion.ref_idx[l] = index as i8;
            }
        }
        (!motion.is_intra()).then_some(motion)
    }

    /// First entry of each list that a condition holds for.
    fn find_reference(&self, l: usize, wanted: impl Fn(&RefInfo) -> bool) -> Option<usize> {
        self.header.refs[l][..self.header.num_refs[l]].iter().position(wanted)
    }

    /// Motion of the same place in another view (I.8.5.3.2.10).
    fn view_motion(&self, source: &RefPicture, b: &Block, disparity: (isize, isize)) -> Motion {
        let place = |start: usize, size: usize, disparity: isize, limit: usize| {
            let full = (start + size / 2) as isize + ((disparity + 2) >> 2);
            ((full >> 3) << 3).clamp(0, limit as isize - 1) as usize
        };
        let x = place(b.x, b.width, disparity.0, self.pic.sps.width);
        let y = place(b.y, b.height, disparity.1, self.pic.sps.height);
        let StoredMotion { lists } = source.detail(x, y).motion;
        let mut motion = Motion::INTRA;
        for l in 0..2 {
            for (mv, from) in [lists[l], lists[1 - l]].into_iter().flatten() {
                if motion.uses(l) {
                    break;
                }
                if let Some(index) = self.find_reference(l, |to| to.poc == from.poc) {
                    motion.mv[l] = mv;
                    motion.ref_idx[l] = index as i8;
                }
            }
        }
        motion
    }

    /// Motion of the texture that a depth map belongs to (I.8.5.3.2.11).
    fn texture_motion(&self, texture: &RefPicture, b: &Block) -> Motion {
        let StoredMotion { lists } = texture.detail(b.x + b.width / 2, b.y + b.height / 2).motion;
        let mut motion = Motion::INTRA;
        for l in 0..2 {
            let Some((mv, from)) = lists[l] else { continue };
            let same = |to: &RefInfo| (to.poc, to.view) == (from.poc, from.view);
            if let Some(index) = self.find_reference(l, same) {
                motion.mv[l] = Mv(rounded(mv.0) as i16, rounded(mv.1) as i16);
                motion.ref_idx[l] = index as i8;
            }
        }
        motion
    }

    /// The disparity as motion, in one list or in all that have a picture of
    /// that view (I.8.5.3.2.12, I.8.5.3.2.13).
    fn disparity_motion(&self, unit: &ViewUnit, synthesis: bool) -> Option<Motion> {
        let mut motion = Motion::INTRA;
        for l in 0..2 {
            let of_view =
                |to: &RefInfo| to.view as u32 == unit.view && (synthesis || to.poc == self.pic.poc);
            if let Some(index) = self.find_reference(l, of_view) {
                motion.ref_idx[l] = index as i8;
                if synthesis {
                    motion.mv[l] = unit.disparity;
                    break;
                }
                motion.mv[l] = Mv(unit.refined.0, 0);
            }
        }
        (!motion.is_intra()).then_some(motion)
    }
}

/// Size of the parts of a block. Blocks that parts do not fit into stay whole.
fn part_size(block: &Block, size: usize) -> (usize, usize) {
    if block.width % size != 0 || block.height % size != 0 {
        (block.width, block.height)
    } else {
        (size, size)
    }
}

/// The part whose motion stands for the whole block.
fn middle_part(block: &Block, size: usize) -> Block {
    let (width, height) = part_size(block, size);
    let x = block.x + block.width / width / 2 * width;
    let y = block.y + block.height / height / 2 * height;
    Block { x, y, width, height, ..*block }
}

/// Divides a block into small parts with a disparity that fits the depth
/// there (I.8.5.3.2.13, I.8.5.7).
fn synthesize(
    map: &RefPicture,
    table: Option<&[i16]>,
    unit: &ViewUnit,
    block: &Block,
    motion: Motion,
    parts: &mut Vec<(Block, Motion)>,
) {
    let x = block.x as isize + rounded(unit.disparity.0);
    let y = block.y as isize + rounded(unit.disparity.1);
    let (right, bottom) = (x + block.width as isize - 1, y + block.height as isize - 1);
    let wide = if block.width % 8 != 0 || block.height % 8 != 0 {
        block.height % 8 != 0
    } else {
        let falling = map.nearest_luma(x, y) < map.nearest_luma(right, bottom);
        falling == (map.nearest_luma(right, y) < map.nearest_luma(x, bottom))
    };
    let (width, height) = if wide { (8, 4) } else { (4, 8) };
    for dy in (0..block.height).step_by(height) {
        for dx in (0..block.width).step_by(width) {
            let depth = deepest(map, x + dx as isize, y + dy as isize, width, height);
            let disparity = table.map_or(0, |table| disparity_at(table, depth));
            let mut motion = motion;
            for (mv, ref_idx) in motion.mv.iter_mut().zip(motion.ref_idx) {
                mv.0 = if ref_idx >= 0 { disparity } else { 0 };
                mv.1 = 0;
            }
            let part = Block { x: block.x + dx, y: block.y + dy, width, height, ..*block };
            parts.push((part, motion));
        }
    }
}
