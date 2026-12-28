//! Coding units of 3D-HEVC streams (H.265 I.7.3.8.5).

use super::{CodedMotion, CodingUnit, SliceDecoder};
use crate::cabac;
use crate::depth::{self, Pattern};
use crate::error::{Error, Result};
use crate::inter::views::{illumination, reference_neighbours};
use crate::inter::{self, Extras};
use crate::intra;
use crate::motion::views::{Origin, ViewUnit};
use crate::motion::{Block, Motion};
use crate::picture::{Partition, Picture};
use crate::slice::SliceType;
use crate::views::ViewRefs;

/// A block of a depth map with two areas of about the same depth each.
#[derive(Clone, Copy)]
pub(super) struct Areas {
    /// Index of the wedgelet that divides it. Without one, the texture shows
    /// where the edge is.
    wedgelet: Option<u32>,
    /// What to add to the prediction of each area (DcOffset).
    offsets: [i32; 2],
}

impl SliceDecoder<'_> {
    /// coding_unit() after cu_transquant_bypass_flag
    pub(super) fn view_unit(
        &mut self,
        views: &ViewRefs,
        (x, y): (usize, usize),
        log2: u32,
        depth: u8,
        bypass: bool,
    ) -> Result<()> {
        let size = 1usize << log2;
        let stride4 = self.pic.stride4;
        let mut intra = true;
        let mut skipped = false;
        if views.header.depth && self.pic.planes.len() > 1 {
            return Err(Error::Unsupported("depth maps with chroma"));
        }
        if self.sps.bit_depth_luma.max(self.sps.bit_depth_chroma) > 12 {
            return Err(Error::Unsupported("3D-HEVC with more than 12 bits per sample"));
        }
        if self.header.slice_type != SliceType::I {
            skipped = self.skip_flag(x, y);
            intra = !skipped;
        }
        if !skipped && views.header.tools.skip_intra && self.bin(cabac::SKIP_INTRA) {
            self.skipped_intra(x, y, log2)?;
            self.finish_unit(x, y, size);
            return Ok(());
        }
        if skipped {
            Picture::fill(&mut self.pic.skipped, stride4, x, y, size, true);
        } else if self.header.slice_type != SliceType::I {
            intra = self.bin(cabac::PRED_MODE);
        }
        let texture = views.texture_unit(x, y).filter(|unit| unit.0 == log2);
        let texture = texture.map(|unit| unit.1);
        if intra {
            let may_split = log2 == self.sps.min_cb_log2 && texture != Some(Partition::Whole);
            let nxn = may_split && !self.bin(cabac::PART_MODE);
            self.intra_unit(x, y, log2, bypass, nxn)?;
        } else {
            let partition = match texture {
                _ if skipped => Partition::Whole,
                Some(Partition::Whole) => Partition::Whole,
                Some(Partition::Rows(_)) => self.following_partition(log2, Partition::Rows),
                Some(Partition::Columns(_)) => self.following_partition(log2, Partition::Columns),
                Some(Partition::Quarters) | None => self.inter_partition(log2),
            };
            self.set_partition(x, y, size, partition);
            self.inter_view_unit(views, (x, y), log2, depth, bypass, partition, skipped)?;
        }
        self.finish_unit(x, y, size);
        Ok(())
    }

    /// part_mode of a unit that can only be divided like the texture.
    fn following_partition(&mut self, log2: u32, divided: fn(usize) -> Partition) -> Partition {
        if self.bin(cabac::PART_MODE) {
            return Partition::Whole;
        }
        let asymmetric = self.sps.amp && log2 > self.sps.min_cb_log2;
        if !asymmetric || self.bin(cabac::PART_MODE_INTER) {
            divided(2)
        } else if self.cabac.bypass() {
            divided(3)
        } else {
            divided(1)
        }
    }

    /// A unit that only continues a direction or repeats one sample.
    fn skipped_intra(&mut self, x: usize, y: usize, log2: u32) -> Result<()> {
        let size = 1usize << log2;
        let stride4 = self.pic.stride4;
        let mut mode = self.bin(cabac::SKIP_INTRA_MODE) as usize;
        while (1..3).contains(&mode) && self.cabac.bypass() {
            mode += 1;
        }
        self.mark_transform_edges(x, y, log2, false);
        let direction = [intra::VERTICAL, intra::HORIZONTAL].get(mode).copied();
        // The specification keeps the direction for later units to choose from,
        // the official streams were made without that.
        Picture::fill(&mut self.pic.intra_mode, stride4, x, y, size, intra::DC);
        match direction {
            Some(mode) if log2 < 6 => {
                let cu = CodingUnit::intra(false, mode);
                self.block(&cu, 0, x, y, log2, mode, false, 0)?;
            }
            Some(mode) => {
                // Larger than any transform block. The two halves have
                // different neighbours, but not in these directions.
                let cu = CodingUnit::intra(false, mode);
                for (dx, dy) in [(0, 0), (32, 0), (0, 32), (32, 32)] {
                    self.block(&cu, 0, x + dx, y + dy, 5, mode, false, 0)?;
                    let (x, y) = (x + dx, y + dy);
                    Picture::fill(&mut self.pic.decoded, stride4, x, y, 32, true);
                }
            }
            None => {
                let half = size as isize / 2;
                let (dx, dy) = if mode == 2 { (-1, half) } else { (half, -1) };
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                let mut value = 1 << (self.sps.bit_depth_luma - 1);
                if self.usable_for_intra(nx, ny) {
                    let nx = nx as usize;
                    value = if mode == 2 {
                        let plane = &self.pic.planes[0];
                        plane.data[ny as usize * plane.width + nx]
                    } else {
                        self.row_above(0, y)[nx]
                    };
                }
                let plane = &mut self.pic.planes[0];
                for row in plane.data[y * plane.width + x..].chunks_mut(plane.width).take(size) {
                    row[..size].fill(value);
                }
            }
        }
        Picture::fill(&mut self.pic.decoded, stride4, x, y, size, true);
        Ok(())
    }

    /// intra_mode_ext()
    pub(super) fn areas(&mut self, views: &ViewRefs, log2: u32) -> Option<Areas> {
        let tools = &views.header.tools;
        if !(tools.wedges || tools.contours) || log2 >= 6 || self.bin(cabac::NO_AREAS) {
            return None;
        }
        let both = tools.wedges && tools.contours;
        let by_texture = if both { self.bin(cabac::AREAS_BY_TEXTURE) } else { !tools.wedges };
        // The lowest bit comes first.
        let bits = 0..depth::wedgelet_bits(log2);
        let wedgelet = (!by_texture)
            .then(|| bits.fold(0, |index, bit| index | (self.cabac.bypass() as u32) << bit));
        Some(Areas { wedgelet, offsets: [0; 2] })
    }

    /// cu_extension() and depth_dcs() of an intra unit. Returns true if it is
    /// complete then, without a transform tree.
    pub(super) fn intra_extension(
        &mut self,
        views: &ViewRefs,
        cu: &mut CodingUnit,
        x: usize,
        y: usize,
        log2: u32,
    ) -> Result<bool> {
        let dc_only = views.header.tools.wedges && !cu.nxn && self.bin(cabac::DC_ONLY);
        let mut offset = 0;
        for areas in &mut cu.areas[..if cu.nxn { 4 } else { 1 }] {
            if areas.is_none() && !dc_only || dc_only && !self.bin(cabac::DEPTH_DC_PRESENT) {
                continue;
            }
            match areas {
                Some(areas) => areas.offsets = [self.depth_offset(2)?, self.depth_offset(2)?],
                None => offset = self.depth_offset(1)?,
            }
        }
        if !dc_only {
            return Ok(false);
        }
        let limit = if cu.areas[0].is_some() { log2 } else { log2.min(self.sps.max_tb_log2) };
        let (size, step) = (1usize << log2, 1usize << limit);
        // In the order of a transform tree.
        for i in 0..(size / step).pow(2) {
            let bits = |i: usize| (i & 1) | (i >> 1 & 2) | (i >> 2 & 4);
            let (x, y) = (x + bits(i) * step, y + bits(i >> 1) * step);
            let none = [[false; 2]; 2];
            self.transform_unit(cu, (x, y), (x, y), limit, 0, 0, false, none)?;
        }
        if cu.areas[0].is_none() {
            let offset = match &views.depth_table {
                None => offset,
                Some(table) => {
                    let plane = &self.pic.planes[0];
                    let sample =
                        |dx: usize, dy: usize| plane.data[(y + dy) * plane.width + x + dx] as i32;
                    let last = size - 1;
                    let sum = sample(0, 0) + sample(0, last) + sample(last, 0) + sample(last, last);
                    let depth = (sum + 2) >> 2;
                    table.step(depth, offset) - depth
                }
            };
            self.add_offset(x, y, size, offset);
        }
        Ok(true)
    }

    fn add_offset(&mut self, x: usize, y: usize, size: usize, offset: i32) {
        let max = (1i32 << self.sps.bit_depth_luma) - 1;
        let plane = &mut self.pic.planes[0];
        for row in plane.data[y * plane.width + x..].chunks_mut(plane.width).take(size) {
            for d in &mut row[..size] {
                *d = (*d as i32 + offset).clamp(0, max) as u16;
            }
        }
    }

    /// depth_dc_abs and depth_dc_sign_flag. A single offset is never zero.
    fn depth_offset(&mut self, areas: i32) -> Result<i32> {
        let mut value = 0;
        while value < 3 && self.bin(cabac::DEPTH_DC_ABS) {
            value += 1;
        }
        if value == 3 {
            let mut k = 0;
            while self.cabac.bypass() {
                value += 1 << k;
                k += 1;
                if k > 15 {
                    return Err(Error::Invalid("depth offset"));
                }
            }
            value += self.cabac.bypass_bits(k) as i32;
        }
        value += 2 - areas;
        Ok(if value > 0 && self.cabac.bypass() { -value } else { value })
    }

    /// Predicts a block with two areas.
    pub(super) fn predict_areas(
        &mut self,
        views: &ViewRefs,
        areas: &Areas,
        x: usize,
        y: usize,
        log2: u32,
    ) -> Result<()> {
        let size = 1usize << log2;
        let pattern: Pattern = match (areas.wedgelet, &views.texture) {
            (Some(index), _) => depth::wedgelet(log2, index as usize)?,
            (None, Some(texture)) => {
                let mut samples = Vec::with_capacity(size * size);
                for row in y..y + size {
                    texture.copy_row(0, row, x..x + size, &mut samples);
                }
                depth::contour(&samples, size)
            }
            (None, None) => return Err(Error::Invalid("depth map without texture")),
        };
        let mut neighbours = [0u16; intra::MAX_NEIGHBOURS];
        self.gather_neighbours(0, x, y, size, &mut neighbours);
        let max = (1 << self.sps.bit_depth_luma) - 1;
        let plane = &mut self.pic.planes[0];
        let stride = plane.width;
        depth::predict_areas(
            &pattern,
            areas.offsets,
            views.depth_table.as_deref(),
            max,
            &neighbours,
            size,
            &mut plane.data[y * stride + x..],
            stride,
        );
        Ok(())
    }

    /// The prediction units of an inter unit and what follows them.
    #[allow(clippy::too_many_arguments)]
    fn inter_view_unit(
        &mut self,
        views: &ViewRefs,
        (x, y): (usize, usize),
        log2: u32,
        depth: u8,
        bypass: bool,
        partition: Partition,
        skipped: bool,
    ) -> Result<()> {
        let size = 1usize << log2;
        let stride4 = self.pic.stride4;
        let tools = &views.header.tools;
        let blocks = partition.blocks(x, y, size);
        let mut coded = [None, None, None, None];
        for (coded, block) in coded.iter_mut().zip(blocks.iter().flatten()) {
            *coded = Some(self.prediction_unit(block, depth, skipped)?);
        }
        let first = coded[0].as_ref();
        let merged = matches!(first, Some(CodedMotion::Merge(_)));
        let whole = partition == Partition::Whole;

        // cu_extension()
        let in_halves = matches!(partition, Partition::Rows(2) | Partition::Columns(2));
        let depth_partitions = tools.depth_partitions
            && views.default_view.is_some()
            && log2 > 3
            && in_halves
            && self.bin(cabac::DEPTH_PARTITIONS);
        let dc_only = !skipped && tools.inter_dc_only && whole && self.bin(cabac::DC_ONLY);
        let mut residual_weight = 0;
        if whole && tools.residual_prediction && views.predicts_residuals() {
            residual_weight = self.residual_weight(x, y);
            if residual_weight > 0 {
                if let Some(maps) = &mut self.pic.views {
                    Picture::fill(&mut maps.residual_predicted, stride4, x, y, size, true);
                }
            }
        }
        let may_compensate = match first {
            Some(CodedMotion::Merge(index)) => {
                *index != 0 || !views.header.no_illumination_in_first
            }
            Some(CodedMotion::Vectors(vectors)) => vectors.iter().enumerate().any(|(l, vector)| {
                vector.is_some_and(|vector| {
                    self.header.refs[l][vector.ref_idx].view as u32 != views.header.view
                })
            }),
            None => false,
        };
        let illumination = whole
            && views.header.illumination
            && may_compensate
            && residual_weight == 0
            && self.bin(cabac::ILLUMINATION);
        let offset = if dc_only { self.depth_offset(1)? } else { 0 };

        let mut unit = ViewUnit::default();
        if views.header.disparity {
            unit = self.motion_context().disparity(views, (x, y), size, merged);
            if let Some(maps) = &mut self.pic.views {
                let disparity = (unit.refined, unit.view as u8);
                Picture::fill(&mut maps.disparities, stride4, x, y, size, disparity);
            }
        }
        unit.depth_partitions = depth_partitions;
        unit.illumination = illumination;
        unit.residual_weight = residual_weight;

        let mut halves = Vec::new();
        for (coded, block) in coded.iter().flatten().zip(blocks.iter().flatten()) {
            let mut parts = Vec::new();
            match coded {
                CodedMotion::Merge(index) => {
                    let source = self.merge_source(block, (x, y), size);
                    let context = self.motion_context();
                    let origin =
                        context.merge_views(views, &unit, &source, block, *index, &mut parts);
                    let view = matches!(origin, Origin::View | Origin::ShiftedView);
                    let synthesis = origin == Origin::Synthesis;
                    let &Block { x, y, width, height, .. } = block;
                    if let Some(maps) = &mut self.pic.views {
                        let maps =
                            [(&mut maps.inter_view, view), (&mut maps.synthesized, synthesis)];
                        for (map, set) in maps {
                            Picture::fill_rect(map, stride4, x, y, width, height, set);
                        }
                    }
                }
                CodedMotion::Vectors(vectors) => {
                    parts.push((*block, self.predicted_motion(block, vectors)));
                }
            }
            for (part, motion) in &parts {
                self.store_motion(part, *motion);
            }
            if depth_partitions {
                halves.push(parts[0].1);
            } else {
                for (part, motion) in &parts {
                    self.predict_part(views, &unit, (x, y), size, part, motion);
                }
            }
            let &Block { x: bx, y: by, width, height, .. } = block;
            Picture::fill_rect(&mut self.pic.decoded, stride4, bx, by, width, height, true);
            self.mark_inner_edges((x, y), block);
        }
        if let [first, second] = halves[..] {
            let columns = matches!(partition, Partition::Columns(_));
            self.predict_by_depth(views, &unit, (x, y), size, [first, second], columns);
        }
        if dc_only {
            self.add_offset(x, y, size, offset);
        }
        if skipped || dc_only {
            self.mark_transform_edges(x, y, log2, false);
            return Ok(());
        }
        self.inter_residual((x, y), log2, bypass, partition, merged && whole)
    }

    /// iv_res_pred_weight_idx
    fn residual_weight(&mut self, x: usize, y: usize) -> u32 {
        let left = self.available(x as isize - 1, y as isize)
            && self
                .pic
                .views
                .as_ref()
                .is_some_and(|maps| maps.residual_predicted[self.pic.unit(x - 1, y)]);
        if !self.bin(cabac::RESIDUAL_WEIGHT + left as usize) {
            0
        } else {
            1 + self.bin(cabac::RESIDUAL_WEIGHT + 2) as u32
        }
    }

    /// Predicts a block of a coding unit with the same motion everywhere.
    fn predict_part(
        &mut self,
        views: &ViewRefs,
        unit: &ViewUnit,
        (x, y): (usize, usize),
        size: usize,
        block: &Block,
        motion: &Motion,
    ) {
        let mut extras = Extras::default();
        extras.mv_shift = 2 * views.header.depth as u32;
        let poc = self.pic.poc;
        extras.predict_residual(self.refs, self.header, views, unit, (x, y), poc, block, motion);
        if unit.illumination {
            let mut parameters = [[None; 3]; 2];
            for l in (0..2).filter(|&l| motion.uses(l)) {
                for (c, parameters) in
                    parameters[l].iter_mut().enumerate().take(self.pic.planes.len())
                {
                    *parameters = self.illumination(views, (x, y), size, c, motion, l);
                }
            }
            extras.illumination = Some(parameters);
        }
        inter::predict(self.pic, self.refs, self.header, block, motion, &extras, &mut self.scratch);
    }

    /// Difference in brightness to a picture of another view (I.8.5.3.3.2.2).
    fn illumination(
        &self,
        views: &ViewRefs,
        (x, y): (usize, usize),
        size: usize,
        c: usize,
        motion: &Motion,
        l: usize,
    ) -> Option<inter::views::Illumination> {
        let index = motion.ref_idx[l] as usize;
        if self.header.refs[l][index].view as u32 == views.header.view {
            return None;
        }
        let above = self.available(x as isize, y as isize - 1);
        let left = self.available(x as isize - 1, y as isize);
        if !above && !left {
            // Only makes a difference for the rounding.
            return Some(inter::views::Illumination { weight: 32, offset: 0 });
        }
        let (sx, sy) = if c == 0 { (1, 1) } else { self.sps.chroma.subsampling() };
        let (x, y, width, height) = (x / sx, y / sy, size / sx, size / sy);
        let mut current = Vec::with_capacity(width + height);
        if above {
            current.extend(self.row_above(c, y)[x..x + width].iter().step_by(2));
        }
        if left {
            let plane = &self.pic.planes[c];
            let rows = (y..y + height).step_by(2);
            current.extend(rows.map(|row| plane.data[row * plane.width + x - 1]));
        }
        let place = |start: usize, v: i16, step: usize| {
            let shift = 1 + step as u32;
            start as isize + ((v as isize + (1 << (shift - 1))) >> shift)
        };
        let at = (place(x, motion.mv[l].0, sx), place(y, motion.mv[l].1, sy));
        let mut reference = Vec::with_capacity(width + height);
        let picture = &self.refs[l][index];
        reference_neighbours(picture, c, at, (width, height), above, left, &mut reference);
        Some(illumination(&current, &reference, self.sps.bit_depth(c), c == 0))
    }

    /// Predicts a unit whose two parts meet at an edge of the depth map
    /// (I.8.5.3.5).
    fn predict_by_depth(
        &mut self,
        views: &ViewRefs,
        unit: &ViewUnit,
        (x, y): (usize, usize),
        size: usize,
        motions: [Motion; 2],
        columns: bool,
    ) {
        let block = super::whole_block(x, y, size);
        let mut near = vec![false; size * size];
        if let Some(map) = views.depth_map(unit.view) {
            // The reference software and the official streams move a block that
            // starts outside of the map to its edge, against the text.
            let start = |start: usize, v: i16, limit: usize| {
                (start as isize + ((v as isize + 2) >> 2)).clamp(0, limit as isize - 1)
            };
            let x = start(x, unit.refined.0, self.sps.width);
            let y = start(y, unit.refined.1, self.sps.height);
            let depth =
                |dx: usize, dy: usize| map.nearest_luma(x + dx as isize, y + dy as isize) as u32;
            let last = size - 1;
            let corners = depth(0, 0) + depth(0, last) + depth(last, 0) + depth(last, last);
            for (dy, row) in near.chunks_exact_mut(size).enumerate() {
                for (dx, near) in row.iter_mut().enumerate() {
                    *near = depth(dx, dy) > corners >> 2;
                }
            }
        }
        let extras = Extras::default();
        let predict = |s: &mut Self, motion: &Motion| {
            inter::predict(s.pic, s.refs, s.header, &block, motion, &extras, &mut s.scratch);
        };
        predict(self, &motions[0]);
        let (sx, sy) = self.sps.chroma.subsampling();
        let steps = |c: usize| if c == 0 { (1, 1) } else { (sx, sy) };
        let planes = self.pic.planes.len();
        let copies: Vec<Vec<u16>> = (0..planes)
            .map(|c| {
                let (sx, sy) = steps(c);
                let plane = &self.pic.planes[c];
                let rows = plane.data[y / sy * plane.width + x / sx..].chunks(plane.width);
                rows.take(size / sy).flat_map(|row| &row[..size / sx]).copied().collect()
            })
            .collect();
        predict(self, &motions[1]);
        for (c, mut copy) in copies.into_iter().enumerate() {
            let (sx, sy) = steps(c);
            let (width, height) = (size / sx, size / sy);
            let plane = &mut self.pic.planes[c];
            let stride = plane.width;
            let out = &mut plane.data[y / sy * stride + x / sx..];
            for (dy, row) in copy.chunks_exact_mut(width).enumerate() {
                for (dx, d) in row.iter_mut().enumerate() {
                    if near[dy * sy * size + dx * sx] != near[0] {
                        *d = out[dy * stride + dx];
                    }
                }
            }
            // Softens the edge between the parts.
            let (length, step) = if columns { (width, 1) } else { (height, width) };
            let (scale, near_step) = if columns { (sx, 1) } else { (sy, size) };
            for dy in 0..height {
                for dx in 0..width {
                    let (at, position) = (dy * width + dx, if columns { dx } else { dy });
                    let near_at = dy * sy * size + dx * sx;
                    let before = near[near_at - (position * scale).min(scale) * near_step];
                    // The text takes the last row or column of the map for the
                    // last chroma samples, the official streams do not.
                    let after = if position + 1 < length { scale } else { 0 };
                    let after = near[near_at + after * near_step];
                    out[dy * stride + dx] = if before == after {
                        copy[at]
                    } else {
                        let previous = if position > 0 { copy[at - step] } else { copy[at] };
                        let next = if position + 1 < length { copy[at + step] } else { copy[at] };
                        ((previous as u32 + 2 * copy[at] as u32 + next as u32) >> 2) as u16
                    };
                }
            }
        }
    }
}
