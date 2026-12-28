//! Decoding of slice data: coding tree syntax (H.265 7.3.8) together with
//! the reconstruction of each block.

use crate::cabac::{self, Cabac, Contexts};
use crate::error::{Error, Result};
use crate::inter::{self, Extras, Scratch};
use crate::intra::{self, BlockInfo};
use crate::motion::{self, Block, Motion, Mv};
use crate::params::{CtbLayout, Pcm, Pps, Sps};
use crate::picture::{Partition, Picture, Sao, SaoMode, NOT_DECODED};
use crate::residual::{self, ResidualParams};
use crate::simd;
use crate::slice::{SliceHeader, SliceType};
use crate::transform::Precision;
use crate::views::ViewRefs;
use crate::work::RefLists;
use crate::{transform, ChromaFormat};

mod views;

use views::Areas;

/// State that a dependent slice segment takes over from the one before it.
pub(crate) struct Carry {
    contexts: Contexts,
    qp: i32,
    chroma_qp_offsets: [i32; 2],
    next_ts: usize,
}

impl Carry {
    /// Address in decoding order of the CTB after the segment.
    #[cfg(test)]
    pub fn next_ts(&self) -> usize {
        self.next_ts
    }
}

/// Chroma mode for 4:2:2, by the mode that would apply to 4:4:4 (table 8-3).
#[rustfmt::skip]
const MODE_422: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20,
    21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28, 29, 29, 30, 31,
];

/// QpC for 4:2:0 as a function of qPi (table 8-10).
pub(crate) fn chroma_qp(format: ChromaFormat, qp: i32) -> i32 {
    if format != ChromaFormat::Yuv420 {
        return qp.min(51);
    }
    match qp {
        ..=29 => qp,
        30..=43 => [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37][qp as usize - 30],
        _ => qp - 6,
    }
}

/// Position and size of a coding unit and its prediction modes.
struct CodingUnit {
    bypass: bool,
    intra: bool,
    /// Whether the unit is split into four intra prediction blocks.
    nxn: bool,
    /// Whether the first split of the transform tree is implied, because an
    /// inter unit has several prediction blocks.
    implied_split: bool,
    max_transform_depth: u32,
    luma_modes: [u8; 4],
    chroma_modes: [u8; 4],
    /// Whether chroma may be predicted from the luma residual.
    cross_component: [bool; 4],
    /// Prediction blocks that consist of two areas, in depth maps.
    areas: [Option<Areas>; 4],
}

impl Partition {
    /// The prediction blocks of a unit.
    fn blocks(self, x: usize, y: usize, size: usize) -> [Option<Block>; 4] {
        let whole = whole_block(x, y, size);
        match self {
            Partition::Whole => [Some(whole), None, None, None],
            Partition::Rows(quarters) => {
                let height = size / 4 * quarters;
                let first = Block { height, ..whole };
                let second =
                    Block { y: y + height, height: size - height, second_row: true, ..whole };
                [Some(first), Some(second), None, None]
            }
            Partition::Columns(quarters) => {
                let width = size / 4 * quarters;
                let first = Block { width, ..whole };
                let second =
                    Block { x: x + width, width: size - width, second_column: true, ..whole };
                [Some(first), Some(second), None, None]
            }
            Partition::Quarters => {
                let half = size / 2;
                [(0, 0), (half, 0), (0, half), (half, half)]
                    .map(|(dx, dy)| Some(whole_block(x + dx, y + dy, half)))
            }
        }
    }
}

/// Motion of a prediction block as the stream codes it.
enum CodedMotion {
    /// Taken over from this candidate.
    Merge(usize),
    Vectors([Option<CodedVector>; 2]),
}

#[derive(Clone, Copy)]
struct CodedVector {
    ref_idx: usize,
    difference: Mv,
    /// Which of the two predictors it is a difference to.
    predictor: usize,
}

impl CodingUnit {
    /// A unit with one intra prediction mode and no residual.
    fn intra(bypass: bool, mode: u8) -> CodingUnit {
        CodingUnit {
            bypass,
            intra: true,
            nxn: false,
            implied_split: false,
            max_transform_depth: 0,
            luma_modes: [mode; 4],
            chroma_modes: [mode; 4],
            cross_component: [false; 4],
            areas: [None; 4],
        }
    }

    /// Index of the intra prediction block that contains a luma sample.
    fn part(&self, sps: &Sps, x: usize, y: usize) -> usize {
        if !self.nxn {
            return 0;
        }
        let half = 1usize << (sps.min_cb_log2 - 1);
        ((x & half != 0) as usize) | ((y & half != 0) as usize) << 1
    }
}

/// Coded block flags of the chroma blocks of a transform tree node. The
/// second flag of each component is for the lower block in 4:2:2.
type ChromaCbf = [[bool; 2]; 2];

fn whole_block(x: usize, y: usize, size: usize) -> Block {
    Block { x, y, width: size, height: size, second_column: false, second_row: false }
}

pub(crate) struct SliceDecoder<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    layout: &'a CtbLayout,
    header: &'a SliceHeader,
    pic: &'a mut Picture,
    pub cabac: Cabac<'a>,
    ctx: Contexts,
    /// Address in raster scan of the current CTB.
    ctb: usize,
    /// QpY of the previous coding unit in decoding order.
    last_qp: i32,
    /// The next quantization group is the first of its slice, tile or CTB row.
    first_group: bool,
    /// Predicted QpY of the current quantization group.
    predicted_qp: i32,
    qp_delta: i32,
    qp_delta_coded: bool,
    /// QpY of the current coding unit.
    qp: i32,
    /// QP offsets for Cb and Cr that the coding unit has chosen.
    chroma_qp_offsets: [i32; 2],
    chroma_qp_offsets_coded: bool,
    coeffs: [i32; 32 * 32],
    /// Residual of the last luma block, if chroma may be predicted from it.
    luma_residual: Vec<i32>,
    /// Reference picture lists.
    refs: &'a RefLists,
    /// Only for 3D-HEVC.
    views: Option<&'a ViewRefs>,
    scratch: Scratch,
}

impl<'a> SliceDecoder<'a> {
    /// Decodes one slice segment. `data` is its unescaped payload. `row_done`
    /// is called when a CTB on the right edge of the picture is complete;
    /// decoding stops if that fails.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        sps: &'a Sps,
        pps: &'a Pps,
        layout: &'a CtbLayout,
        header: &'a SliceHeader,
        refs: &'a RefLists,
        views: Option<&'a ViewRefs>,
        pic: &'a mut Picture,
        data: &'a [u8],
        carry: Option<Carry>,
        row_done: &mut dyn FnMut(&mut Picture) -> Result<()>,
    ) -> Result<Carry> {
        let cabac = Cabac::new(data, header.data_offset);
        let mut decoder = Self::new(sps, pps, layout, header, refs, views, pic, cabac, carry)?;
        decoder.slice_data(row_done)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sps: &'a Sps,
        pps: &'a Pps,
        layout: &'a CtbLayout,
        header: &'a SliceHeader,
        refs: &'a RefLists,
        views: Option<&'a ViewRefs>,
        pic: &'a mut Picture,
        cabac: Cabac<'a>,
        carry: Option<Carry>,
    ) -> Result<Self> {
        let mut last_qp = header.qp;
        let mut chroma_qp_offsets = [0; 2];
        let mut ctx = cabac::init_contexts(header.init_type(), header.qp);
        if header.dependent {
            let carry = carry.ok_or(Error::Invalid("dependent slice without a slice"))?;
            if carry.next_ts != layout.rs_to_ts[header.segment_addr] as usize {
                return Err(Error::Invalid("gap before a dependent slice"));
            }
            last_qp = carry.qp;
            chroma_qp_offsets = carry.chroma_qp_offsets;
            ctx = carry.contexts;
        }
        Ok(SliceDecoder {
            sps,
            pps,
            layout,
            header,
            pic,
            cabac,
            ctx,
            ctb: header.segment_addr,
            last_qp,
            first_group: !header.dependent,
            predicted_qp: header.qp,
            qp_delta: 0,
            qp_delta_coded: false,
            qp: header.qp,
            chroma_qp_offsets,
            chroma_qp_offsets_coded: false,
            coeffs: [0; 32 * 32],
            luma_residual: Vec::new(),
            refs,
            views,
            scratch: Scratch::new(),
        })
    }

    /// slice_segment_data()
    pub fn slice_data(
        &mut self,
        row_done: &mut dyn FnMut(&mut Picture) -> Result<()>,
    ) -> Result<Carry> {
        let first_ts = self.layout.rs_to_ts[self.header.segment_addr] as usize;
        let width = self.pic.width_in_ctbs;
        let slice_index = self.pic.slices.len() as u32 - 1;
        let mut ts = first_ts;
        loop {
            let rs = self.layout.ts_to_rs[ts] as usize;
            let (rx, ry) = (rs % width, rs / width);
            if self.pic.slice_addr[rs] != NOT_DECODED {
                return Err(Error::Invalid("coding tree block coded twice"));
            }
            self.ctb = rs;
            self.pic.slice_addr[rs] = self.header.slice_addr as u32;
            self.pic.slice_index[rs] = slice_index;

            let new_tile = ts == 0
                || self.layout.tile_id[rs]
                    != self.layout.tile_id[self.layout.ts_to_rs[ts - 1] as usize];
            let row_start = self.pps.wavefront && self.layout.starts_tile_column[rx];
            if new_tile || row_start {
                self.first_group = true;
                if ts != first_ts || self.header.dependent {
                    self.ctx = cabac::init_contexts(self.header.init_type(), self.header.qp);
                }
            }
            if row_start && !new_tile {
                let size = 1isize << self.sps.ctb_log2;
                let (x, y) = ((rx as isize + 1) * size, (ry as isize - 1) * size);
                if self.pic.available(self.layout, rs, x, y) {
                    if let Some(saved) = &self.pic.wavefront_contexts {
                        self.ctx = **saved;
                    }
                }
            }

            let result = self.coding_tree_unit(rx, ry).and_then(|()| self.cabac.check());
            if let Err(error) = result {
                self.pic.discard_ctb(rs);
                return Err(error);
            }
            let end_of_segment = self.cabac.end_of_slice_segment();

            if self.pps.wavefront
                && (self.layout.starts_tile_column[rx] || self.layout.starts_tile_column[rx - 1])
            {
                self.pic.wavefront_contexts = Some(Box::new(self.ctx));
            }
            if rx + 1 == width {
                row_done(self.pic)?;
            }
            ts += 1;
            if end_of_segment {
                break;
            }
            let Some(&next) = self.layout.ts_to_rs.get(ts) else {
                return Err(Error::Invalid("slice runs past the picture"));
            };
            let next = next as usize;
            let next_tile = self.layout.tile_id[next] != self.layout.tile_id[rs];
            if next_tile || self.pps.wavefront && self.layout.starts_tile_column[next % width] {
                if !self.cabac.end_of_substream() {
                    return Err(Error::Invalid("missing end of substream"));
                }
                self.cabac.next_substream();
            }
        }
        self.cabac.check()?;
        Ok(Carry {
            contexts: self.ctx,
            qp: self.last_qp,
            chroma_qp_offsets: self.chroma_qp_offsets,
            next_ts: ts,
        })
    }

    fn bin(&mut self, ctx: usize) -> bool {
        self.cabac.bin(&mut self.ctx[ctx])
    }

    fn available(&self, x: isize, y: isize) -> bool {
        self.pic.available(self.layout, self.ctb, x, y)
    }

    fn coding_tree_unit(&mut self, rx: usize, ry: usize) -> Result<()> {
        if self.header.sao_luma || self.header.sao_chroma {
            self.sao(rx, ry);
        }
        let log2 = self.sps.ctb_log2;
        self.coding_quadtree(rx << log2, ry << log2, log2, 0)
    }

    /// sao()
    fn sao(&mut self, rx: usize, ry: usize) {
        let ctb = self.ctb;
        let mergeable = |s: &Self, other: usize| {
            s.pic.slice_addr[other] == s.pic.slice_addr[ctb]
                && s.layout.tile_id[other] == s.layout.tile_id[ctb]
        };
        if rx > 0 && mergeable(self, ctb - 1) && self.bin(cabac::SAO_MERGE) {
            self.pic.sao[ctb] = self.pic.sao[ctb - 1];
            return;
        }
        let above = ctb.wrapping_sub(self.pic.width_in_ctbs);
        if ry > 0 && mergeable(self, above) && self.bin(cabac::SAO_MERGE) {
            self.pic.sao[ctb] = self.pic.sao[above];
            return;
        }
        let mut params = [Sao::default(); 3];
        for c in 0..self.sps.chroma.planes() {
            let enabled = if c == 0 { self.header.sao_luma } else { self.header.sao_chroma };
            if !enabled {
                continue;
            }
            // Cr shares the type and the edge class of Cb.
            let mut mode = if c == 2 {
                params[1].mode
            } else if !self.bin(cabac::SAO_TYPE) {
                SaoMode::Off
            } else if self.cabac.bypass() {
                SaoMode::Edge(0)
            } else {
                SaoMode::Band(0)
            };
            if mode == SaoMode::Off {
                continue;
            }
            let max = (1 << (self.sps.bit_depth(c).min(10) - 5)) - 1;
            let mut offsets = [0i16; 4];
            for o in &mut offsets {
                while *o < max && self.cabac.bypass() {
                    *o += 1;
                }
            }
            match &mut mode {
                SaoMode::Band(position) => {
                    for o in &mut offsets {
                        if *o != 0 && self.cabac.bypass() {
                            *o = -*o;
                        }
                    }
                    *position = self.cabac.bypass_bits(5) as u8;
                }
                SaoMode::Edge(class) => {
                    if c != 2 {
                        *class = self.cabac.bypass_bits(2) as u8;
                    }
                    offsets[2] = -offsets[2];
                    offsets[3] = -offsets[3];
                }
                SaoMode::Off => {}
            }
            let shift = self.pps.tools.sao_shift[(c > 0) as usize];
            params[c] = Sao { mode, offsets: offsets.map(|o| o << shift) };
        }
        self.pic.sao[ctb] = params;
    }

    fn coding_quadtree(&mut self, x: usize, y: usize, log2: u32, depth: u8) -> Result<()> {
        let size = 1usize << log2;
        let (width, height) = (self.sps.width, self.sps.height);
        let can_split = log2 > self.sps.min_cb_log2;
        let inside = x + size <= width && y + size <= height;
        // Depth maps can be divided no further than the texture.
        let follows =
            |views: &ViewRefs| views.texture_unit(x, y).is_some_and(|unit| unit.0 >= log2);
        let split = if inside && self.views.is_some_and(follows) {
            false
        } else if inside && can_split {
            let deeper = |s: &Self, x: isize, y: isize| {
                s.available(x, y) && s.pic.cu_depth[s.pic.unit(x as usize, y as usize)] > depth
            };
            let (x, y) = (x as isize, y as isize);
            let inc = deeper(self, x - 1, y) as usize + deeper(self, x, y - 1) as usize;
            self.bin(cabac::SPLIT_CU + inc)
        } else {
            can_split
        };
        if let Some(delta_depth) = self.pps.cu_qp_delta_depth {
            if log2 + delta_depth.min(self.sps.ctb_log2 - 3) >= self.sps.ctb_log2 {
                self.start_quantization_group(x, y);
            }
        } else if depth == 0 {
            self.start_quantization_group(x, y);
        }
        if let Some(offsets) = &self.pps.tools.chroma_qp_offsets {
            if log2 + offsets.depth >= self.sps.ctb_log2 {
                self.chroma_qp_offsets_coded = false;
            }
        }
        if !split {
            return self.coding_unit(x, y, log2, depth);
        }
        let half = size / 2;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            if x + dx < width && y + dy < height {
                self.coding_quadtree(x + dx, y + dy, log2 - 1, depth + 1)?;
            }
        }
        Ok(())
    }

    /// Derives the predicted luma QP (8.6.1).
    fn start_quantization_group(&mut self, x: usize, y: usize) {
        self.qp_delta = 0;
        self.qp_delta_coded = false;
        let previous = if self.first_group { self.header.qp } else { self.last_qp };
        // The neighbours only count within the current CTB, where everything
        // that precedes in decoding order is available.
        let mask = (1usize << self.sps.ctb_log2) - 1;
        let left =
            if x & mask != 0 { self.pic.qp[self.pic.unit(x - 1, y)] as i32 } else { previous };
        let above =
            if y & mask != 0 { self.pic.qp[self.pic.unit(x, y - 1)] as i32 } else { previous };
        self.predicted_qp = (left + above + 1) >> 1;
        self.qp = self.predicted_qp;
    }

    fn coding_unit(&mut self, x: usize, y: usize, log2: u32, depth: u8) -> Result<()> {
        let size = 1usize << log2;
        let stride4 = self.pic.stride4;
        self.update_qp();
        let bypass = self.pps.transquant_bypass && self.bin(cabac::TRANSQUANT_BYPASS);
        if bypass {
            self.pic.any_keep = true;
            Picture::fill(&mut self.pic.keep, stride4, x, y, size, true);
        }
        Picture::fill(&mut self.pic.cu_depth, stride4, x, y, size, depth);
        if let Some(views) = self.views {
            return self.view_unit(views, (x, y), log2, depth, bypass);
        }
        let mut intra = true;
        if self.header.slice_type != SliceType::I {
            if self.skip_flag(x, y) {
                Picture::fill(&mut self.pic.skipped, stride4, x, y, size, true);
                self.prediction_block((x, y), size, whole_block(x, y, size), depth, true)?;
                self.mark_transform_edges(x, y, log2, false);
                self.finish_unit(x, y, size);
                return Ok(());
            }
            intra = self.bin(cabac::PRED_MODE);
        }
        if !intra {
            return self.inter_unit(x, y, log2, depth, bypass);
        }
        let nxn = log2 == self.sps.min_cb_log2 && !self.bin(cabac::PART_MODE);
        self.intra_unit(x, y, log2, bypass, nxn)?;
        self.finish_unit(x, y, size);
        Ok(())
    }

    /// cu_skip_flag
    fn skip_flag(&mut self, x: usize, y: usize) -> bool {
        let skipped = |s: &Self, x: isize, y: isize| {
            s.available(x, y) && s.pic.skipped[s.pic.unit(x as usize, y as usize)]
        };
        let left = skipped(self, x as isize - 1, y as isize);
        let above = skipped(self, x as isize, y as isize - 1);
        self.bin(cabac::CU_SKIP + left as usize + above as usize)
    }

    /// The rest of a coding unit that is predicted from its neighbours.
    fn intra_unit(&mut self, x: usize, y: usize, log2: u32, bypass: bool, nxn: bool) -> Result<()> {
        let size = 1usize << log2;
        let stride4 = self.pic.stride4;
        if nxn {
            self.set_partition(x, y, size, Partition::Quarters);
        }
        let pcm = match self.sps.pcm {
            Some(pcm) if !nxn && (pcm.min_log2..=pcm.max_log2).contains(&log2) => {
                self.cabac.pcm_flag().then_some(pcm)
            }
            _ => None,
        };
        if let Some(pcm) = pcm {
            self.mark_transform_edges(x, y, log2, true);
            self.pcm_samples(x, y, log2, pcm)?;
            Picture::fill(&mut self.pic.intra_mode, stride4, x, y, size, intra::DC);
            Picture::fill(&mut self.pic.decoded, stride4, x, y, size, true);
        } else {
            let mut cu = self.prediction_modes(x, y, log2, bypass, nxn);
            if let Some(views) = self.views {
                if self.intra_extension(views, &mut cu, x, y, log2)? {
                    return Ok(());
                }
            }
            self.transform_tree(&cu, (x, y), (x, y), log2, 0, 0, [[true; 2]; 2])?;
        }
        Ok(())
    }

    /// Notes how a unit is divided, if other pictures need to know.
    fn set_partition(&mut self, x: usize, y: usize, size: usize, partition: Partition) {
        let stride4 = self.pic.stride4;
        if let Some(maps) = &mut self.pic.views {
            Picture::fill(&mut maps.partitions, stride4, x, y, size, partition);
        }
    }

    fn finish_unit(&mut self, x: usize, y: usize, size: usize) {
        Picture::fill(&mut self.pic.qp, self.pic.stride4, x, y, size, self.qp as i8);
        self.last_qp = self.qp;
        self.first_group = false;
    }

    /// The rest of a coding unit that is predicted from other pictures.
    fn inter_unit(&mut self, x: usize, y: usize, log2: u32, depth: u8, bypass: bool) -> Result<()> {
        let size = 1usize << log2;
        let partition = self.inter_partition(log2);
        self.set_partition(x, y, size, partition);
        let mut merged = false;
        for block in partition.blocks(x, y, size).into_iter().flatten() {
            let merge = self.prediction_block((x, y), size, block, depth, false)?;
            merged = merge && partition == Partition::Whole;
        }
        self.inter_residual((x, y), log2, bypass, partition, merged)?;
        self.finish_unit(x, y, size);
        Ok(())
    }

    /// Residual of an inter unit. `merged` units always have one.
    fn inter_residual(
        &mut self,
        (x, y): (usize, usize),
        log2: u32,
        bypass: bool,
        partition: Partition,
        merged: bool,
    ) -> Result<()> {
        if merged || self.bin(cabac::RQT_ROOT_CBF) {
            let max_transform_depth = self.sps.max_transform_depth_inter;
            let cu = CodingUnit {
                bypass,
                intra: false,
                nxn: false,
                implied_split: max_transform_depth == 0 && partition != Partition::Whole,
                max_transform_depth,
                luma_modes: [intra::DC; 4],
                chroma_modes: [intra::DC; 4],
                cross_component: [true; 4],
                areas: [None; 4],
            };
            self.transform_tree(&cu, (x, y), (x, y), log2, 0, 0, [[true; 2]; 2])?;
        } else {
            self.mark_transform_edges(x, y, log2, false);
        }
        Ok(())
    }

    /// part_mode of an inter unit.
    fn inter_partition(&mut self, log2: u32) -> Partition {
        if self.bin(cabac::PART_MODE) {
            return Partition::Whole;
        }
        let rows = self.bin(cabac::PART_MODE_INTER);
        if log2 == self.sps.min_cb_log2 {
            return if rows {
                Partition::Rows(2)
            } else if log2 == 3 || self.bin(cabac::PART_MODE_INTER + 1) {
                Partition::Columns(2)
            } else {
                Partition::Quarters
            };
        }
        let quarters = if !self.sps.amp || self.bin(cabac::PART_MODE_INTER + 2) {
            2
        } else if self.cabac.bypass() {
            3
        } else {
            1
        };
        if rows {
            Partition::Rows(quarters)
        } else {
            Partition::Columns(quarters)
        }
    }

    /// Parses prediction_unit(), derives its motion and predicts the samples.
    /// Returns whether the block is merged.
    fn prediction_block(
        &mut self,
        (cu_x, cu_y): (usize, usize),
        cu_size: usize,
        block: Block,
        depth: u8,
        skip: bool,
    ) -> Result<bool> {
        let coded = self.prediction_unit(&block, depth, skip)?;
        let motion = match &coded {
            CodedMotion::Merge(index) => {
                let source = self.merge_source(&block, (cu_x, cu_y), cu_size);
                let mut motion = self.motion_context().merge(&source, *index);
                if block.width + block.height == 12 {
                    motion.make_single();
                }
                motion
            }
            CodedMotion::Vectors(vectors) => self.predicted_motion(&block, vectors),
        };
        self.store_motion(&block, motion);
        let Block { x, y, width, height, .. } = block;
        let stride4 = self.pic.stride4;
        Picture::fill_rect(&mut self.pic.decoded, stride4, x, y, width, height, true);
        let extras = Extras::default();
        inter::predict(
            self.pic,
            self.refs,
            self.header,
            &block,
            &motion,
            &extras,
            &mut self.scratch,
        );
        self.mark_inner_edges((cu_x, cu_y), &block);
        Ok(matches!(coded, CodedMotion::Merge(_)))
    }

    fn store_motion(&mut self, block: &Block, motion: Motion) {
        let &Block { x, y, width, height, .. } = block;
        let stride4 = self.pic.stride4;
        Picture::fill_rect(&mut self.pic.motion, stride4, x, y, width, height, motion);
    }

    /// Records edges between the blocks of a unit; those around it are also
    /// edges of transform blocks.
    fn mark_inner_edges(&mut self, (cu_x, cu_y): (usize, usize), block: &Block) {
        let &Block { x, y, width, height, .. } = block;
        if x > cu_x && x % 8 == 0 {
            self.mark_edge(x, y, height / 4, true, false, false);
        }
        if y > cu_y && y % 8 == 0 {
            self.mark_edge(x, y, width / 4, false, false, false);
        }
    }

    /// The block that merge candidates are taken for. With parallel merging,
    /// all blocks of an 8x8 unit share the candidates of the whole unit.
    fn merge_source(&self, block: &Block, (x, y): (usize, usize), size: usize) -> Block {
        if self.pps.parallel_merge_log2 > 2 && size == 8 {
            whole_block(x, y, size)
        } else {
            *block
        }
    }

    /// prediction_unit()
    fn prediction_unit(&mut self, block: &Block, depth: u8, skip: bool) -> Result<CodedMotion> {
        let header = self.header;
        if skip || self.bin(cabac::MERGE_FLAG) {
            let max = header.max_merge_candidates;
            let mut index = 0;
            if max > 1 && self.bin(cabac::MERGE_IDX) {
                index = 1;
                while index < max - 1 && self.cabac.bypass() {
                    index += 1;
                }
            }
            return Ok(CodedMotion::Merge(index));
        }
        let mut lists = [true, false];
        if header.slice_type == SliceType::B {
            let small = block.width + block.height == 12;
            if !small && self.bin(cabac::INTER_PRED_IDC + depth as usize) {
                lists = [true, true];
            } else if self.bin(cabac::INTER_PRED_IDC + 4) {
                lists = [false, true];
            }
        }
        let mut vectors = [None; 2];
        for l in (0..2).filter(|&l| lists[l]) {
            let ref_idx = self.ref_idx(header.num_refs[l]);
            let difference = if l == 1 && header.mvd_l1_zero && lists[0] {
                Mv::default()
            } else {
                self.mv_difference()?
            };
            let predictor = self.bin(cabac::MVP_FLAG) as usize;
            vectors[l] = Some(CodedVector { ref_idx, difference, predictor });
        }
        Ok(CodedMotion::Vectors(vectors))
    }

    fn predicted_motion(&self, block: &Block, vectors: &[Option<CodedVector>; 2]) -> Motion {
        let mut motion = Motion::INTRA;
        for (l, vector) in vectors.iter().enumerate() {
            let Some(CodedVector { ref_idx, difference, predictor }) = *vector else { continue };
            let predictor = self.motion_context().predict(block, l, ref_idx, predictor);
            motion.ref_idx[l] = ref_idx as i8;
            motion.mv[l] =
                Mv(predictor.0.wrapping_add(difference.0), predictor.1.wrapping_add(difference.1));
        }
        motion
    }

    fn motion_context(&self) -> motion::Context<'_> {
        let header = self.header;
        let collocated = if header.temporal_mvp {
            self.refs[header.collocated_list].get(header.collocated_ref)
        } else {
            None
        };
        motion::Context {
            pps: self.pps,
            layout: self.layout,
            header,
            pic: self.pic,
            collocated: collocated.map(|p| &**p),
            ctb: self.ctb,
        }
    }

    /// ref_idx_l0, ref_idx_l1
    fn ref_idx(&mut self, count: usize) -> usize {
        let mut index = 0;
        while index + 1 < count {
            let more = match index {
                0 | 1 => self.bin(cabac::REF_IDX + index),
                _ => self.cabac.bypass(),
            };
            if !more {
                break;
            }
            index += 1;
        }
        index
    }

    /// mvd_coding()
    fn mv_difference(&mut self) -> Result<Mv> {
        let nonzero = [self.bin(cabac::MVD_GREATER0), self.bin(cabac::MVD_GREATER0)];
        let greater1 = nonzero.map(|n| n && self.bin(cabac::MVD_GREATER1));
        let mut component = |i: usize| -> Result<i16> {
            if !nonzero[i] {
                return Ok(0);
            }
            let mut value = 1i32;
            if greater1[i] {
                let mut k = 1;
                value = 2;
                while self.cabac.bypass() {
                    value += 1 << k;
                    k += 1;
                    if k > 15 {
                        return Err(Error::Invalid("motion vector difference"));
                    }
                }
                value += self.cabac.bypass_bits(k) as i32;
            }
            if self.cabac.bypass() {
                value = -value;
            }
            i16::try_from(value).map_err(|_| Error::Invalid("motion vector difference"))
        };
        Ok(Mv(component(0)?, component(1)?))
    }

    fn pcm_samples(&mut self, x: usize, y: usize, log2: u32, pcm: Pcm) -> Result<()> {
        let (sx, sy) = self.sps.chroma.subsampling();
        let size = 1usize << log2;
        let planes = self.pic.planes.len();
        let bits: usize = (0..planes)
            .map(|c| match c {
                0 => size * size * pcm.bits_luma as usize,
                _ => (size / sx) * (size / sy) * pcm.bits_chroma as usize,
            })
            .sum();
        let raw = self.cabac.raw_bytes(bits.div_ceil(8))?;
        let mut r = crate::bits::BitReader::new(raw);
        for c in 0..planes {
            let (sx, sy, bits) =
                if c == 0 { (1, 1, pcm.bits_luma) } else { (sx, sy, pcm.bits_chroma) };
            let shift = self.sps.bit_depth(c) - bits;
            let plane = &mut self.pic.planes[c];
            for row in 0..size / sy {
                let start = (y / sy + row) * plane.width + x / sx;
                for d in &mut plane.data[start..start + size / sx] {
                    *d = (r.bits(bits)? << shift) as u16;
                }
            }
        }
        if pcm.loop_filter_disabled {
            self.pic.any_keep = true;
            Picture::fill(&mut self.pic.keep, self.pic.stride4, x, y, size, true);
        }
        Ok(())
    }

    /// Reads the intra prediction modes of a coding unit (8.4.2, 8.4.3).
    fn prediction_modes(
        &mut self,
        x: usize,
        y: usize,
        log2: u32,
        bypass: bool,
        nxn: bool,
    ) -> CodingUnit {
        let parts = if nxn { 4 } else { 1 };
        let size = (1usize << log2) >> nxn as u32;
        let mut most_probable = [false; 4];
        let mut areas = [None; 4];
        for i in 0..parts {
            if let Some(views) = self.views {
                areas[i] = self.areas(views, log2 - nxn as u32);
            }
            most_probable[i] = areas[i].is_none() && self.bin(cabac::PREV_INTRA_LUMA_PRED);
        }
        let mut luma_modes = [intra::DC; 4];
        for i in 0..parts {
            let (px, py) = (x + (i & 1) * size, y + (i >> 1) * size);
            if areas[i].is_some() {
                Picture::fill(&mut self.pic.intra_mode, self.pic.stride4, px, py, size, intra::DC);
                continue;
            }
            let mut candidates = self.candidate_modes(px, py, x, y);
            let mode = if most_probable[i] {
                let index = if self.cabac.bypass() { 1 + self.cabac.bypass() as usize } else { 0 };
                candidates[index]
            } else {
                let mut mode = self.cabac.bypass_bits(5) as u8;
                candidates.sort_unstable();
                for c in candidates {
                    mode += (mode >= c) as u8;
                }
                mode
            };
            luma_modes[i] = mode;
            Picture::fill(&mut self.pic.intra_mode, self.pic.stride4, px, py, size, mode);
        }
        let mut chroma_modes = [intra::DC; 4];
        let mut cross_component = [true; 4];
        let chroma_parts = match self.sps.chroma {
            ChromaFormat::Monochrome => 0,
            ChromaFormat::Yuv444 => parts,
            _ => 1,
        };
        for i in 0..chroma_parts {
            let luma = luma_modes[i];
            let mut mode = luma;
            if self.bin(cabac::INTRA_CHROMA_PRED_MODE) {
                cross_component[i] = false;
                let index = self.cabac.bypass_bits(2) as usize;
                mode = [intra::PLANAR, intra::VERTICAL, intra::HORIZONTAL, intra::DC][index];
                if mode == luma {
                    mode = 34;
                }
            }
            if self.sps.chroma == ChromaFormat::Yuv422 {
                mode = MODE_422[mode as usize];
            }
            chroma_modes[i] = mode;
        }
        for i in chroma_parts.max(1)..4 {
            chroma_modes[i] = chroma_modes[0];
            cross_component[i] = cross_component[0];
        }
        for i in parts..4 {
            luma_modes[i] = luma_modes[0];
        }
        CodingUnit {
            bypass,
            intra: true,
            nxn,
            implied_split: nxn,
            max_transform_depth: self.sps.max_transform_depth_intra + nxn as u32,
            luma_modes,
            chroma_modes,
            cross_component,
            areas,
        }
    }

    /// The three most probable modes of a prediction block at (`x`, `y`) in
    /// the coding unit at (`cu_x`, `cu_y`).
    fn candidate_modes(&self, x: usize, y: usize, cu_x: usize, cu_y: usize) -> [u8; 3] {
        // Blocks of the current unit are not marked as decoded yet.
        let left = if x > cu_x || self.available(x as isize - 1, y as isize) {
            self.pic.intra_mode[self.pic.unit(x - 1, y)]
        } else {
            intra::DC
        };
        let in_ctb = y & ((1 << self.sps.ctb_log2) - 1) != 0;
        let above = if in_ctb && (y > cu_y || self.available(x as isize, y as isize - 1)) {
            self.pic.intra_mode[self.pic.unit(x, y - 1)]
        } else {
            intra::DC
        };
        if left != above {
            let third = [intra::PLANAR, intra::DC, intra::VERTICAL]
                .into_iter()
                .find(|m| *m != left && *m != above)
                .unwrap_or(intra::VERTICAL);
            [left, above, third]
        } else if left < 2 {
            [intra::PLANAR, intra::DC, intra::VERTICAL]
        } else {
            [left, 2 + (left + 29) % 32, 2 + (left - 1) % 32]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        cu: &CodingUnit,
        (x, y): (usize, usize),
        base: (usize, usize),
        log2: u32,
        depth: u32,
        index: usize,
        parent_cbf: ChromaCbf,
    ) -> Result<()> {
        let sps = self.sps;
        let forced = log2 > sps.max_tb_log2 || (cu.implied_split && depth == 0);
        let split = if !forced && log2 > sps.min_tb_log2 && depth < cu.max_transform_depth {
            self.bin(cabac::SPLIT_TRANSFORM + 5 - log2 as usize)
        } else {
            forced
        };
        let mut cbf = [[false; 2]; 2];
        let format = sps.chroma;
        if format == ChromaFormat::Yuv444 || (format != ChromaFormat::Monochrome && log2 > 2) {
            for c in 0..2 {
                if parent_cbf[c][0] || parent_cbf[c][1] {
                    cbf[c][0] = self.bin(cabac::CBF_CHROMA + depth as usize);
                    if format == ChromaFormat::Yuv422 && (!split || log2 == 3) {
                        cbf[c][1] = self.bin(cabac::CBF_CHROMA + depth as usize);
                    }
                }
            }
        } else if format != ChromaFormat::Monochrome {
            // 4x4 luma blocks share the chroma blocks of their parent.
            cbf = parent_cbf;
        }
        if split {
            let half = 1usize << (log2 - 1);
            for (i, (dx, dy)) in [(0, 0), (half, 0), (0, half), (half, half)].iter().enumerate() {
                self.transform_tree(cu, (x + dx, y + dy), (x, y), log2 - 1, depth + 1, i, cbf)?;
            }
            return Ok(());
        }
        let any_chroma = cbf.iter().flatten().any(|&f| f);
        let cbf_luma = (!cu.intra && depth == 0 && !any_chroma)
            || self.bin(cabac::CBF_LUMA + (depth == 0) as usize);
        // Index of the prediction block this transform block lies in.
        let part = cu.part(sps, x, y);
        self.transform_unit(cu, (x, y), base, log2, index, part, cbf_luma, cbf)
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(
        &mut self,
        cu: &CodingUnit,
        (x, y): (usize, usize),
        (base_x, base_y): (usize, usize),
        log2: u32,
        index: usize,
        part: usize,
        cbf_luma: bool,
        cbf: ChromaCbf,
    ) -> Result<()> {
        let any_chroma = cbf.iter().flatten().any(|&f| f);
        if self.pps.cu_qp_delta_depth.is_some() && !self.qp_delta_coded && (cbf_luma || any_chroma)
        {
            self.cu_qp_delta()?;
        }
        if self.header.cu_chroma_qp_offsets
            && any_chroma
            && !cu.bypass
            && !self.chroma_qp_offsets_coded
        {
            self.cu_chroma_qp_offset();
        }
        self.mark_transform_edges(x, y, log2, cbf_luma);
        self.block(cu, 0, x, y, log2, cu.luma_modes[part], cbf_luma, 0)?;
        Picture::fill(&mut self.pic.decoded, self.pic.stride4, x, y, 1 << log2, true);

        let format = self.sps.chroma;
        if format == ChromaFormat::Monochrome {
            return Ok(());
        }
        let (sx, sy) = format.subsampling();
        let (x, y, log2) = if format == ChromaFormat::Yuv444 {
            (x, y, log2)
        } else if log2 > 2 {
            (x, y, log2 - 1)
        } else if index == 3 {
            (base_x, base_y, 2)
        } else {
            return Ok(());
        };
        let mode = cu.chroma_modes[if format == ChromaFormat::Yuv444 { part } else { 0 }];
        let cross_component = self.pps.tools.cross_component
            && format == ChromaFormat::Yuv444
            && cbf_luma
            && cu.cross_component[part];
        for c in 0..2 {
            let luma_scale = if cross_component { self.cross_component_scale(c) } else { 0 };
            let blocks = if format == ChromaFormat::Yuv422 { 2 } else { 1 };
            for (i, &cbf) in cbf[c][..blocks].iter().enumerate() {
                self.block(cu, c + 1, x / sx, y / sy + (i << log2), log2, mode, cbf, luma_scale)?;
            }
        }
        Ok(())
    }

    fn cu_qp_delta(&mut self) -> Result<()> {
        let mut value = 0;
        while value < 5 && self.bin(cabac::CU_QP_DELTA_ABS + (value > 0) as usize) {
            value += 1;
        }
        if value == 5 {
            let mut k = 0;
            while self.cabac.bypass() {
                value += 1 << k;
                k += 1;
                if k > 7 {
                    return Err(Error::Invalid("QP delta"));
                }
            }
            value += self.cabac.bypass_bits(k) as i32;
        }
        if value != 0 && self.cabac.bypass() {
            value = -value;
        }
        let half_range = 26 + 3 * (self.sps.bit_depth_luma as i32 - 8);
        if value < -half_range || value >= half_range {
            return Err(Error::Invalid("QP delta"));
        }
        self.qp_delta = value;
        self.qp_delta_coded = true;
        self.update_qp();
        Ok(())
    }

    /// cu_chroma_qp_offset_flag and cu_chroma_qp_offset_idx
    fn cu_chroma_qp_offset(&mut self) {
        let Some(offsets) = &self.pps.tools.chroma_qp_offsets else { return };
        self.chroma_qp_offsets = [0; 2];
        if self.bin(cabac::CU_CHROMA_QP_OFFSET) {
            let mut index = 0;
            while index + 1 < offsets.list.len() && self.bin(cabac::CU_CHROMA_QP_OFFSET_IDX) {
                index += 1;
            }
            self.chroma_qp_offsets = offsets.list[index];
        }
        self.chroma_qp_offsets_coded = true;
    }

    /// cross_comp_pred(): eighths of the luma residual to add to the
    /// residual of chroma component `c`.
    fn cross_component_scale(&mut self, c: usize) -> i32 {
        let mut log2 = 0;
        while log2 < 4 && self.bin(cabac::RES_SCALE_ABS + 4 * c + log2) {
            log2 += 1;
        }
        if log2 == 0 {
            0
        } else if self.bin(cabac::RES_SCALE_SIGN + c) {
            -(1 << (log2 - 1))
        } else {
            1 << (log2 - 1)
        }
    }

    fn update_qp(&mut self) {
        let offset = 6 * (self.sps.bit_depth_luma as i32 - 8);
        self.qp =
            (self.predicted_qp + self.qp_delta + 52 + 2 * offset).rem_euclid(52 + offset) - offset;
    }

    /// QP of a component including its bit depth offset (8.6.1).
    fn component_qp(&self, c: usize) -> i32 {
        let offset = 6 * (self.sps.bit_depth(c) as i32 - 8);
        let component_offset = match c {
            0 => return self.qp + offset,
            1 => self.pps.cb_qp_offset + self.header.cb_qp_offset + self.chroma_qp_offsets[0],
            _ => self.pps.cr_qp_offset + self.header.cr_qp_offset + self.chroma_qp_offsets[1],
        };
        let index = (self.qp + component_offset).clamp(-offset, 57);
        chroma_qp(self.sps.chroma, index) + offset
    }

    /// Records the left and top edge of a transform block for deblocking
    /// (8.7.2.3). Its motion must be known already.
    fn mark_transform_edges(&mut self, x: usize, y: usize, log2: u32, coded: bool) {
        if coded {
            Picture::fill(&mut self.pic.coded, self.pic.stride4, x, y, 1 << log2, true);
        }
        if self.header.deblocking_disabled {
            return;
        }
        let units = 1usize << (log2 - 2);
        let filtered = |s: &Self, nx: usize, ny: usize| {
            let other = s.pic.ctb(nx, ny);
            other == s.ctb
                || ((s.header.loop_filter_across_slices
                    || s.pic.slice_addr[other] == s.header.slice_addr as u32)
                    && (s.pps.loop_filter_across_tiles
                        || s.layout.tile_id[other] == s.layout.tile_id[s.ctb]))
        };
        if x > 0 && x % 8 == 0 && filtered(self, x - 1, y) {
            self.mark_edge(x, y, units, true, true, coded);
        }
        if y > 0 && y % 8 == 0 && filtered(self, x, y - 1) {
            self.mark_edge(x, y, units, false, true, coded);
        }
    }

    /// Stores the boundary strength of an edge of `units` times 4 samples
    /// (8.7.2.4). `transform` tells whether transform blocks meet there and
    /// `coded` whether the one that starts there has coefficients.
    fn mark_edge(
        &mut self,
        x: usize,
        y: usize,
        units: usize,
        left: bool,
        transform: bool,
        coded: bool,
    ) {
        if self.header.deblocking_disabled {
            return;
        }
        let pic = &mut *self.pic;
        let (along, across) = if left { (pic.stride4, 1) } else { (1, pic.stride4) };
        let start = pic.unit(x, y);
        let other = if left { pic.ctb(x - 1, y) } else { pic.ctb(x, y - 1) };
        let other = &pic.slices[pic.slice_index[other] as usize];
        let edges = if left { &mut pic.edge_left } else { &mut pic.edge_top };
        for i in 0..units {
            let q = start + i * along;
            let p = q - across;
            let (motion_q, motion_p) = (&pic.motion[q], &pic.motion[p]);
            let strength = if motion_q.is_intra() || motion_p.is_intra() {
                2
            } else if transform && (coded || pic.coded[p]) {
                1
            } else {
                motion::discontinuous((motion_q, self.header), (motion_p, other)) as u8
            };
            edges[q] = edges[q].max(strength);
        }
    }

    /// Predicts one transform block and adds its residual. Coordinates are
    /// in samples of component `c`. `luma_scale` tells how much of the luma
    /// residual to add, see `cross_component_scale`.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        cu: &CodingUnit,
        c: usize,
        x: usize,
        y: usize,
        log2: u32,
        mode: u8,
        coded: bool,
        luma_scale: i32,
    ) -> Result<()> {
        let size = 1usize << log2;
        let is_luma = c == 0;
        let full_resolution = is_luma || self.sps.chroma == ChromaFormat::Yuv444;
        let bit_depth = self.sps.bit_depth(c);

        let stride = self.pic.planes[c].width;
        let start = y * stride + x;
        let areas = if is_luma { cu.areas[cu.part(self.sps, x, y)] } else { None };
        if let (Some(areas), Some(views)) = (areas, self.views) {
            self.predict_areas(views, &areas, x, y, log2)?;
        } else if cu.intra {
            let mut neighbours = [0u16; intra::MAX_NEIGHBOURS];
            self.gather_neighbours(c, x, y, size, &mut neighbours);
            let info = BlockInfo {
                log2_size: log2,
                mode,
                bit_depth,
                is_luma,
                smoothing: full_resolution && !self.sps.tools.intra_smoothing_disabled,
                strong_smoothing: self.sps.strong_intra_smoothing,
                edge_filter: !(self.sps.tools.implicit_rdpcm && cu.bypass),
            };
            intra::predict(&info, &mut neighbours, &mut self.pic.planes[c].data[start..], stride);
        }
        if coded {
            self.residual(cu, c, log2, mode)?;
        } else if luma_scale == 0 {
            return Ok(());
        }
        let coeffs = &mut self.coeffs[..size * size];
        if luma_scale != 0 {
            let depths = (self.sps.bit_depth_luma, bit_depth);
            for (d, &luma) in coeffs.iter_mut().zip(&self.luma_residual) {
                let luma = (luma as i64) << depths.1 >> depths.0;
                *d += ((luma_scale as i64 * luma) >> 3) as i32;
            }
        }
        if is_luma && self.pps.tools.cross_component {
            self.luma_residual.clear();
            self.luma_residual.extend_from_slice(coeffs);
        }
        let max = (1i32 << bit_depth) - 1;
        let data = &mut self.pic.planes[c].data[start..];
        if bit_depth > 12 || !simd::add_residual(data, stride, coeffs, size, max as i16) {
            for (row, residual) in coeffs.chunks_exact(size).enumerate() {
                for (d, &r) in data[row * stride..][..size].iter_mut().zip(residual) {
                    *d = (*d as i32 + r).clamp(0, max) as u16;
                }
            }
        }
        coeffs.fill(0);
        Ok(())
    }

    /// Reads the coefficients of a block and leaves its residual in `coeffs`.
    fn residual(&mut self, cu: &CodingUnit, c: usize, log2: u32, mode: u8) -> Result<()> {
        let is_luma = c == 0;
        let full_resolution = is_luma || self.sps.chroma == ChromaFormat::Yuv444;
        let bit_depth = self.sps.bit_depth(c);
        let precision = Precision::new(bit_depth, self.sps.coefficient_bits(c));
        let matrix = if cu.intra { c } else { c + 3 };
        let scaling = self
            .sps
            .scaling
            .as_ref()
            .map(|list| self.pps.scaling.as_ref().unwrap_or(list).factors(log2, matrix));
        let params = ResidualParams {
            log2_size: log2,
            is_luma,
            scan: if cu.intra { residual::scan_index(log2, full_resolution, mode) } else { 0 },
            sign_data_hiding: self.pps.sign_data_hiding,
            transform_skip_log2: self
                .pps
                .transform_skip
                .then_some(self.pps.tools.transform_skip_log2),
            intra_mode: cu.intra.then_some(mode),
            tools: self.sps.tools,
            bypass: cu.bypass,
            qp: self.component_qp(c),
            bit_depth,
            precision,
            scaling,
        };
        let coeffs = &mut self.coeffs[..1 << (2 * log2)];
        let result = residual::decode(&mut self.cabac, &mut self.ctx, &params, coeffs)?;
        if cu.bypass || result.transform_skip {
            if self.sps.tools.transform_skip_rotation && cu.intra && log2 == 2 {
                coeffs.reverse();
            }
            if !cu.bypass {
                transform::transform_skip(coeffs, log2, precision);
            }
            if let Some(direction) = result.differences {
                transform::accumulate(coeffs, 1 << log2, direction);
            }
        } else if cu.intra && is_luma && log2 == 2 {
            transform::inverse_dst(coeffs, precision);
        } else {
            transform::inverse_dct(coeffs, log2, precision, result.columns, result.rows);
        }
        Ok(())
    }

    /// Whether intra prediction can use the block that contains a luma sample.
    fn usable_for_intra(&self, x: isize, y: isize) -> bool {
        let inter = |s: &Self| !s.pic.motion[s.pic.unit(x as usize, y as usize)].is_intra();
        self.available(x, y) && !(self.pps.constrained_intra_pred && inter(self))
    }

    /// The row of samples above another one, as it was before the filters.
    fn row_above(&self, c: usize, y: usize) -> &[u16] {
        let sy = if c == 0 { 1 } else { self.sps.chroma.subsampling().1 };
        let plane = &self.pic.planes[c];
        let ctb_row = (y * sy) >> self.sps.ctb_log2;
        if y == 0 {
            &[]
        } else if y * sy == ctb_row << self.sps.ctb_log2 && self.pic.filtered_rows == ctb_row {
            &self.pic.unfiltered[c][..]
        } else {
            &plane.data[(y - 1) * plane.width..][..plane.width]
        }
    }

    /// Collects the neighbouring samples of a block in the order that
    /// `intra::predict` expects and substitutes missing ones (8.4.4.2.2).
    fn gather_neighbours(
        &self,
        c: usize,
        x: usize,
        y: usize,
        size: usize,
        out: &mut [u16; intra::MAX_NEIGHBOURS],
    ) {
        let usable = |x: isize, y: isize| self.usable_for_intra(x, y);
        let (sx, sy) = if c == 0 { (1, 1) } else { self.sps.chroma.subsampling() };
        let plane = &self.pic.planes[c];
        let (data, stride) = (&plane.data[..], plane.width);
        let above = self.row_above(c, y);
        let corner = 2 * size;
        let end = 4 * size + 1;
        // Samples of this component that one 4x4 luma unit covers.
        let (step_x, step_y) = (4 / sx, 4 / sy);
        let (lx, ly) = ((x * sx) as isize, (y * sy) as isize);

        // Number of leading samples that still lack a value.
        let mut missing = 0;
        // Whether any value has been found yet.
        let mut found = false;
        let mut supply = |out: &mut [u16], from: usize, to: usize, available: bool| {
            if available {
                if !found {
                    let first = out[from];
                    out[..missing].fill(first);
                    found = true;
                }
            } else if found {
                let last = out[from - 1];
                out[from..to].fill(last);
            } else {
                missing = to;
            }
        };

        for unit in (0..corner / step_y).rev() {
            let top = unit * step_y;
            let available = usable(lx - 1, ly + (top * sy) as isize);
            let (from, to) = (corner - top - step_y, corner - top);
            if available {
                for (i, d) in out[from..to].iter_mut().enumerate() {
                    *d = data[(y + top + step_y - 1 - i) * stride + x - 1];
                }
            }
            supply(out, from, to, available);
        }
        let available = usable(lx - 1, ly - 1);
        if available {
            out[corner] = above[x - 1];
        }
        supply(out, corner, corner + 1, available);
        for unit in 0..corner / step_x {
            let left = unit * step_x;
            let available = usable(lx + (left * sx) as isize, ly - 1);
            let (from, to) = (corner + 1 + left, corner + 1 + left + step_x);
            if available {
                out[from..to].copy_from_slice(&above[x + left..][..step_x]);
            }
            supply(out, from, to, available);
        }
        if !found {
            out[..end].fill(1 << (self.sps.bit_depth(c) - 1));
        }
    }
}
