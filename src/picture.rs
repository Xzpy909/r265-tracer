//! The picture being decoded: samples plus the block data that later stages
//! (prediction, deblocking, SAO) look up.

use crate::cabac::Contexts;
use crate::motion::{Motion, Mv};
use crate::params::{CtbLayout, Sps};
use crate::slice::SliceHeader;
use crate::Plane;
use std::sync::Arc;

pub(crate) const NOT_DECODED: u32 = u32::MAX;

/// SAO parameters of one CTB and component.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SaoMode {
    #[default]
    Off,
    /// Offsets for four consecutive bands from the given one.
    Band(u8),
    /// Edge offset class: 0 horizontal, 1 vertical, 2 falling and 3 rising diagonal.
    Edge(u8),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Sao {
    pub mode: SaoMode,
    pub offsets: [i16; 4],
}

/// How a coding unit is divided into prediction blocks (PartMode).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Partition {
    #[default]
    Whole,
    /// Top and bottom; the first block has this many quarters of the height.
    Rows(usize),
    /// Left and right; the first block has this many quarters of the width.
    Columns(usize),
    Quarters,
}

/// More per-block data, only for 3D-HEVC.
pub(crate) struct ViewMaps {
    pub partitions: Vec<Partition>,
    /// Disparity vector of the coding unit and ViewIdx that it leads to.
    pub disparities: Vec<(Mv, u8)>,
    /// The block takes over motion from another view, so that its vector may
    /// lead away from here (IvMcFlag).
    pub inter_view: Vec<bool>,
    /// The block is predicted by view synthesis (VspMcFlag).
    pub synthesized: Vec<bool>,
    /// The residual of the unit is predicted (iv_res_pred_weight_idx).
    pub residual_predicted: Vec<bool>,
}

impl ViewMaps {
    fn new(units: usize) -> ViewMaps {
        ViewMaps {
            partitions: vec![Partition::Whole; units],
            disparities: vec![(Mv::default(), 0); units],
            inter_view: vec![false; units],
            synthesized: vec![false; units],
            residual_predicted: vec![false; units],
        }
    }
}

/// Per-block data uses units of 4x4 luma samples throughout.
pub(crate) struct Picture {
    pub sps: Arc<Sps>,
    pub poc: i32,
    pub planes: Vec<Plane>,
    /// Number of CTB rows that have gone through the deblocking filter.
    pub filtered_rows: usize,
    /// Last row of samples of the latest of them for each plane, as it was
    /// before. Intra prediction in the next CTB row needs it.
    pub unfiltered: [Vec<u16>; 3],
    pub ctb_log2: u32,
    pub width_in_ctbs: usize,
    /// Width in 4x4 units.
    pub stride4: usize,
    pub height4: usize,

    pub decoded: Vec<bool>,
    pub intra_mode: Vec<u8>,
    /// Motion of inter blocks; intra blocks have no references.
    pub motion: Vec<Motion>,
    pub skipped: Vec<bool>,
    /// Whether the luma transform block has nonzero coefficients.
    pub coded: Vec<bool>,
    pub cu_depth: Vec<u8>,
    pub qp: Vec<i8>,
    /// Samples that deblocking and SAO must leave alone (lossless or PCM).
    pub keep: Vec<bool>,
    pub any_keep: bool,
    /// Boundary strength for deblocking the left / top edge of each unit.
    pub edge_left: Vec<u8>,
    pub edge_top: Vec<u8>,
    pub views: Option<Box<ViewMaps>>,

    /// Address of the slice each CTB belongs to, or `NOT_DECODED`.
    pub slice_addr: Vec<u32>,
    /// Index into `slices` for each CTB.
    pub slice_index: Vec<u32>,
    pub slices: Vec<SliceHeader>,
    pub sao: Vec<[Sao; 3]>,
    /// Contexts after the second CTB of the latest CTB row, for wavefronts.
    pub wavefront_contexts: Option<Box<Contexts>>,
}

impl Picture {
    /// `views` is set for 3D-HEVC.
    pub fn new(sps: &Arc<Sps>, poc: i32, views: bool) -> Picture {
        let (sx, sy) = sps.chroma.subsampling();
        let planes = (0..sps.chroma.planes())
            .map(|c| {
                let (sx, sy) = if c == 0 { (1, 1) } else { (sx, sy) };
                Plane::new(sps.width / sx, sps.height / sy)
            })
            .collect();
        let (stride4, height4) = (sps.width / 4, sps.height / 4);
        let units = stride4 * height4;
        let ctbs = sps.width_in_ctbs() * sps.height_in_ctbs();
        Picture {
            sps: sps.clone(),
            poc,
            planes,
            filtered_rows: 0,
            unfiltered: Default::default(),
            ctb_log2: sps.ctb_log2,
            width_in_ctbs: sps.width_in_ctbs(),
            stride4,
            height4,
            decoded: vec![false; units],
            intra_mode: vec![crate::intra::DC; units],
            motion: vec![Motion::INTRA; units],
            skipped: vec![false; units],
            coded: vec![false; units],
            cu_depth: vec![0; units],
            qp: vec![0; units],
            keep: vec![false; units],
            any_keep: false,
            edge_left: vec![0; units],
            edge_top: vec![0; units],
            views: views.then(|| Box::new(ViewMaps::new(units))),
            slice_addr: vec![NOT_DECODED; ctbs],
            slice_index: vec![0; ctbs],
            slices: Vec::new(),
            wavefront_contexts: None,
            sao: vec![[Sao::default(); 3]; ctbs],
        }
    }

    /// Makes a CTB count as missing after an error in it, so that nothing
    /// refers to what has been decoded of it.
    pub fn discard_ctb(&mut self, ctb: usize) {
        self.slice_addr[ctb] = NOT_DECODED;
        let size = 1usize << self.ctb_log2;
        let (x, y) = (ctb % self.width_in_ctbs * size, ctb / self.width_in_ctbs * size);
        let width = size.min(self.stride4 * 4 - x);
        let height = size.min(self.height4 * 4 - y);
        let stride4 = self.stride4;
        Self::fill_rect(&mut self.decoded, stride4, x, y, width, height, false);
        Self::fill_rect(&mut self.motion, stride4, x, y, width, height, Motion::INTRA);
        Self::fill_rect(&mut self.skipped, stride4, x, y, width, height, false);
        Self::fill_rect(&mut self.coded, stride4, x, y, width, height, false);
        Self::fill_rect(&mut self.keep, stride4, x, y, width, height, false);
        Self::fill_rect(&mut self.edge_left, stride4, x, y, width, height, 0);
        Self::fill_rect(&mut self.edge_top, stride4, x, y, width, height, 0);
        self.sao[ctb] = Default::default();
    }

    /// Index of the 4x4 unit that contains a luma sample.
    #[inline]
    pub fn unit(&self, x: usize, y: usize) -> usize {
        (y >> 2) * self.stride4 + (x >> 2)
    }

    /// Raster scan address of the CTB that contains a luma sample.
    #[inline]
    pub fn ctb(&self, x: usize, y: usize) -> usize {
        (y >> self.ctb_log2) * self.width_in_ctbs + (x >> self.ctb_log2)
    }

    /// Header of the slice that contains a luma sample.
    #[inline]
    pub fn slice_at(&self, x: usize, y: usize) -> &SliceHeader {
        &self.slices[self.slice_index[self.ctb(x, y)] as usize]
    }

    /// Whether the block at (`x`, `y`) has been decoded and lies in the same
    /// slice and tile as the CTB `current` (6.4.1).
    #[inline]
    pub fn available(&self, layout: &CtbLayout, current: usize, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.stride4 * 4 || y as usize >= self.height4 * 4 {
            return false;
        }
        let (x, y) = (x as usize, y as usize);
        if !self.decoded[self.unit(x, y)] {
            return false;
        }
        let ctb = self.ctb(x, y);
        ctb == current
            || (self.slice_addr[ctb] == self.slice_addr[current]
                && layout.tile_id[ctb] == layout.tile_id[current])
    }

    /// Fills a square block of a per-unit map.
    #[inline]
    pub fn fill<T: Copy>(map: &mut [T], stride4: usize, x: usize, y: usize, size: usize, v: T) {
        Self::fill_rect(map, stride4, x, y, size, size, v);
    }

    /// Fills a rectangle of a per-unit map.
    #[inline]
    pub fn fill_rect<T: Copy>(
        map: &mut [T],
        stride4: usize,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        v: T,
    ) {
        for row in 0..height.div_ceil(4) {
            let start = ((y >> 2) + row) * stride4 + (x >> 2);
            map[start..start + width.div_ceil(4)].fill(v);
        }
    }
}
