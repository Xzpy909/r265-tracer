//! The picture being decoded: samples plus the block data that later stages
//! (prediction, deblocking, SAO) look up.

use crate::cabac::Contexts;
use crate::hash::PictureHash;
use crate::motion::Motion;
use crate::params::{CtbLayout, Sps};
use crate::slice::SliceHeader;
use crate::{HashCheck, Hdr, Plane};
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

/// Per-block data uses units of 4x4 luma samples throughout.
pub(crate) struct Picture {
    pub sps: Arc<Sps>,
    pub poc: i32,
    /// Attached by the caller of the decoder.
    pub timestamp: Option<i64>,
    /// Whether decoding can start here.
    pub key: bool,
    pub hdr: Hdr,
    /// If the picture is not as the encoder intended: number in decoding
    /// order of the latest picture whose loss or damage has an effect on it.
    pub damaged: Option<u64>,
    pub hash: HashCheck,
    /// Hash from the stream, until it has been compared.
    pub hash_expected: Option<PictureHash>,
    pub planes: Vec<Plane>,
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
    pub fn new(sps: &Arc<Sps>, poc: i32) -> Picture {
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
            timestamp: None,
            key: false,
            hdr: Hdr::default(),
            damaged: None,
            hash: HashCheck::None,
            hash_expected: None,
            planes,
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
            slice_addr: vec![NOT_DECODED; ctbs],
            slice_index: vec![0; ctbs],
            slices: Vec::new(),
            wavefront_contexts: None,
            sao: vec![[Sao::default(); 3]; ctbs],
        }
    }

    /// A grey picture that stands in for a missing reference (8.3.3).
    pub fn grey(sps: &Arc<Sps>, poc: i32) -> Picture {
        let mut picture = Picture::new(sps, poc);
        for (c, plane) in picture.planes.iter_mut().enumerate() {
            plane.data.fill(1 << (sps.bit_depth(c) - 1));
        }
        picture.release_block_data();
        picture
    }

    /// Frees what is not needed once the picture is only a reference.
    pub fn release_block_data(&mut self) {
        self.decoded = Vec::new();
        self.intra_mode = Vec::new();
        self.skipped = Vec::new();
        self.coded = Vec::new();
        self.cu_depth = Vec::new();
        self.qp = Vec::new();
        self.keep = Vec::new();
        self.edge_left = Vec::new();
        self.edge_top = Vec::new();
        self.slice_addr = Vec::new();
        self.sao = Vec::new();
        self.wavefront_contexts = None;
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

    /// Whether pictures with this SPS can refer to this one.
    pub fn matches(&self, sps: &Sps) -> bool {
        let own = &*self.sps;
        (own.width, own.height, own.chroma, own.bit_depth_luma, own.bit_depth_chroma)
            == (sps.width, sps.height, sps.chroma, sps.bit_depth_luma, sps.bit_depth_chroma)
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
