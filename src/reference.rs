//! Finished pictures, which others refer to and which are output.
//!
//! They become available in bands from top to bottom, so that several
//! threads can decode pictures that refer to each other at the same time.

use crate::motion::{Motion, Mv};
use crate::params::Sps;
use crate::picture::{Partition, Picture};
use crate::sei::PictureInfo;
use crate::slice::RefInfo;
use crate::{Eye, Frame, HashCheck, Hdr, Layer, LayerKind, Plane};
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

/// Motion of a block of 16x16 luma samples, as later pictures need it.
#[derive(Clone, Copy, Default)]
pub(crate) struct StoredMotion {
    /// Vector and reference picture for each list that is used.
    pub lists: [Option<(Mv, RefInfo)>; 2],
}

/// Samples of finished pictures take one byte if that is enough, because
/// much of the time goes into reading them from memory.
pub(crate) enum Samples {
    Bytes(Vec<u8>),
    Words(Vec<u16>),
}

impl Default for Samples {
    fn default() -> Samples {
        Samples::Words(Vec::new())
    }
}

impl Samples {
    pub fn with_capacity(bit_depth: u32, count: usize) -> Samples {
        if bit_depth == 8 {
            Samples::Bytes(Vec::with_capacity(count))
        } else {
            Samples::Words(Vec::with_capacity(count))
        }
    }

    pub fn push(&mut self, samples: &[u16]) {
        match self {
            Samples::Bytes(bytes) => bytes.extend(samples.iter().map(|&v| v as u8)),
            Samples::Words(words) => words.extend_from_slice(samples),
        }
    }

    pub fn get(&self, index: usize) -> u16 {
        match self {
            Samples::Bytes(bytes) => bytes[index] as u16,
            Samples::Words(words) => words[index],
        }
    }

    /// Appends some of the samples to a vector.
    pub fn copy_to(&self, range: Range<usize>, out: &mut Vec<u16>) {
        match self {
            Samples::Bytes(bytes) => out.extend(bytes[range].iter().map(|&v| v as u16)),
            Samples::Words(words) => out.extend_from_slice(&words[range]),
        }
    }
}

/// A horizontal part of a finished picture.
#[derive(Default)]
pub(crate) struct Band {
    /// Rows of the planes, without gaps.
    pub planes: [Samples; 3],
    pub motion: Vec<StoredMotion>,
    /// Only in detailed pictures, for blocks of 8x8 luma samples.
    pub details: Vec<Detail>,
}

/// More about a block for other views and components in 3D-HEVC. The motion
/// comes first in the block, while [`StoredMotion`] is only kept for every
/// fourth one.
#[derive(Clone, Copy, Default)]
pub(crate) struct Detail {
    pub motion: StoredMotion,
    /// Size of the coding unit.
    pub cu_log2: u8,
    pub partition: Partition,
}

/// What is known about a picture once all of it is there.
struct End {
    damaged: Option<u64>,
    hash: HashCheck,
}

/// A picture of a higher layer that is shown together with another one.
pub(crate) struct Companion {
    /// nuh_layer_id
    pub layer: u8,
    pub kind: LayerKind,
    /// ViewId
    pub view: u32,
    pub picture: Arc<RefPicture>,
}

pub(crate) struct RefPicture {
    pub sps: Arc<Sps>,
    pub poc: i32,
    /// nuh_layer_id
    pub layer: u8,
    pub temporal_id: u8,
    /// ViewIdx, only in 3D-HEVC streams.
    pub view: u8,
    /// The picture belongs to a 3D-HEVC stream, where others refer to more
    /// details of it.
    pub detailed: bool,
    /// Attached by the caller of the decoder.
    pub timestamp: Option<i64>,
    /// Whether decoding can start here.
    pub key: bool,
    pub hdr: Hdr,
    pub info: PictureInfo,
    pub eye: OnceLock<Eye>,
    companions: Mutex<Vec<Companion>>,
    /// Dolby Vision metadata, which come behind the picture.
    pub dolby_vision: OnceLock<Vec<u8>>,
    /// Height of a band in luma samples, as a power of two.
    pub band_log2: u32,
    bands: Vec<OnceLock<Band>>,
    end: OnceLock<End>,
    /// For threads that wait for a band or the end.
    lock: Mutex<()>,
    changed: Condvar,
}

impl RefPicture {
    /// Creates a picture without any bands.
    pub fn new(sps: &Arc<Sps>, poc: i32) -> RefPicture {
        // Small coding tree blocks would make bands so low that most blocks
        // refer to several of them.
        let band_log2 = sps.ctb_log2.max(6);
        let count = sps.height.div_ceil(1 << band_log2);
        RefPicture {
            sps: sps.clone(),
            poc,
            layer: 0,
            temporal_id: 0,
            view: 0,
            detailed: false,
            timestamp: None,
            key: false,
            hdr: Hdr::default(),
            info: PictureInfo::default(),
            eye: OnceLock::new(),
            companions: Mutex::new(Vec::new()),
            dolby_vision: OnceLock::new(),
            band_log2,
            bands: (0..count).map(|_| OnceLock::new()).collect(),
            end: OnceLock::new(),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// A grey picture that stands in for a missing reference (8.3.3).
    pub fn grey(sps: &Arc<Sps>, poc: i32) -> RefPicture {
        let picture = RefPicture::new(sps, poc);
        picture.fill_up();
        picture.finish(None, HashCheck::None);
        picture
    }

    /// Makes all bands that are missing grey.
    pub fn fill_up(&self) {
        let sps = &*self.sps;
        for (index, cell) in self.bands.iter().enumerate() {
            if cell.get().is_some() {
                continue;
            }
            let mut band = Band::default();
            for (c, plane) in band.planes[..sps.chroma.planes()].iter_mut().enumerate() {
                let samples = self.plane_width(c) * self.band_rows(c, index).len();
                *plane = Samples::with_capacity(sps.bit_depth(c), samples);
                plane.push(&vec![1 << (sps.bit_depth(c) - 1); samples]);
            }
            let rows = self.band_rows(0, index).len().div_ceil(16);
            band.motion = vec![StoredMotion::default(); sps.width.div_ceil(16) * rows];
            if self.detailed {
                let rows = self.band_rows(0, index).len() / 8;
                let detail = Detail { cu_log2: sps.ctb_log2 as u8, ..Detail::default() };
                band.details = vec![detail; sps.width / 8 * rows];
            }
            self.publish(index, band);
        }
    }

    pub fn plane_width(&self, c: usize) -> usize {
        let sx = if c == 0 { 1 } else { self.sps.chroma.subsampling().0 };
        self.sps.width / sx
    }

    pub fn plane_height(&self, c: usize) -> usize {
        let sy = if c == 0 { 1 } else { self.sps.chroma.subsampling().1 };
        self.sps.height / sy
    }

    /// Height of all bands of a plane except for the last one, as a power of two.
    pub fn band_height_log2(&self, c: usize) -> u32 {
        let sy = if c == 0 { 1 } else { self.sps.chroma.subsampling().1 };
        self.band_log2 - (sy as u32 - 1)
    }

    /// Rows of a plane that a band consists of.
    pub fn band_rows(&self, c: usize, index: usize) -> Range<usize> {
        let log2 = self.band_height_log2(c);
        index << log2..((index + 1) << log2).min(self.plane_height(c))
    }

    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    pub fn publish(&self, index: usize, band: Band) {
        let _ = self.bands[index].set(band);
        self.notify();
    }

    /// Declares the picture finished, after its last band.
    pub fn finish(&self, damaged: Option<u64>, hash: HashCheck) {
        let _ = self.end.set(End { damaged, hash });
        self.notify();
    }

    pub fn is_finished(&self) -> bool {
        self.end.get().is_some()
    }

    pub fn add_companion(&self, companion: Companion) {
        self.companions.lock().unwrap_or_else(PoisonError::into_inner).push(companion);
    }

    /// Whether everything is finished that is shown together with it.
    pub fn is_ready(&self) -> bool {
        let companions = self.companions.lock().unwrap_or_else(PoisonError::into_inner);
        self.is_finished() && companions.iter().all(|c| c.picture.is_finished())
    }

    fn notify(&self) {
        // Whoever has found nothing under the lock is waiting by now.
        drop(self.lock.lock().unwrap_or_else(PoisonError::into_inner));
        self.changed.notify_all();
    }

    fn wait_for<'a, T>(&self, cell: &'a OnceLock<T>) -> &'a T {
        if let Some(value) = cell.get() {
            return value;
        }
        let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(value) = cell.get() {
                return value;
            }
            guard = self.changed.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Returns a band and waits for it if need be.
    #[inline]
    pub fn band(&self, index: usize) -> &Band {
        self.wait_for(&self.bands[index])
    }

    /// Number in decoding order of the latest picture whose loss or damage
    /// has an effect on this one. Waits for the end of the picture.
    pub fn damaged(&self) -> Option<u64> {
        self.wait_for(&self.end).damaged
    }

    pub fn wait(&self) {
        self.wait_for(&self.end);
    }

    /// Motion of the block that contains a luma sample.
    pub fn motion(&self, x: usize, y: usize) -> &StoredMotion {
        let band = self.band(y >> self.band_log2);
        let row = (y & ((1 << self.band_log2) - 1)) >> 4;
        &band.motion[row * self.sps.width.div_ceil(16) + (x >> 4)]
    }

    /// More about the block that contains a luma sample. Only for detailed
    /// pictures.
    pub fn detail(&self, x: usize, y: usize) -> Detail {
        let band = self.band(y >> self.band_log2);
        let row = (y & ((1 << self.band_log2) - 1)) >> 3;
        let index = row * (self.sps.width / 8) + (x >> 3);
        // Pictures that stand in for missing ones have none.
        band.details.get(index).copied().unwrap_or_default()
    }

    /// Luma sample at a position or, outside of the picture, the nearest one.
    pub fn nearest_luma(&self, x: isize, y: isize) -> u16 {
        let x = x.clamp(0, self.sps.width as isize - 1) as usize;
        let y = y.clamp(0, self.sps.height as isize - 1) as usize;
        let row = y & ((1 << self.band_log2) - 1);
        self.band(y >> self.band_log2).planes[0].get(row * self.sps.width + x)
    }

    /// Appends a part of a row of a plane to a vector.
    pub fn copy_row(&self, c: usize, y: usize, columns: Range<usize>, out: &mut Vec<u16>) {
        let log2 = self.band_height_log2(c);
        let start = (y & ((1 << log2) - 1)) * self.plane_width(c);
        let range = start + columns.start..start + columns.end;
        self.band(y >> log2).planes[c].copy_to(range, out);
    }

    /// Whether pictures with this SPS can refer to this one.
    pub fn matches(&self, sps: &Sps) -> bool {
        let own = &*self.sps;
        let depths = |sps: &Sps| {
            // Without colours, the bit depth for them has no meaning.
            let chroma = (sps.chroma.planes() > 1).then_some(sps.bit_depth_chroma);
            (sps.bit_depth_luma, chroma)
        };
        (own.width, own.height, own.chroma, depths(own))
            == (sps.width, sps.height, sps.chroma, depths(sps))
    }

    /// Copies the visible part. Waits for the end of the picture. Pictures of
    /// higher layers are handed out only once.
    pub fn to_frame(&self) -> Frame {
        let end = self.wait_for(&self.end);
        let companions =
            std::mem::take(&mut *self.companions.lock().unwrap_or_else(PoisonError::into_inner));
        let layers = companions.into_iter().map(|c| Layer {
            id: c.layer,
            kind: c.kind,
            view: c.view,
            frame: c.picture.to_frame(),
        });
        let sps = &*self.sps;
        let [left, right, top, bottom] = sps.window;
        let width = sps.width - left - right;
        let height = sps.height - top - bottom;
        let planes = (0..sps.chroma.planes()).map(|c| {
            let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
            let (width, height) = (width / sx, height / sy);
            let mut data = Vec::with_capacity(width * height);
            for y in top / sy..top / sy + height {
                self.copy_row(c, y, left / sx..left / sx + width, &mut data);
            }
            Plane { width, height, data }
        });
        Frame {
            width,
            height,
            chroma: sps.chroma,
            bit_depth_luma: sps.bit_depth_luma,
            bit_depth_chroma: sps.bit_depth_chroma,
            planes: planes.collect(),
            poc: self.poc,
            timestamp: self.timestamp,
            key: self.key,
            damaged: end.damaged.is_some(),
            hash: end.hash,
            color: sps.vui.color,
            hdr: self.hdr,
            hdr10_plus: self.info.hdr10_plus.clone(),
            dolby_vision: self.dolby_vision.get().cloned(),
            captions: self.info.captions.clone(),
            chroma_location: sps.vui.chroma_loc,
            pixel_aspect: sps.vui.pixel_aspect,
            scan: self.info.scan(&sps.vui),
            eye: self.eye.get().copied(),
            layer: self.layer,
            layers: layers.collect(),
        }
    }
}

/// Motion of the rows of 16x16 blocks that start in the given luma rows.
pub(crate) fn stored_motion(pic: &Picture, rows: Range<usize>) -> Vec<StoredMotion> {
    let width = pic.stride4 * 4;
    let positions = rows.step_by(16).flat_map(|y| (0..width).step_by(16).map(move |x| (x, y)));
    positions.map(|(x, y)| motion_at(pic, x, y)).collect()
}

fn motion_at(pic: &Picture, x: usize, y: usize) -> StoredMotion {
    let motion: &Motion = &pic.motion[pic.unit(x, y)];
    let list = |l: usize| {
        let reference = || pic.slice_at(x, y).refs[l][motion.ref_idx[l] as usize];
        motion.uses(l).then(|| (motion.mv[l], reference()))
    };
    StoredMotion { lists: [list(0), list(1)] }
}

/// Details of the rows of 8x8 blocks that start in the given luma rows.
pub(crate) fn details(pic: &Picture, partitions: &[Partition], rows: Range<usize>) -> Vec<Detail> {
    let width = pic.stride4 * 4;
    let positions = rows.step_by(8).flat_map(|y| (0..width).step_by(8).map(move |x| (x, y)));
    let detail = positions.map(|(x, y)| {
        let unit = pic.unit(x, y);
        Detail {
            motion: motion_at(pic, x, y),
            cu_log2: (pic.ctb_log2 - pic.cu_depth[unit] as u32) as u8,
            partition: partitions[unit],
        }
    });
    detail.collect()
}
