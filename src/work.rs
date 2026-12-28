//! Decoding of one picture after its headers, and the threads for that.

use crate::ctu::{Carry, SliceDecoder};
use crate::error::{Error, Result};
use crate::hash::PictureHash;
use crate::params::{CtbLayout, Pps, Sps};
use crate::picture::{Picture, NOT_DECODED};
use crate::reference::{details, stored_motion, Band, RefPicture, Samples};
use crate::slice::SliceHeader;
use crate::views::ViewRefs;
use crate::{deblock, sao, HashCheck};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};

/// Reference picture lists of a slice.
pub(crate) type RefLists = [Vec<Arc<RefPicture>>; 2];

/// A slice segment that waits for a thread.
pub(crate) struct Slice {
    pub header: SliceHeader,
    pub refs: Arc<RefLists>,
    /// Only in 3D-HEVC streams.
    pub views: Option<Arc<ViewRefs>>,
    /// The unescaped NAL unit without its header.
    pub data: Vec<u8>,
}

/// Turns decoded coding tree blocks into bands of the finished picture.
///
/// The filters of a row also change samples in the row above, so finished rows
/// follow the decoding at a distance.
pub(crate) struct Finisher {
    target: Arc<RefPicture>,
    /// Nearest reference picture, for parts that are missing.
    substitute: Option<Arc<RefPicture>>,
    /// Rows of coding tree blocks that have been put into bands.
    finished: usize,
    band: Band,
    /// Samples of the current row on the way into the band.
    row: Vec<u16>,
}

impl Finisher {
    /// Goes on as far as possible after a coding tree block. With `all`, no
    /// more of them will come.
    fn advance(&mut self, pic: &mut Picture, sps: &Sps, pps: &Pps, layout: &CtbLayout, all: bool) {
        let width = pic.width_in_ctbs;
        let height = pic.slice_addr.len() / width;
        let is_complete = |pic: &Picture, row: usize| {
            !pic.slice_addr[row * width..][..width].contains(&NOT_DECODED)
        };
        while pic.filtered_rows < height && (all || is_complete(pic, pic.filtered_rows)) {
            deblock::filter_row(pic, sps, pps);
        }
        let ready = if pic.filtered_rows == height { height } else { pic.filtered_rows.max(1) - 1 };
        while self.finished < ready {
            self.finish_row(pic, sps, pps, layout, height);
        }
    }

    fn finish_row(
        &mut self,
        pic: &Picture,
        sps: &Sps,
        pps: &Pps,
        layout: &CtbLayout,
        height: usize,
    ) {
        let row = self.finished;
        self.finished += 1;
        let target = &*self.target;
        let rows_per_band = 1 << (target.band_log2 - sps.ctb_log2);
        let index = row / rows_per_band;
        for c in 0..pic.planes.len() {
            let plane = &mut self.band.planes[c];
            if row % rows_per_band == 0 {
                let samples = target.band_rows(c, index).len() * target.plane_width(c);
                *plane = Samples::with_capacity(sps.bit_depth(c), samples);
            }
            sao::filter_row(pic, sps, pps, layout, c, row, &mut self.row);
            conceal(pic, self.substitute.as_deref(), c, row, &mut self.row);
            plane.push(&self.row);
        }
        if (row + 1) % rows_per_band == 0 || row + 1 == height {
            let mut band = std::mem::take(&mut self.band);
            band.motion = stored_motion(pic, target.band_rows(0, index));
            if let Some(views) = &pic.views {
                band.details = details(pic, &views.partitions, target.band_rows(0, index));
            }
            target.publish(index, band);
        }
    }
}

/// Fills the coding tree blocks of a row that no slice covered with those of
/// another picture, or with grey.
fn conceal(pic: &Picture, substitute: Option<&RefPicture>, c: usize, row: usize, out: &mut [u16]) {
    let stride = pic.planes[c].width;
    let (sx, sy) = if c == 0 { (1, 1) } else { pic.sps.chroma.subsampling() };
    let size = 1usize << pic.ctb_log2;
    let (width, top) = (size / sx, row * size / sy);
    let addresses = &pic.slice_addr[row * pic.width_in_ctbs..][..pic.width_in_ctbs];
    let mut samples = Vec::new();
    for (column, _) in addresses.iter().enumerate().filter(|(_, &a)| a == NOT_DECODED) {
        let columns = column * width..((column + 1) * width).min(stride);
        for (y, line) in (top..).zip(out.chunks_exact_mut(stride)) {
            let line = &mut line[columns.clone()];
            match substitute {
                Some(other) => {
                    samples.clear();
                    other.copy_row(c, y, columns.clone(), &mut samples);
                    line.copy_from_slice(&samples);
                }
                None => line.fill(1 << (pic.sps.bit_depth(c) - 1)),
            }
        }
    }
}

/// A picture in the making.
pub(crate) struct Work {
    /// Position in decoding order.
    number: u64,
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    layout: CtbLayout,
    picture: Picture,
    carry: Option<Carry>,
    finisher: Finisher,
}

/// What is known about the state of a picture apart from its slices.
pub(crate) struct Condition {
    /// Something is wrong with the picture itself.
    pub damaged: bool,
    /// All reference pictures.
    pub references: Vec<Arc<RefPicture>>,
    /// Number of the latest picture that is missing among them.
    pub lost: Option<u64>,
    /// What happened before this picture does not matter any more.
    pub start: Option<u64>,
    /// Hash from the stream to compare with.
    pub hash: Option<PictureHash>,
}

impl Work {
    pub fn new(
        number: u64,
        sps: Arc<Sps>,
        pps: Arc<Pps>,
        layout: CtbLayout,
        target: Arc<RefPicture>,
        substitute: Option<Arc<RefPicture>>,
    ) -> Work {
        let picture = Picture::new(&sps, target.poc, target.detailed);
        let finisher =
            Finisher { target, substitute, finished: 0, band: Band::default(), row: Vec::new() };
        Work { number, sps, pps, layout, picture, carry: None, finisher }
    }

    /// Decodes a slice, but gives up as soon as `cancelled` is set.
    pub fn decode_slice(&mut self, slice: Slice, cancelled: &AtomicBool) -> Result<()> {
        let Slice { header, refs, views, data } = slice;
        if !header.dependent {
            // If this slice fails, dependent ones must not continue the last.
            self.carry = None;
        }
        self.picture.slices.push(header.clone());
        let Work { sps, pps, layout, picture, finisher, .. } = self;
        let mut row_done = |pic: &mut Picture| {
            finisher.advance(pic, sps, pps, layout, false);
            if cancelled.load(Ordering::Relaxed) {
                return Err(Error::Invalid("cancelled"));
            }
            Ok(())
        };
        let carry = SliceDecoder::decode(
            sps,
            pps,
            layout,
            &header,
            &refs,
            views.as_deref(),
            picture,
            &data,
            self.carry.take(),
            &mut row_done,
        )?;
        self.carry = Some(carry);
        Ok(())
    }

    /// Completes the picture after its last slice.
    pub fn finish(mut self, condition: Condition) {
        let Work { number, sps, pps, layout, picture, finisher, .. } = &mut self;
        finisher.advance(picture, sps, pps, layout, true);
        let target = &finisher.target;
        let Condition { damaged, references, lost, start, hash } = condition;
        let damaged = if damaged || picture.slice_addr.contains(&NOT_DECODED) {
            Some(*number)
        } else {
            let inherited = references.iter().filter_map(|r| r.damaged());
            let latest = inherited.chain(lost).max();
            latest.filter(|&number| start.map_or(true, |start| number >= start))
        };
        let hash = match hash {
            None => HashCheck::None,
            Some(hash) if hash.matches(target) => HashCheck::Match,
            Some(_) => HashCheck::Mismatch,
        };
        target.finish(damaged, hash);
    }
}

impl Drop for Work {
    /// Makes sure that nobody waits forever for a picture that has been
    /// given up.
    fn drop(&mut self) {
        let target = &self.finisher.target;
        if !target.is_finished() && Arc::strong_count(target) > 1 {
            target.fill_up();
            target.finish(Some(self.number), HashCheck::None);
        }
    }
}

pub(crate) type Job = Box<dyn FnOnce() + Send>;

/// Threads that decode one picture each.
pub(crate) struct Pool {
    jobs: Sender<Job>,
    /// Pictures that have been handed over, in decoding order.
    pending: VecDeque<Arc<RefPicture>>,
    /// Largest number of them.
    limit: usize,
    /// Set if nobody wants the pictures any more that are pending now.
    cancelled: Arc<AtomicBool>,
}

impl Pool {
    /// Starts threads. They end when the pool is dropped and they have
    /// nothing left to do.
    pub fn new(threads: usize) -> Pool {
        let (jobs, receiver) = channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        for _ in 0..threads {
            let receiver = receiver.clone();
            let work = move || {
                // A panic would be a bug in the decoder. The picture then
                // counts as damaged, and the thread goes on.
                while let Some(job) = next_job(&receiver) {
                    let _ = catch_unwind(AssertUnwindSafe(job));
                }
            };
            // Fewer threads are fine. Without any, `run` does the work.
            let _ = std::thread::Builder::new().name("r265-tracer".into()).spawn(work);
        }
        // Two pictures in reserve keep the threads busy.
        let cancelled = Arc::new(AtomicBool::new(false));
        Pool { jobs, pending: VecDeque::new(), limit: threads + 2, cancelled }
    }

    /// Stops the work on all pictures so far. They remain incomplete.
    pub fn cancel(&mut self) {
        let next = Arc::new(AtomicBool::new(false));
        std::mem::replace(&mut self.cancelled, next).store(true, Ordering::Relaxed);
    }

    /// Tells whether pictures that are handed over now have been cancelled.
    pub fn cancelled(&self) -> Arc<AtomicBool> {
        self.cancelled.clone()
    }

    /// Has a picture decoded. Waits if too many are pending.
    ///
    /// Jobs only wait for pictures of earlier ones, which have been started
    /// by then, so there is always one that can go on.
    pub fn run(&mut self, picture: Arc<RefPicture>, job: Job) {
        self.pending.retain(|p| !p.is_finished());
        while self.pending.len() >= self.limit {
            if let Some(oldest) = self.pending.pop_front() {
                oldest.wait();
            }
        }
        self.pending.push_back(picture);
        if let Err(job) = self.jobs.send(job) {
            job.0();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn next_job(receiver: &Mutex<Receiver<Job>>) -> Option<Job> {
    receiver.lock().unwrap_or_else(PoisonError::into_inner).recv().ok()
}
