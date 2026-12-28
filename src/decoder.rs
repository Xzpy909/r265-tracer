//! Order of events between NAL units and output: pictures, reference picture
//! sets (H.265 8.3) and the decoded picture buffer (C.5.2).

use crate::bits;
use crate::error::{Error, Result};
use crate::params::{CtbLayout, Pps, Sps};
use crate::reference::RefPicture;
use crate::sei::{self, PictureInfo};
use crate::slice::{self, RefInfo, SliceHeader, SliceType};
use crate::work::{Condition, Pool, RefLists, Slice, Work};
use crate::{hash, Frame, Hdr, Options};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const RADL_N: u8 = 6;
const RASL_N: u8 = 8;
const RASL_R: u8 = 9;
const BLA_W_LP: u8 = 16;
const IDR_W_RADL: u8 = 19;
const IDR_N_LP: u8 = 20;
const CRA: u8 = 21;

/// Largest number of threads that the decoder chooses by itself. More bring
/// little, as pictures wait for each other, but each takes memory.
const MAX_AUTO_THREADS: usize = 8;

/// How the current picture set uses a stored picture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Marking {
    Unused,
    ShortTerm,
    LongTerm,
}

/// A picture in the decoded picture buffer.
struct Stored {
    picture: Arc<RefPicture>,
    marking: Marking,
    wanted_for_output: bool,
    /// Pictures that came after it in decoding order while it was waiting.
    latency: u32,
}

/// Announcement in an SEI message that decoding can start at a picture which
/// is not a key frame, and gives the right result somewhat later.
struct RecoveryPoint {
    /// Number in decoding order and POC of the picture with the message.
    number: u64,
    poc: i32,
    /// First picture in output order that is right.
    recovered: i32,
}

/// A reference picture of the current picture.
#[derive(Clone)]
struct Reference {
    picture: Arc<RefPicture>,
    info: RefInfo,
}

/// Pictures that the current one may refer to.
#[derive(Default)]
struct ReferenceSet {
    /// In the order of the initial list: before it, after it, long-term.
    before: Vec<Reference>,
    after: Vec<Reference>,
    long_term: Vec<Reference>,
    /// See [`Condition`].
    lost: Option<u64>,
    start: Option<u64>,
}

/// What happens with the slices of the current picture.
enum State {
    /// They are decoded at once.
    Working(Box<Work>),
    /// They are kept for a thread, which begins by calling the function.
    Collecting(Box<dyn FnOnce() -> Work + Send>, Vec<Slice>),
}

struct Current {
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    picture: Arc<RefPicture>,
    state: State,
    condition: Condition,
    references: ReferenceSet,
    last_header: Option<SliceHeader>,
    /// Reference picture lists of the current slice, unless it is unusable.
    refs: Option<Arc<RefLists>>,
    output: bool,
}

/// Decodes NAL units into pictures.
///
/// Feed it with [`push_nal`](Decoder::push_nal) and take the pictures that
/// are ready with [`next_frame`](Decoder::next_frame). Call
/// [`flush`](Decoder::flush) at the end of the stream.
///
/// An error concerns one NAL unit only. It is fine to go on with the next
/// one; pictures that suffered are marked as [`Frame::damaged`].
pub struct Decoder {
    options: Options,
    sps: BTreeMap<u32, Arc<Sps>>,
    pps: BTreeMap<u32, Arc<Pps>>,
    /// Whether the VPS says that the stream has a base layer. If not, that is
    /// missing on purpose, or it is H.264 video that comes separately.
    base_layer: bool,
    current: Option<Current>,
    stored: Vec<Stored>,
    ready: VecDeque<Arc<RefPicture>>,
    /// Number of threads, and the threads if they have been started.
    threads: usize,
    pool: Option<Pool>,
    /// No more pictures will come, so it makes sense to wait for those that
    /// are being decoded.
    draining: bool,
    /// The next picture starts a new sequence: at the start of the stream
    /// and after an end of sequence NAL unit.
    sequence_start: bool,
    /// Leading pictures of the last key frame refer to pictures before it
    /// that are not there.
    skip_leading: bool,
    /// The last picture was left out on purpose.
    skipping: bool,
    /// Kind and lowest bits of the POC of the last picture that was started.
    last_started: Option<(u8, u32)>,
    /// Number of pictures started so far.
    count: u64,
    /// POC distance from a recovery point SEI message for the next picture.
    recovery_distance: Option<i32>,
    recovery_points: Vec<RecoveryPoint>,
    timestamp: Option<i64>,
    /// HDR metadata in use and those that came since the last picture.
    hdr: Hdr,
    next_hdr: Hdr,
    next_info: PictureInfo,
    /// POC of the last picture that others can count from (prevTid0Pic).
    previous_poc: i32,
}

impl Decoder {
    /// Creates a decoder.
    pub fn new(options: Options) -> Decoder {
        let cores = || std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads =
            if options.threads == 0 { cores().min(MAX_AUTO_THREADS) } else { options.threads };
        Decoder {
            options,
            sps: BTreeMap::new(),
            pps: BTreeMap::new(),
            base_layer: true,
            current: None,
            stored: Vec::new(),
            ready: VecDeque::new(),
            threads,
            pool: None,
            draining: false,
            sequence_start: true,
            skip_leading: false,
            skipping: true,
            last_started: None,
            count: 1,
            recovery_distance: None,
            recovery_points: Vec::new(),
            timestamp: None,
            hdr: Hdr::default(),
            next_hdr: Hdr::default(),
            next_info: PictureInfo::default(),
            previous_poc: 0,
        }
    }

    /// Decodes one NAL unit, given without start code or length prefix.
    ///
    /// Decoding starts at the first key frame or recovery point; slices before
    /// it are ignored. See also [`Options::start_anywhere`].
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        self.draining = false;
        let [first, second, payload @ ..] = nal else {
            return Err(Error::Truncated);
        };
        let nal_type = first >> 1 & 63;
        let layer = (first & 1) << 5 | second >> 3;
        if first >> 7 != 0 || second & 7 == 0 {
            return Err(Error::Invalid("NAL unit header"));
        }
        if layer != 0 {
            if nal_type < 32 && !self.base_layer {
                return Err(Error::Unsupported("stream without a base layer"));
            }
            return Ok(());
        }
        match nal_type {
            0..=9 | BLA_W_LP..=CRA => {
                let base_layer = second & 7 == 1;
                self.slice_segment(nal_type, base_layer, bits::unescape(payload))
            }
            // Parameter sets, delimiters and prefix SEI messages precede the
            // first slice of a picture.
            32..=39 => {
                self.finish_picture();
                match nal_type {
                    // vps_base_layer_internal_flag, vps_base_layer_available_flag
                    32 => self.base_layer = payload.first().map_or(true, |b| b & 0x0c == 0x0c),
                    33 => {
                        let data = bits::unescape(payload);
                        let sps = Sps::parse(&data).map_err(|error| {
                            // An older set with this id no longer applies.
                            if let (Error::Unsupported(_), Ok(id)) = (error, Sps::peek_id(&data)) {
                                self.sps.remove(&id);
                            }
                            error
                        })?;
                        self.sps.insert(sps.id, Arc::new(sps));
                    }
                    34 => {
                        let data = bits::unescape(payload);
                        let pps = Pps::parse(&data).map_err(|error| {
                            if let (Error::Unsupported(_), Ok(id)) = (error, Pps::peek_id(&data)) {
                                self.pps.remove(&id);
                            }
                            error
                        })?;
                        self.pps.insert(pps.id, Arc::new(pps));
                    }
                    36 | 37 => self.end_sequence(),
                    39 => {
                        let data = bits::unescape(payload);
                        self.next_info.update(&data);
                        if let Some(distance) = sei::recovery_point(&data)? {
                            self.recovery_distance = Some(distance);
                        }
                        sei::update_hdr(&data, &mut self.next_hdr)?;
                    }
                    _ => {}
                }
                Ok(())
            }
            40 => self.suffix_sei(&bits::unescape(payload)),
            // Unspecified by H.265 and used by Dolby Vision for its metadata.
            62 => {
                if let Some(current) = &self.current {
                    let _ = current.picture.dolby_vision.set(nal.to_vec());
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Declares the current picture complete.
    ///
    /// The decoder notices that by itself when the next picture starts. Use
    /// this after the last NAL unit of a picture to get frames one picture
    /// earlier.
    pub fn end_picture(&mut self) {
        self.finish_picture();
    }

    /// Declares the end of the stream: all remaining pictures become ready.
    ///
    /// Decoding can go on afterwards with a key frame, for example after
    /// seeking.
    pub fn flush(&mut self) {
        self.finish_picture();
        self.output_all();
        self.end_sequence();
        self.skipping = true;
        self.draining = true;
    }

    /// Forgets all pictures, including those that are ready but have not been
    /// taken. Parameter sets stay.
    ///
    /// Use this for seeking: then go on with the NAL units from a key frame.
    pub fn reset(&mut self) {
        if let Some(pool) = &mut self.pool {
            pool.cancel();
        }
        self.current = None;
        self.stored.clear();
        self.ready.clear();
        self.end_sequence();
        self.skipping = true;
        self.timestamp = None;
    }

    /// Sets the timestamp of the pictures that start from now on.
    ///
    /// Call it before the first NAL unit of each picture. The decoder does not
    /// interpret the value and hands it out as [`Frame::timestamp`], in the
    /// order in which the pictures are shown.
    pub fn set_timestamp(&mut self, timestamp: Option<i64>) {
        self.finish_picture();
        self.timestamp = timestamp;
    }

    /// Whether a NAL unit holds a slice of a picture that no other one refers
    /// to, so that it can be left out.
    pub(crate) fn is_disposable(&self, nal: &[u8]) -> bool {
        let [first, second, ..] = nal else { return false };
        let nal_type = first >> 1 & 63;
        // Higher sub-layers may refer to pictures of these types. Streams
        // rarely contain several SPSs, so take the largest number of them.
        let highest = self.sps.values().map(|sps| sps.max_sub_layers).max();
        nal_type < 16
            && nal_type % 2 == 0
            && highest.is_some_and(|layers| (second & 7) as u32 >= layers)
    }

    fn end_sequence(&mut self) {
        self.sequence_start = true;
        self.last_started = None;
        self.recovery_distance = None;
        self.next_hdr = Hdr::default();
        self.next_info = PictureInfo::default();
        self.recovery_points.clear();
    }

    /// Returns the next picture in output order, if one is ready.
    ///
    /// After [`flush`](Decoder::flush) this waits for pictures that other
    /// threads are still decoding, and `None` means that there are no more.
    pub fn next_frame(&mut self) -> Option<Frame> {
        if !self.draining && !self.ready.front()?.is_finished() {
            return None;
        }
        self.ready.pop_front().map(|picture| picture.to_frame())
    }

    fn slice_segment(&mut self, nal_type: u8, base_layer: bool, data: Vec<u8>) -> Result<()> {
        let (first, pps_id) = slice::peek_pps_id(nal_type, &data)?;
        // Parameter sets cannot change while a picture is being decoded.
        let sets = self.pps.get(&pps_id).ok_or(Error::Invalid("missing PPS")).and_then(|pps| {
            let sps = self.sps.get(&pps.sps_id).ok_or(Error::Invalid("missing SPS"))?;
            Ok((sps.clone(), pps.clone()))
        });
        let previous = self.current.as_ref().and_then(|c| c.last_header.as_ref());
        let header = sets.and_then(|(sps, pps)| {
            let header = SliceHeader::parse(nal_type, &data, &sps, &pps, previous)?;
            Ok((header, sps, pps))
        });
        let (header, sps, pps) = match header {
            Ok(result) => result,
            Err(_) if self.skipping && !first => return Ok(()),
            Err(error) => {
                if first {
                    self.finish_picture();
                    self.skipping = false;
                }
                self.mark_damaged();
                return Err(error);
            }
        };

        // The first slice of a picture may be lost, so other independent
        // slices can start one as well.
        let id = (nal_type, header.poc_lsb);
        let same = self.last_started == Some(id);
        let key = (BLA_W_LP..=CRA).contains(&nal_type);
        let starts = if first {
            if same && !key {
                return Err(Error::Invalid("picture sent twice"));
            }
            true
        } else {
            !header.dependent && !same
        };
        if starts {
            self.finish_picture();
            self.skipping = !self.start_picture(nal_type, base_layer, &header, sps, pps)?;
            if self.skipping {
                return Ok(());
            }
            self.last_started = Some(id);
        }
        let Some(current) = &mut self.current else {
            return if self.skipping {
                Ok(())
            } else {
                Err(Error::Invalid("slice without a picture"))
            };
        };
        if pps_id != current.pps.id {
            self.mark_damaged();
            return Err(Error::Invalid("several PPSs in one picture"));
        }
        let result = current.decode_slice(header, data);
        if result.is_err() {
            self.mark_damaged();
        }
        result
    }

    fn mark_damaged(&mut self) {
        if let Some(current) = &mut self.current {
            current.condition.damaged = true;
        }
    }

    /// Prepares for a new picture. Returns false if it has to be skipped.
    fn start_picture(
        &mut self,
        nal_type: u8,
        base_layer: bool,
        header: &SliceHeader,
        sps: Arc<Sps>,
        pps: Arc<Pps>,
    ) -> Result<bool> {
        let info = std::mem::take(&mut self.next_info);
        let key = (BLA_W_LP..=CRA).contains(&nal_type);
        let idr = nal_type == IDR_W_RADL || nal_type == IDR_N_LP;
        let restarts = self.sequence_start || key && nal_type != CRA;
        let recovery_distance = self.recovery_distance.take();
        let can_start = key || recovery_distance.is_some() || self.options.start_anywhere;
        if self.sequence_start && !can_start {
            return Ok(false);
        }
        if sps.width.checked_mul(sps.height).map_or(true, |n| n > self.options.max_pixels) {
            return Err(Error::TooLarge);
        }
        let layout = CtbLayout::new(&sps, &pps)?;
        if key || restarts {
            self.skip_leading = key && restarts;
        }
        self.sequence_start = false;
        if self.skip_leading && (nal_type == RASL_N || nal_type == RASL_R) {
            return Ok(false);
        }

        // Picture order count (8.3.1).
        let range = 1i32 << sps.poc_lsb_bits;
        let lsb = header.poc_lsb as i32;
        let mut poc = lsb;
        if !restarts {
            let previous_lsb = self.previous_poc & (range - 1);
            poc = self.previous_poc.wrapping_sub(previous_lsb).wrapping_add(lsb);
            if lsb < previous_lsb && previous_lsb - lsb >= range / 2 {
                poc = poc.wrapping_add(range);
            } else if lsb > previous_lsb && lsb - previous_lsb > range / 2 {
                poc = poc.wrapping_sub(range);
            }
        }
        let sub_layer_non_reference = nal_type < 16 && nal_type % 2 == 0;
        if base_layer && !sub_layer_non_reference && !(RADL_N..=RASL_R).contains(&nal_type) {
            self.previous_poc = poc;
        }

        let number = self.count;
        self.count += 1;
        if restarts {
            self.recovery_points.clear();
            self.hdr = Hdr::default();
        }
        sei::merge_hdr(&mut self.hdr, std::mem::take(&mut self.next_hdr));
        if let Some(distance) = recovery_distance {
            // Points that have been passed only matter up to the latest one.
            if self.recovery_points.len() >= 32 {
                self.recovery_points.remove(0);
            }
            let recovered = poc.wrapping_add(distance);
            self.recovery_points.push(RecoveryPoint { number, poc, recovered });
        }
        let mut picture = RefPicture::new(&sps, poc);
        picture.timestamp = self.timestamp;
        picture.key = key;
        picture.hdr = self.hdr;
        picture.info = info;
        if restarts {
            for stored in &mut self.stored {
                stored.marking = Marking::Unused;
            }
            // C.5.2.2: pictures still waiting are dropped if the stream says
            // so, and always at a CRA picture that starts a new sequence.
            if nal_type == CRA || header.no_output_of_prior_pics {
                self.stored.clear();
            } else {
                self.output_all();
            }
        }
        let references = if idr {
            ReferenceSet::default()
        } else {
            self.reference_picture_set(header, &sps, poc, number)
        };
        self.bump(&sps, true);

        let ReferenceSet { before, after, long_term, .. } = &references;
        let near = before.iter().chain(after);
        let substitute = near.clone().min_by_key(|r| r.info.poc.abs_diff(poc));
        let substitute = substitute.map(|r| r.picture.clone());
        let condition = Condition {
            damaged: false,
            references: near.chain(long_term).map(|r| r.picture.clone()).collect(),
            lost: references.lost,
            start: references.start,
            hash: None,
        };
        let picture = Arc::new(picture);
        let (target, work_sps, work_pps) = (picture.clone(), sps.clone(), pps.clone());
        let start = move || Work::new(number, work_sps, work_pps, layout, target, substitute);
        let state = if self.threads > 1 {
            State::Collecting(Box::new(start), Vec::new())
        } else {
            State::Working(Box::new(start()))
        };
        self.current = Some(Current {
            sps,
            pps,
            picture,
            state,
            condition,
            references,
            last_header: None,
            refs: None,
            output: header.pic_output,
        });
        Ok(true)
    }

    /// Marks the stored pictures and collects the references of the current
    /// one (8.3.2). For missing pictures it takes the nearest one there is, or
    /// a grey one.
    fn reference_picture_set(
        &mut self,
        header: &SliceHeader,
        sps: &Arc<Sps>,
        poc: i32,
        number: u64,
    ) -> ReferenceSet {
        let mut set = ReferenceSet::default();
        let mut markings = vec![Marking::Unused; self.stored.len()];
        let mut find = |wanted: i32, mask: i32, marking: Marking| {
            let found = self.stored.iter().position(|s| {
                let usable = match marking {
                    Marking::LongTerm => s.marking != Marking::Unused,
                    _ => s.marking == Marking::ShortTerm,
                };
                usable && s.picture.poc & mask == wanted & mask && s.picture.matches(sps)
            });
            if let Some(i) = found {
                markings[i] = marking;
            }
            found.map(|i| self.stored[i].picture.clone())
        };
        let mut grey = None;
        let mut missing = Vec::new();
        let mut reference = |found: Option<Arc<RefPicture>>, poc: i32, long_term: bool| {
            let picture = found.unwrap_or_else(|| {
                missing.push(poc);
                let others = self.stored.iter().filter(|s| s.picture.matches(sps));
                match others.min_by_key(|s| s.picture.poc.abs_diff(poc)) {
                    Some(nearest) => nearest.picture.clone(),
                    None => {
                        grey.get_or_insert_with(|| Arc::new(RefPicture::grey(sps, poc))).clone()
                    }
                }
            });
            Reference { info: RefInfo { poc, long_term }, picture }
        };

        let range = 1i32 << sps.poc_lsb_bits;
        for entry in &header.long_term_refs {
            let mut wanted = entry.poc_lsb as i32;
            let mut mask = range - 1;
            if entry.msb_present {
                let cycles = (entry.msb_cycle as i32).wrapping_mul(range);
                wanted = wanted.wrapping_add(poc & !mask).wrapping_sub(cycles);
                mask = -1;
            }
            let found = find(wanted, mask, Marking::LongTerm);
            if entry.used {
                let poc = found.as_ref().map_or(wanted, |p| p.poc);
                set.long_term.push(reference(found, poc, true));
            }
        }
        let sets = &header.short_term_refs;
        for (entries, list) in [(&sets.before, &mut set.before), (&sets.after, &mut set.after)] {
            for entry in entries {
                let wanted = poc.wrapping_add(entry.delta_poc);
                let found = find(wanted, -1, Marking::ShortTerm);
                if entry.used {
                    list.push(reference(found, wanted, false));
                }
            }
        }
        for (stored, marking) in self.stored.iter_mut().zip(markings) {
            stored.marking = marking;
        }
        // A missing picture from before a recovery point was lost before it.
        let points = &self.recovery_points;
        let lost = missing.iter().map(|&missing| {
            let after = points.iter().filter(|p| missing < p.poc).map(|p| p.number).min();
            after.unwrap_or(number + 1).saturating_sub(1)
        });
        set.lost = lost.max();
        // Once a recovery point has been reached, what was before it has no
        // effect any more.
        set.start = points.iter().filter(|p| p.recovered <= poc).map(|p| p.number).max();
        set
    }

    /// Completes the current picture and stores it.
    fn finish_picture(&mut self) {
        let Some(current) = self.current.take() else { return };
        let Current { picture, state, condition, .. } = current;
        match state {
            State::Working(work) => work.finish(condition),
            State::Collecting(start, slices) => {
                let pool = self.pool.get_or_insert_with(|| Pool::new(self.threads));
                let cancelled = pool.cancelled();
                let job = move || {
                    let mut work = start();
                    let mut condition = condition;
                    for slice in slices {
                        if cancelled.load(Ordering::Relaxed) {
                            return;
                        }
                        condition.damaged |= work.decode_slice(slice, &cancelled).is_err();
                    }
                    work.finish(condition);
                };
                pool.run(picture.clone(), Box::new(job));
            }
        }
        if current.output {
            for stored in &mut self.stored {
                stored.latency += stored.wanted_for_output as u32;
            }
        }
        self.stored.push(Stored {
            picture,
            marking: Marking::ShortTerm,
            wanted_for_output: current.output,
            latency: 0,
        });
        self.bump(&current.sps, false);
    }

    /// Outputs pictures until the buffer respects the limits of the stream
    /// (C.5.2.2, C.5.2.3). `make_room` is set before a picture is decoded.
    fn bump(&mut self, sps: &Sps, make_room: bool) {
        loop {
            self.stored.retain(|s| s.wanted_for_output || s.marking != Marking::Unused);
            let waiting = self.stored.iter().filter(|s| s.wanted_for_output);
            let late = waiting.clone().any(|s| sps.max_latency.is_some_and(|max| s.latency >= max));
            let full = make_room && self.stored.len() >= sps.max_dec_pic_buffering as usize;
            if !(late || full || waiting.count() > sps.max_num_reorder as usize)
                || !self.output_one()
            {
                break;
            }
        }
    }

    /// Outputs the waiting picture with the lowest POC.
    fn output_one(&mut self) -> bool {
        let waiting = self.stored.iter_mut().filter(|s| s.wanted_for_output);
        let Some(next) = waiting.min_by_key(|s| s.picture.poc) else { return false };
        next.wanted_for_output = false;
        self.ready.push_back(next.picture.clone());
        true
    }

    fn output_all(&mut self) {
        while self.output_one() {}
        self.stored.clear();
    }

    fn suffix_sei(&mut self, data: &[u8]) -> Result<()> {
        if let (Some(current), true) = (&mut self.current, self.options.verify_hashes) {
            if let Some(hash) = hash::parse_sei(data, current.sps.chroma.planes())? {
                // A second hash belongs to a picture that got lost.
                current.condition.hash.get_or_insert(hash);
            }
        }
        Ok(())
    }
}

impl Current {
    fn decode_slice(&mut self, mut header: SliceHeader, data: Vec<u8>) -> Result<()> {
        if !header.dependent {
            self.refs = None;
            self.refs = Some(Arc::new(self.build_lists(&mut header)?));
        }
        let refs = self.refs.clone().ok_or(Error::Invalid("dependent slice without a slice"))?;
        self.last_header = Some(header.clone());
        let slice = Slice { header, refs, data };
        match &mut self.state {
            State::Working(work) => work.decode_slice(slice, &AtomicBool::new(false)),
            State::Collecting(_, slices) => {
                slices.push(slice);
                Ok(())
            }
        }
    }

    /// Constructs the reference picture lists (8.3.4).
    fn build_lists(&self, header: &mut SliceHeader) -> Result<RefLists> {
        let mut refs = [Vec::new(), Vec::new()];
        if header.slice_type == SliceType::I {
            return Ok(refs);
        }
        let ReferenceSet { before, after, long_term, .. } = &self.references;
        let mut no_backward = true;
        for (l, list) in refs.iter_mut().enumerate() {
            let sets = if l == 0 { [before, after, long_term] } else { [after, before, long_term] };
            let candidates: Vec<&Reference> = sets.into_iter().flatten().collect();
            if candidates.is_empty() {
                return Err(Error::Invalid("number of reference pictures"));
            }
            for i in 0..header.num_refs[l] {
                let index = match &header.list_entries[l] {
                    Some(entries) => entries[i] as usize,
                    None => i % candidates.len(),
                };
                let reference =
                    candidates.get(index).ok_or(Error::Invalid("reference picture list"))?;
                header.refs[l][i] = reference.info;
                no_backward &= reference.info.poc <= self.picture.poc;
                list.push(reference.picture.clone());
            }
        }
        header.no_backward_refs = no_backward;
        Ok(refs)
    }
}
