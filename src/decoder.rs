//! Order of events between NAL units and output: pictures, reference picture
//! sets (H.265 8.3) and the decoded picture buffer (C.5.2).

use crate::bits;
use crate::error::{Error, Result};
use crate::layers::{LayerInfo, Vps, MAX_LAYERS};
use crate::params::{CtbLayout, Pps, Sps};
use crate::poc::{self, Count, PocCounts, Position};
use crate::reference::{Companion, RefPicture};
use crate::sei::{self, PictureInfo};
use crate::slice::{self, LayerContext, RefInfo, SliceHeader, SliceType};
use crate::views::{Surroundings, UnitPicture, ViewRefs};
use crate::work::{Condition, Job, Pool, RefLists, Slice, Work};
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
    /// Its POC as later pictures of the layer count.
    poc: i32,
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
    /// Pictures of other layers, in two groups by the position of their view.
    layers: [Vec<Reference>; 2],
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

/// State of a layer from one picture to the next.
struct Sequence {
    stored: Vec<Stored>,
    /// The next picture starts a new sequence: at the start of the stream
    /// and after an end of sequence NAL unit.
    start: bool,
    /// Leading pictures of the last key frame refer to pictures before it
    /// that are not there.
    skip_leading: bool,
    /// The last picture was left out on purpose.
    skipping: bool,
    /// Kind and lowest bits of the POC of the last picture that was started.
    last_started: Option<(u8, u32)>,
    /// POC of the last picture that others can count from (prevTid0Pic). Only
    /// for the base layer, see [`PocCounts`] for the others.
    previous_poc: i32,
    /// Parameter sets of the last picture.
    sps: Option<Arc<Sps>>,
    pps: Option<Arc<Pps>>,
}

impl Default for Sequence {
    fn default() -> Sequence {
        Sequence {
            stored: Vec::new(),
            start: true,
            skip_leading: false,
            skipping: true,
            last_started: None,
            previous_poc: 0,
            sps: None,
            pps: None,
        }
    }
}

impl Sequence {
    /// Marks the stored pictures and collects the references of the current
    /// one (8.3.2). For missing pictures it takes the nearest one there is, or
    /// a grey one.
    fn reference_picture_set(
        &mut self,
        header: &SliceHeader,
        sps: &Arc<Sps>,
        (layer, view): (u8, u8),
        poc: i32,
        number: u64,
        points: &[RecoveryPoint],
    ) -> ReferenceSet {
        let mut set = ReferenceSet::default();
        let mut markings = vec![Marking::Unused; self.stored.len()];
        let mut find = |wanted: i32, mask: i32, marking: Marking| {
            let found = self.stored.iter().position(|s| {
                let usable = match marking {
                    Marking::LongTerm => s.marking != Marking::Unused,
                    _ => s.marking == Marking::ShortTerm,
                };
                usable && s.poc & mask == wanted & mask && s.picture.matches(sps)
            });
            if let Some(i) = found {
                markings[i] = marking;
            }
            found.map(|i| (self.stored[i].picture.clone(), self.stored[i].poc))
        };
        let mut grey = None;
        let mut missing = Vec::new();
        let mut reference = |found: Option<(Arc<RefPicture>, i32)>, poc: i32, long_term: bool| {
            let picture = found.map(|found| found.0).unwrap_or_else(|| {
                missing.push(poc);
                let others = self.stored.iter().filter(|s| s.picture.matches(sps));
                match others.min_by_key(|s| s.poc.abs_diff(poc)) {
                    Some(nearest) => nearest.picture.clone(),
                    None => {
                        grey.get_or_insert_with(|| Arc::new(RefPicture::grey(sps, poc))).clone()
                    }
                }
            });
            Reference { info: RefInfo { poc, long_term, layer, view }, picture }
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
                let poc = found.as_ref().map_or(wanted, |found| found.1);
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
}

/// Pictures of all layers for the same time (access unit).
#[derive(Default)]
struct Unit {
    pictures: Vec<(u8, Arc<RefPicture>)>,
    /// The same with their references, only in 3D-HEVC streams.
    detailed: Vec<Arc<UnitPicture>>,
    /// Decoding can start here in all layers, without key frames.
    recovers: bool,
    /// The first picture is complete but has not been considered for output,
    /// so that pictures of higher layers can join it.
    pending: Option<Arc<Sps>>,
}

/// Parameter sets as they came, for higher layers: these can only make sense
/// of them once they know which layer they are for. By kind, id and layer,
/// with a number that grows with time.
type RawSets = BTreeMap<(u8, u32, u8), (u64, Vec<u8>)>;

/// What a slice needs besides its own header.
struct Sets {
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    vps: Option<Arc<Vps>>,
}

struct Current {
    layer: u8,
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    picture: Arc<RefPicture>,
    state: State,
    condition: Condition,
    references: ReferenceSet,
    last_header: Option<SliceHeader>,
    /// Reference picture lists of the current slice, unless it is unusable.
    refs: Option<Arc<RefLists>>,
    /// Only in 3D-HEVC streams.
    surroundings: Option<Surroundings>,
    views: Option<Arc<ViewRefs>>,
    output: bool,
    /// The picture stands for its time in the output.
    main: bool,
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
    /// Only for higher layers.
    vps: BTreeMap<u32, Arc<Vps>>,
    raw_sets: RawSets,
    raw_count: u64,
    current: Option<Current>,
    base: Sequence,
    higher: BTreeMap<u8, Sequence>,
    /// Only kept if all layers are decoded.
    counts: PocCounts,
    unit: Unit,
    ready: VecDeque<Arc<RefPicture>>,
    /// Number of threads, and the threads if they have been started.
    threads: usize,
    pool: Option<Pool>,
    /// No more pictures will come, so it makes sense to wait for those that
    /// are being decoded.
    draining: bool,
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
    layer_info: sei::LayerMessages,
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
            vps: BTreeMap::new(),
            raw_sets: BTreeMap::new(),
            raw_count: 0,
            current: None,
            base: Sequence::default(),
            higher: BTreeMap::new(),
            counts: PocCounts::default(),
            unit: Unit::default(),
            ready: VecDeque::new(),
            threads,
            pool: None,
            draining: false,
            count: 1,
            recovery_distance: None,
            recovery_points: Vec::new(),
            timestamp: None,
            hdr: Hdr::default(),
            next_hdr: Hdr::default(),
            next_info: PictureInfo::default(),
            layer_info: sei::LayerMessages::default(),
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
            if nal_type < 32 && !(self.base_layer || self.options.layers) {
                return Err(Error::Unsupported("stream without a base layer"));
            }
            if !self.options.layers || layer as usize >= MAX_LAYERS {
                return Ok(());
            }
            return self.push_layer_nal(nal_type, layer, (second & 7) as u32 - 1, payload);
        }
        if self.options.layers {
            self.keep_raw_set(nal_type, layer, payload);
        }
        match nal_type {
            0..=9 | BLA_W_LP..=CRA => {
                let temporal_id = (second & 7) as u32 - 1;
                self.slice_segment(nal_type, 0, temporal_id, bits::unescape(payload))
            }
            // Parameter sets, delimiters and prefix SEI messages precede the
            // first slice of a picture.
            32..=39 => {
                self.finish_picture();
                // Only sets and messages can also come between two layers.
                if !self.options.layers || (35..=38).contains(&nal_type) {
                    self.finish_unit();
                }
                match nal_type {
                    32 => {
                        // vps_base_layer_internal_flag, vps_base_layer_available_flag
                        self.base_layer = payload.first().map_or(true, |b| b & 0x0c == 0x0c);
                        if self.options.layers {
                            self.video_parameter_set(&bits::unescape(payload))?;
                        }
                    }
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
                        self.layer_info.update(&data, 0);
                        if let Some(distance) = sei::recovery_point(&data)? {
                            self.recovery_distance = Some(distance);
                        }
                        sei::update_hdr(&data, &mut self.next_hdr)?;
                    }
                    _ => {}
                }
                Ok(())
            }
            40 => self.suffix_sei(0, &bits::unescape(payload)),
            // Unspecified by H.265 and used by Dolby Vision for its metadata.
            62 => {
                if let Some(current) = self.current.as_ref().filter(|c| c.layer == 0) {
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
        self.finish_unit();
    }

    /// Declares the end of the stream: all remaining pictures become ready.
    ///
    /// Decoding can go on afterwards with a key frame, for example after
    /// seeking.
    pub fn flush(&mut self) {
        self.finish_unit();
        self.output_all();
        self.end_sequence();
        self.base.skipping = true;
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
        self.unit = Unit::default();
        self.base.stored.clear();
        self.ready.clear();
        self.end_sequence();
        self.base.skipping = true;
        self.timestamp = None;
    }

    /// Sets the timestamp of the pictures that start from now on.
    ///
    /// Call it before the first NAL unit of each picture. The decoder does not
    /// interpret the value and hands it out as [`Frame::timestamp`], in the
    /// order in which the pictures are shown.
    pub fn set_timestamp(&mut self, timestamp: Option<i64>) {
        self.finish_unit();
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
        self.base.start = true;
        self.base.last_started = None;
        self.higher.clear();
        self.counts = PocCounts::default();
        self.layer_info = sei::LayerMessages::default();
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
        if !self.draining && !self.ready.front()?.is_ready() {
            return None;
        }
        self.ready.pop_front().map(|picture| picture.to_frame())
    }

    /// Slices of all layers.
    fn slice_segment(
        &mut self,
        nal_type: u8,
        layer: u8,
        temporal_id: u32,
        data: Vec<u8>,
    ) -> Result<()> {
        let (first, pps_id) = slice::peek_pps_id(nal_type, &data)?;
        // Parameter sets cannot change while a picture is being decoded.
        let sets = self.find_sets(layer, pps_id);
        let current = self.current.as_ref().filter(|c| c.layer == layer);
        let previous = current.and_then(|c| c.last_header.as_ref());
        let header = sets.and_then(|sets| {
            let vps = sets.vps.as_deref();
            let context = vps
                .and_then(|vps| Some(LayerContext { vps, layer: vps.layer(layer)?, temporal_id }));
            let Sets { sps, pps, .. } = &sets;
            let header = SliceHeader::parse(nal_type, &data, sps, pps, previous, context.as_ref())?;
            Ok((header, sets))
        });
        let sequence =
            if layer == 0 { &mut self.base } else { self.higher.entry(layer).or_default() };
        let (header, sets) = match header {
            Ok(result) => result,
            Err(_) if sequence.skipping && !first => return Ok(()),
            Err(error) => {
                if first {
                    sequence.skipping = false;
                    self.finish_before(layer);
                }
                self.mark_damaged(layer);
                return Err(error);
            }
        };

        // The first slice of a picture may be lost, so other independent
        // slices can start one as well.
        let id = (nal_type, header.poc_lsb);
        let same = sequence.last_started == Some(id);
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
            self.finish_before(layer);
            let started = if layer == 0 {
                self.start_picture(nal_type, temporal_id, &header, sets)
            } else {
                self.start_layer_picture(nal_type, layer, temporal_id, &header, sets)
            };
            let sequence =
                if layer == 0 { &mut self.base } else { self.higher.entry(layer).or_default() };
            sequence.skipping = !started?;
            if sequence.skipping {
                return Ok(());
            }
            sequence.last_started = Some(id);
        }
        let skipping = match layer {
            0 => self.base.skipping,
            _ => self.higher.get(&layer).map_or(true, |sequence| sequence.skipping),
        };
        let Some(current) = self.current.as_mut().filter(|c| c.layer == layer) else {
            return if skipping { Ok(()) } else { Err(Error::Invalid("slice without a picture")) };
        };
        if pps_id != current.pps.id {
            self.mark_damaged(layer);
            return Err(Error::Invalid("several PPSs in one picture"));
        }
        let result = current.decode_slice(header, data);
        if result.is_err() {
            self.mark_damaged(layer);
        }
        result
    }

    /// Completes what comes before a new picture of a layer.
    fn finish_before(&mut self, layer: u8) {
        self.finish_picture();
        if self.unit.pictures.last().map_or(true, |&(last, _)| layer <= last) {
            self.finish_unit();
        }
    }

    fn find_sets(&mut self, layer: u8, pps_id: u32) -> Result<Sets> {
        if layer != 0 {
            return self.find_layer_sets(layer, pps_id);
        }
        let pps = self.pps.get(&pps_id).ok_or(Error::Invalid("missing PPS"))?;
        let sps = self.sps.get(&pps.sps_id).ok_or(Error::Invalid("missing SPS"))?;
        // Only needed for the other layers.
        let raw = self.raw_sets.get(&(33, sps.id, 0)).filter(|_| self.options.layers);
        let vps = raw.and_then(|(_, data)| self.vps.get(&(*data.first()? as u32 >> 4)));
        Ok(Sets { sps: sps.clone(), pps: pps.clone(), vps: vps.cloned() })
    }

    fn mark_damaged(&mut self, layer: u8) {
        if let Some(current) = self.current.as_mut().filter(|c| c.layer == layer) {
            current.condition.damaged = true;
        }
    }

    /// Prepares for a new picture. Returns false if it has to be skipped.
    fn start_picture(
        &mut self,
        nal_type: u8,
        temporal_id: u32,
        header: &SliceHeader,
        sets: Sets,
    ) -> Result<bool> {
        let lowest_sub_layer = temporal_id == 0;
        let Sets { sps, pps, vps } = sets;
        let info = std::mem::take(&mut self.next_info);
        let key = (BLA_W_LP..=CRA).contains(&nal_type);
        let idr = nal_type == IDR_W_RADL || nal_type == IDR_N_LP;
        let restarts = self.base.start || key && nal_type != CRA;
        let recovery_distance = self.recovery_distance.take();
        let can_start = key || recovery_distance.is_some() || self.options.start_anywhere;
        if self.base.start && !can_start {
            return Ok(false);
        }
        if sps.width.checked_mul(sps.height).map_or(true, |n| n > self.options.max_pixels) {
            return Err(Error::TooLarge);
        }
        let layout = CtbLayout::new(&sps, &pps)?;
        if key || restarts {
            self.base.skip_leading = key && restarts;
        }
        let first = std::mem::take(&mut self.base.start) || restarts && !idr;
        if self.base.skip_leading && (nal_type == RASL_N || nal_type == RASL_R) {
            return Ok(false);
        }

        let lsb = header.poc_lsb as i32;
        let range = 1 << sps.poc_lsb_bits;
        let poc = if restarts { lsb } else { poc::complete(lsb, self.base.previous_poc, range) };
        let sub_layer_non_reference = nal_type < 16 && nal_type % 2 == 0;
        let leading = (RADL_N..=RASL_R).contains(&nal_type);
        if lowest_sub_layer && !sub_layer_non_reference && !leading {
            self.base.previous_poc = poc;
        }
        let detailed = vps.as_ref().is_some_and(|vps| vps.detailed);
        if let Some(vps) = &vps {
            // Output goes by the POC that a decoder for one layer finds.
            let position = Position {
                layer: 0,
                lsb,
                range,
                restarts,
                first,
                anchor: lowest_sub_layer && !sub_layer_non_reference && !leading,
                first_of_unit: true,
                reset: header.poc_reset,
            };
            self.count_poc(vps, &position);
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
        picture.temporal_id = temporal_id as u8;
        picture.detailed = detailed;
        picture.hdr = self.hdr;
        picture.info = info;
        if restarts {
            for stored in &mut self.base.stored {
                stored.marking = Marking::Unused;
            }
            // C.5.2.2: pictures still waiting are dropped if the stream says
            // so, and always at a CRA picture that starts a new sequence.
            if nal_type == CRA || header.no_output_of_prior_pics {
                self.base.stored.clear();
            } else {
                self.output_all();
            }
        }
        let references = if idr {
            ReferenceSet::default()
        } else {
            let points = &self.recovery_points;
            self.base.reference_picture_set(header, &sps, (0, 0), poc, number, points)
        };
        self.bump(&sps, true);
        let picture = Arc::new(picture);
        self.unit = Unit {
            pictures: vec![(0, picture.clone())],
            detailed: Vec::new(),
            recovers: !key && (recovery_distance.is_some() || self.options.start_anywhere),
            pending: None,
        };
        let sets = Sets { sps, pps, vps };
        self.begin(0, number, picture, layout, references, header.pic_output, true, sets);
        Ok(true)
    }

    /// Gets everything ready for the slices of a picture.
    #[allow(clippy::too_many_arguments)]
    fn begin(
        &mut self,
        layer: u8,
        number: u64,
        picture: Arc<RefPicture>,
        layout: CtbLayout,
        references: ReferenceSet,
        output: bool,
        main: bool,
        sets: Sets,
    ) {
        let Sets { sps, pps, vps } = sets;
        let ReferenceSet { before, after, long_term, layers, .. } = &references;
        let near = before.iter().chain(after);
        let layers = layers.iter().flatten();
        let substitute = near.clone().min_by_key(|r| r.info.poc.abs_diff(picture.poc));
        let substitute = substitute.map(|r| r.picture.clone());
        let all = near.clone().chain(long_term);
        let mut surroundings = None;
        if let Some(vps) = vps.filter(|_| picture.detailed) {
            surroundings = Surroundings::new(&vps, layer, &sps, &pps, &self.unit.detailed);
            let references = all.clone().map(|r| (r.info.poc, r.picture.clone())).collect();
            let picture = picture.clone();
            self.unit.detailed.push(Arc::new(UnitPicture { layer, picture, references }));
        }
        let all = all.chain(layers).map(|r| &r.picture);
        let others = surroundings.iter().flat_map(|s| &s.pictures).map(|other| &other.picture);
        let condition = Condition {
            damaged: false,
            references: all.chain(others).cloned().collect(),
            lost: references.lost,
            start: references.start,
            hash: None,
        };
        let (target, work_sps, work_pps) = (picture.clone(), sps.clone(), pps.clone());
        let start = move || Work::new(number, work_sps, work_pps, layout, target, substitute);
        let state = if self.threads > 1 {
            State::Collecting(Box::new(start), Vec::new())
        } else {
            State::Working(Box::new(start()))
        };
        let sequence =
            if layer == 0 { &mut self.base } else { self.higher.entry(layer).or_default() };
        sequence.sps = Some(sps.clone());
        sequence.pps = Some(pps.clone());
        self.current = Some(Current {
            layer,
            sps,
            pps,
            picture,
            state,
            condition,
            references,
            last_header: None,
            refs: None,
            surroundings,
            views: None,
            output,
            main,
        });
    }

    /// Completes the current picture and stores it.
    fn finish_picture(&mut self) {
        let Some(current) = self.current.take() else { return };
        let Current { picture, state, condition, .. } = current;
        match state {
            State::Working(work) => work.finish(condition),
            State::Collecting(start, slices) => {
                let cancelled = self.pool().cancelled();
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
                self.pool().run(picture.clone(), Box::new(job));
            }
        }
        // The others come together with it.
        let shown = current.output && current.main;
        if shown {
            for stored in &mut self.base.stored {
                stored.latency += stored.wanted_for_output as u32;
            }
        }
        let base = current.layer == 0;
        let store = |marking: Marking, wanted_for_output: bool| Stored {
            poc: picture.poc,
            picture: picture.clone(),
            marking,
            wanted_for_output,
            latency: 0,
        };
        if base {
            self.base.stored.push(store(Marking::ShortTerm, shown));
        } else {
            let sequence = self.higher.entry(current.layer).or_default();
            sequence.stored.push(store(Marking::ShortTerm, false));
            if shown {
                // The base layer keeps the pictures that wait for output.
                self.base.stored.push(store(Marking::Unused, true));
            }
        }
        if current.main {
            self.unit.pending = Some(current.sps);
        }
    }

    fn pool(&mut self) -> &mut Pool {
        self.pool.get_or_insert_with(|| Pool::new(self.threads))
    }

    /// Does work that completes a picture, at once or in a thread.
    fn run(&mut self, picture: Arc<RefPicture>, job: Job) {
        if self.threads > 1 {
            self.pool().run(picture, job);
        } else {
            job();
        }
    }

    /// Declares the current pictures of all layers complete.
    fn finish_unit(&mut self) {
        self.finish_picture();
        if let Some(sps) = std::mem::take(&mut self.unit).pending {
            self.bump(&sps, false);
        }
    }

    /// Outputs pictures until the buffer respects the limits of the stream
    /// (C.5.2.2, C.5.2.3). `make_room` is set before a picture is decoded.
    fn bump(&mut self, sps: &Sps, make_room: bool) {
        loop {
            self.base.stored.retain(|s| s.wanted_for_output || s.marking != Marking::Unused);
            let waiting = self.base.stored.iter().filter(|s| s.wanted_for_output);
            let late = waiting.clone().any(|s| sps.max_latency.is_some_and(|max| s.latency >= max));
            let full = make_room && self.base.stored.len() >= sps.max_dec_pic_buffering as usize;
            if !(late || full || waiting.count() > sps.max_num_reorder as usize)
                || !self.output_one()
            {
                break;
            }
        }
    }

    /// Outputs the waiting picture with the lowest POC.
    fn output_one(&mut self) -> bool {
        let waiting = self.base.stored.iter_mut().filter(|s| s.wanted_for_output);
        let Some(next) = waiting.min_by_key(|s| s.poc) else { return false };
        next.wanted_for_output = false;
        self.ready.push_back(next.picture.clone());
        true
    }

    fn output_all(&mut self) {
        while self.output_one() {}
        self.base.stored.clear();
    }

    fn suffix_sei(&mut self, layer: u8, data: &[u8]) -> Result<()> {
        let current = self.current.as_mut().filter(|c| c.layer == layer);
        if let (Some(current), true) = (current, self.options.verify_hashes) {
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
            if let (Some(surroundings), Some(refs)) = (&self.surroundings, &self.refs) {
                let views = surroundings.select(&header, refs, &self.sps, self.picture.poc);
                self.views = views.map(Arc::new);
            }
        }
        let refs = self.refs.clone().ok_or(Error::Invalid("dependent slice without a slice"))?;
        self.last_header = Some(header.clone());
        let slice = Slice { header, refs, views: self.views.clone(), data };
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
        let ReferenceSet { before, after, long_term, layers: [low, high], .. } = &self.references;
        let mut no_backward = true;
        for (l, list) in refs.iter_mut().enumerate() {
            let sets = if l == 0 {
                [before, low, after, long_term, high]
            } else {
                [after, high, before, long_term, low]
            };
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

/// Layers above the base layer (H.265 annex F).
impl Decoder {
    fn push_layer_nal(
        &mut self,
        nal_type: u8,
        layer: u8,
        temporal_id: u32,
        payload: &[u8],
    ) -> Result<()> {
        match nal_type {
            0..=9 | BLA_W_LP..=CRA => {
                self.slice_segment(nal_type, layer, temporal_id, bits::unescape(payload))
            }
            33 | 34 => {
                self.keep_raw_set(nal_type, layer, payload);
                Ok(())
            }
            36 => {
                self.finish_picture();
                self.higher.remove(&layer);
                Ok(())
            }
            39 => {
                self.layer_info.update(&bits::unescape(payload), layer);
                Ok(())
            }
            40 => self.suffix_sei(layer, &bits::unescape(payload)),
            _ => Ok(()),
        }
    }

    fn video_parameter_set(&mut self, data: &[u8]) -> Result<()> {
        let id = data.first().ok_or(Error::Truncated)? >> 4;
        self.vps.remove(&(id as u32));
        if let Some(vps) = Vps::parse(data)? {
            self.vps.insert(id as u32, Arc::new(vps));
        }
        Ok(())
    }

    fn keep_raw_set(&mut self, nal_type: u8, layer: u8, payload: &[u8]) {
        let data = bits::unescape(payload);
        let id = match nal_type {
            33 if layer == 0 => Sps::peek_id(&data),
            33 => Sps::peek_layer_id(&data),
            34 => Pps::peek_id(&data),
            _ => return,
        };
        if let Ok(id) = id {
            self.raw_count += 1;
            self.raw_sets.insert((nal_type, id, layer), (self.raw_count, data));
        }
    }

    /// Finds the parameter sets for a slice of a higher layer. They can belong
    /// to a layer below it, and the latest ones count.
    fn find_layer_sets(&self, layer: u8, pps_id: u32) -> Result<Sets> {
        let mut vps = None;
        let mut info: Option<LayerInfo> = None;
        let find = |kind: u8, id: u32, usable: &dyn Fn(u8) -> bool| {
            let sets = self.raw_sets.range((kind, id, 0)..=(kind, id, layer));
            sets.filter(|(key, _)| usable(key.2)).max_by_key(|(_, set)| set.0)
        };
        let (_, (_, pps)) = find(34, pps_id, &|_| true).ok_or(Error::Invalid("missing PPS"))?;
        let mut pps = Pps::parse_layer(pps, layer)?;
        let (key, (_, data)) =
            find(33, pps.sps_id, &|_| true).ok_or(Error::Invalid("missing SPS"))?;
        if let Some(found) = self.vps.get(&(data[0] as u32 >> 4)) {
            info = found.layer(layer).cloned();
            vps = Some(found.clone());
        }
        let (Some(vps), Some(info)) = (vps, info) else {
            return Err(Error::Invalid("missing VPS"));
        };
        let mut sps = Sps::parse_layer(data, key.2, Some((&vps, &info)))?;
        let other = |layer: u8| match layer {
            0 => Ok(&self.base),
            _ => self.higher.get(&layer).ok_or(Error::Invalid("scaling list layer")),
        };
        if let Some(layer) = sps.scaling_layer {
            sps.scaling = other(layer)?.sps.as_ref().and_then(|sps| sps.scaling.clone());
        }
        if let Some(layer) = pps.scaling_layer {
            pps.scaling = other(layer)?.pps.as_ref().and_then(|pps| pps.scaling.clone());
        }
        Ok(Sets { sps: Arc::new(sps), pps: Arc::new(pps), vps: Some(vps) })
    }

    /// Prepares for a new picture of a higher layer. Returns false if it has
    /// to be skipped.
    fn start_layer_picture(
        &mut self,
        nal_type: u8,
        layer: u8,
        temporal_id: u32,
        header: &SliceHeader,
        sets: Sets,
    ) -> Result<bool> {
        let lowest_sub_layer = temporal_id == 0;
        let Sets { sps, pps, vps } = sets;
        let vps = vps.ok_or(Error::Invalid("missing VPS"))?;
        let info = vps.layer(layer).ok_or(Error::Invalid("missing VPS"))?;
        // Pictures of higher layers are shown together with the base layer.
        let main = self.unit.pictures.first().map(|(_, picture)| picture.clone());
        let same_scene =
            !info.depth && info.auxiliary == 0 && info.view_order == vps.layers[0].view_order;
        if main.is_none() && self.base_layer && !same_scene {
            return Ok(false);
        }
        if main.is_none() {
            self.unit.recovers = self.options.start_anywhere;
        }
        let sequence = self.higher.entry(layer).or_default();
        let key = (BLA_W_LP..=CRA).contains(&nal_type);
        let idr = nal_type == IDR_W_RADL || nal_type == IDR_N_LP;
        let restarts = sequence.start || key && nal_type != CRA;
        if sequence.start && !key && !self.unit.recovers {
            return Ok(false);
        }
        if sps.width.checked_mul(sps.height).map_or(true, |n| n > self.options.max_pixels) {
            return Err(Error::TooLarge);
        }
        let layout = CtbLayout::new(&sps, &pps)?;
        if key || restarts {
            sequence.skip_leading = key && restarts;
        }
        if sequence.skip_leading && (nal_type == RASL_N || nal_type == RASL_R) {
            return Ok(false);
        }

        let lsb = header.poc_lsb as i32;
        let sub_layer_non_reference = nal_type < 16 && nal_type % 2 == 0;
        let leading = (RADL_N..=RASL_R).contains(&nal_type);
        let position = Position {
            layer,
            lsb,
            range: 1 << sps.poc_lsb_bits,
            restarts,
            first: restarts && !idr || sequence.start,
            anchor: lowest_sub_layer && !sub_layer_non_reference && !leading && !header.discardable,
            first_of_unit: main.is_none(),
            reset: header.poc_reset,
        };
        let poc = self.count_poc(&vps, &position);
        let sequence = self.higher.entry(layer).or_default();
        let number = self.count;
        self.count += 1;
        if restarts {
            sequence.stored.clear();
        }
        let mut references = if idr {
            ReferenceSet::default()
        } else {
            let points = &self.recovery_points;
            let origin = (layer, info.view_order as u8);
            sequence.reference_picture_set(header, &sps, origin, poc, number, points)
        };
        sequence.stored.retain(|s| s.marking != Marking::Unused);
        let mut conversions = Vec::new();
        for &other in &header.reference_layers {
            let found = self.unit.pictures.iter().find(|(layer, _)| *layer == other);
            let Some((_, picture)) = found else {
                return Err(match other {
                    0 if !self.base_layer => Error::Unsupported("stream without a base layer"),
                    _ => Error::Invalid("missing reference layer"),
                });
            };
            let converter = pps.conversions.find(other, picture, &sps)?;
            let view = |id: u8| vps.layer(id).map_or(0, |layer| layer.view_id);
            let order = |id: u8| vps.layer(id).map_or(0, |layer| layer.view_order as u8);
            let (own, first, other_view) = (info.view_id, view(0), view(other));
            let low = own <= first && own <= other_view || own >= first && own >= other_view;
            let reference = RefInfo { poc, long_term: true, layer: other, view: order(other) };
            let picture = match converter {
                Some(converter) => {
                    let converted = Arc::new(RefPicture::new(&sps, picture.poc));
                    conversions.push((converter, picture.clone(), converted.clone()));
                    converted
                }
                None => picture.clone(),
            };
            references.layers[!low as usize].push(Reference { picture, info: reference });
        }
        sequence.start = false;
        for (converter, source, converted) in conversions {
            let target = converted.clone();
            self.run(converted, Box::new(move || converter.convert(&source, &target)));
        }

        let mut picture = RefPicture::new(&sps, poc);
        picture.layer = layer;
        picture.temporal_id = temporal_id as u8;
        picture.detailed = vps.detailed;
        picture.view = info.view_order as u8;
        picture.key = key;
        match &main {
            Some(main) => {
                picture.timestamp = main.timestamp;
                picture.hdr = main.hdr;
            }
            None => {
                picture.timestamp = self.timestamp;
                picture.info = std::mem::take(&mut self.next_info);
                sei::merge_hdr(&mut self.hdr, std::mem::take(&mut self.next_hdr));
                picture.hdr = self.hdr;
                if restarts {
                    while self.output_one() {}
                }
                self.bump(&sps, true);
            }
        }
        let picture = Arc::new(picture);
        let view = |picture: &RefPicture| vps.layer(picture.layer).map_or(0, |l| l.view_id);
        for picture in main.iter().chain([&picture]) {
            if let Some(eye) = self.layer_info.eye(view(picture)).filter(|_| vps.has_views()) {
                let _ = picture.eye.set(eye);
            }
        }
        if let Some(main) = main.as_ref().filter(|_| header.pic_output) {
            let kind = self.layer_info.kind(info, sps.bit_depth_luma);
            let companion = Companion { layer, kind, view: info.view_id, picture: picture.clone() };
            main.add_companion(companion);
        }
        self.unit.pictures.push((layer, picture.clone()));
        let output = header.pic_output;
        let sets = Sets { sps, pps, vps: Some(vps) };
        self.begin(layer, number, picture, layout, references, output, main.is_none(), sets);
        Ok(true)
    }

    /// Finds the POC of a picture and changes those of others if it says so.
    fn count_poc(&mut self, vps: &Vps, position: &Position) -> i32 {
        let Count { poc, shift, shifted } = self.counts.count(vps, position);
        for (_, sequence) in self.higher.iter_mut().filter(|(layer, _)| shifted.contains(layer)) {
            for stored in &mut sequence.stored {
                stored.poc = stored.poc.wrapping_sub(shift);
            }
        }
        poc
    }
}
