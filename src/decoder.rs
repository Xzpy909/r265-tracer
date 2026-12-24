//! Order of events between NAL units and output: pictures, reference picture
//! sets (H.265 8.3) and the decoded picture buffer (C.5.2).

use crate::bits;
use crate::ctu::{Carry, SliceDecoder};
use crate::error::{Error, Result};
use crate::hash;
use crate::params::{CtbLayout, Pps, Sps};
use crate::picture::{Picture, NOT_DECODED};
use crate::slice::{self, RefInfo, SliceHeader, SliceType};
use crate::{deblock, sao, Frame, HashCheck, Options};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

const RADL_N: u8 = 6;
const RASL_N: u8 = 8;
const RASL_R: u8 = 9;
const BLA_W_LP: u8 = 16;
const IDR_W_RADL: u8 = 19;
const IDR_N_LP: u8 = 20;
const CRA: u8 = 21;

/// How the current picture set uses a stored picture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Marking {
    Unused,
    ShortTerm,
    LongTerm,
}

/// A picture in the decoded picture buffer.
struct Stored {
    picture: Arc<Picture>,
    poc: i32,
    marking: Marking,
    wanted_for_output: bool,
    /// Pictures that came after it in decoding order while it was waiting.
    latency: u32,
}

/// A reference picture of the current picture.
#[derive(Clone)]
struct Reference {
    picture: Arc<Picture>,
    info: RefInfo,
}

struct Current {
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    layout: CtbLayout,
    picture: Picture,
    /// Pictures the current one may refer to, in the order of the initial
    /// list: before it, after it, long-term.
    before: Vec<Reference>,
    after: Vec<Reference>,
    long_term: Vec<Reference>,
    /// Reference picture lists of the current slice.
    refs: [Vec<Arc<Picture>>; 2],
    carry: Option<Carry>,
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
    current: Option<Current>,
    stored: Vec<Stored>,
    ready: VecDeque<Arc<Picture>>,
    /// The next picture starts a new sequence: at the start of the stream
    /// and after an end of sequence NAL unit.
    sequence_start: bool,
    /// Leading pictures of the last key frame refer to pictures before it
    /// that are not there.
    skip_leading: bool,
    /// The slices of the current picture are being skipped.
    skipping: bool,
    /// POC of the last picture that others can count from (prevTid0Pic).
    previous_poc: i32,
}

impl Decoder {
    /// Creates a decoder.
    pub fn new(options: Options) -> Decoder {
        Decoder {
            options,
            sps: BTreeMap::new(),
            pps: BTreeMap::new(),
            current: None,
            stored: Vec::new(),
            ready: VecDeque::new(),
            sequence_start: true,
            skip_leading: false,
            skipping: true,
            previous_poc: 0,
        }
    }

    /// Decodes one NAL unit, given without start code or length prefix.
    ///
    /// Decoding starts at the first key frame; slices before it are ignored.
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        let [first, second, payload @ ..] = nal else {
            return Err(Error::Truncated);
        };
        let nal_type = first >> 1 & 63;
        let layer = (first & 1) << 5 | second >> 3;
        if first >> 7 != 0 || second & 7 == 0 {
            return Err(Error::Invalid("NAL unit header"));
        }
        if layer != 0 {
            return Ok(());
        }
        match nal_type {
            0..=9 | BLA_W_LP..=CRA => {
                let base_layer = second & 7 == 1;
                self.slice_segment(nal_type, base_layer, &bits::unescape(payload))
            }
            // Parameter sets, delimiters and prefix SEI messages precede the
            // first slice of a picture.
            32..=39 => {
                self.finish_picture();
                match nal_type {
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
                    36 | 37 => self.sequence_start = true,
                    _ => {}
                }
                Ok(())
            }
            40 => self.suffix_sei(&bits::unescape(payload)),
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
        self.sequence_start = true;
        self.skipping = true;
    }

    /// Returns the next picture in output order, if one is ready.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.ready.pop_front().map(|picture| to_frame(&picture))
    }

    fn slice_segment(&mut self, nal_type: u8, base_layer: bool, data: &[u8]) -> Result<()> {
        let (first, pps_id) = slice::peek_pps_id(nal_type, data)?;
        if first {
            self.finish_picture();
            self.skipping = true;
        } else if self.skipping {
            return Ok(());
        }
        let (sps, pps, previous) = match &self.current {
            Some(current) => {
                if pps_id != current.pps.id {
                    return Err(Error::Invalid("several PPSs in one picture"));
                }
                (current.sps.clone(), current.pps.clone(), current.picture.slices.last())
            }
            None => {
                let pps = self.pps.get(&pps_id).ok_or(Error::Invalid("missing PPS"))?;
                let sps = self.sps.get(&pps.sps_id).ok_or(Error::Invalid("missing SPS"))?;
                (sps.clone(), pps.clone(), None)
            }
        };
        let header = SliceHeader::parse(nal_type, data, &sps, &pps, previous);
        if header.is_err() {
            self.mark_damaged();
        }
        let header = header?;
        if first {
            if !self.start_picture(nal_type, base_layer, &header, sps, pps)? {
                return Ok(());
            }
            self.skipping = false;
        }
        let Some(current) = &mut self.current else { return Ok(()) };
        let result = current.decode_slice(header, data);
        if result.is_err() {
            self.mark_damaged();
        }
        result
    }

    fn mark_damaged(&mut self) {
        if let Some(current) = &mut self.current {
            current.picture.damaged = true;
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
        let key = (BLA_W_LP..=CRA).contains(&nal_type);
        let idr = nal_type == IDR_W_RADL || nal_type == IDR_N_LP;
        let restarts = key && (nal_type != CRA || self.sequence_start);
        if self.sequence_start && !key {
            return Ok(false);
        }
        if sps.width.checked_mul(sps.height).map_or(true, |n| n > self.options.max_pixels) {
            return Err(Error::TooLarge);
        }
        let layout = CtbLayout::new(&sps, &pps)?;
        if key {
            self.skip_leading = restarts;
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

        let mut current = Current {
            layout,
            picture: Picture::new(&sps, poc),
            sps,
            pps,
            before: Vec::new(),
            after: Vec::new(),
            long_term: Vec::new(),
            refs: [Vec::new(), Vec::new()],
            carry: None,
            output: header.pic_output,
        };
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
        if !idr {
            self.reference_picture_set(header, &mut current);
        }
        self.bump(&current.sps, true);
        self.current = Some(current);
        Ok(true)
    }

    /// Marks the stored pictures and collects the references of the current
    /// one (8.3.2). Missing pictures are replaced by grey ones.
    fn reference_picture_set(&mut self, header: &SliceHeader, current: &mut Current) {
        let sps = current.sps.clone();
        let poc = current.picture.poc;
        let mut markings = vec![Marking::Unused; self.stored.len()];
        let mut find = |wanted: i32, mask: i32, marking: Marking| {
            let found = self.stored.iter().position(|s| {
                let usable = match marking {
                    Marking::LongTerm => s.marking != Marking::Unused,
                    _ => s.marking == Marking::ShortTerm,
                };
                usable && s.poc & mask == wanted & mask && s.picture.matches(&sps)
            });
            if let Some(i) = found {
                markings[i] = marking;
            }
            found.map(|i| self.stored[i].picture.clone())
        };
        let mut grey = None;
        let mut missing = false;
        let mut reference = |found: Option<Arc<Picture>>, poc: i32, long_term: bool| {
            let picture = found.unwrap_or_else(|| {
                missing = true;
                grey.get_or_insert_with(|| Arc::new(Picture::grey(&sps, poc))).clone()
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
                current.long_term.push(reference(found, poc, true));
            }
        }
        let sets = &header.short_term_refs;
        for (entries, list) in
            [(&sets.before, &mut current.before), (&sets.after, &mut current.after)]
        {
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
        let used = current.before.iter().chain(&current.after).chain(&current.long_term);
        current.picture.damaged = missing || used.into_iter().any(|r| r.picture.damaged);
    }

    /// Filters the current picture and stores it.
    fn finish_picture(&mut self) {
        let Some(mut current) = self.current.take() else { return };
        deblock::filter(&mut current.picture, &current.sps, &current.pps);
        sao::filter(&mut current.picture, &current.sps, &current.pps, &current.layout);
        current.conceal();
        let mut picture = current.picture;
        picture.release_block_data();
        if picture.hash_expected.is_some() {
            let matches = picture.hash_expected.take().is_some_and(|h| h.matches(&picture));
            picture.hash = if matches { HashCheck::Match } else { HashCheck::Mismatch };
        }
        if current.output {
            for stored in &mut self.stored {
                stored.latency += stored.wanted_for_output as u32;
            }
        }
        self.stored.push(Stored {
            poc: picture.poc,
            picture: Arc::new(picture),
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
        let Some(next) = waiting.min_by_key(|s| s.poc) else { return false };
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
            if let Some(hash) = hash::parse_sei(data, current.picture.planes.len())? {
                // A second hash belongs to a picture that got lost.
                current.picture.hash_expected.get_or_insert(hash);
            }
        }
        Ok(())
    }
}

impl Current {
    fn decode_slice(&mut self, mut header: SliceHeader, data: &[u8]) -> Result<()> {
        if !header.dependent {
            // If this slice fails, dependent ones must not continue the last.
            self.carry = None;
            self.build_lists(&mut header)?;
        }
        self.picture.slices.push(header.clone());
        let carry = SliceDecoder::decode(
            &self.sps,
            &self.pps,
            &self.layout,
            &header,
            &self.refs,
            &mut self.picture,
            data,
            self.carry.take(),
        )?;
        self.carry = Some(carry);
        Ok(())
    }

    /// Constructs the reference picture lists (8.3.4).
    fn build_lists(&mut self, header: &mut SliceHeader) -> Result<()> {
        self.refs = [Vec::new(), Vec::new()];
        if header.slice_type == SliceType::I {
            return Ok(());
        }
        let mut no_backward = true;
        for l in 0..2 {
            let sets = if l == 0 {
                [&self.before, &self.after, &self.long_term]
            } else {
                [&self.after, &self.before, &self.long_term]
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
                self.refs[l].push(reference.picture.clone());
            }
        }
        header.no_backward_refs = no_backward;
        Ok(())
    }

    /// Fills the parts of the picture that no slice covered with those of
    /// the nearest reference picture, or with grey.
    fn conceal(&mut self) {
        let picture = &mut self.picture;
        if !picture.slice_addr.contains(&NOT_DECODED) {
            return;
        }
        picture.damaged = true;
        let poc = picture.poc;
        let references = self.before.iter().chain(&self.after);
        let source = references.min_by_key(|r| r.info.poc.abs_diff(poc)).map(|r| &r.picture);
        for (c, plane) in picture.planes.iter_mut().enumerate() {
            let (sx, sy) = if c == 0 { (1, 1) } else { self.sps.chroma.subsampling() };
            let size = 1usize << self.sps.ctb_log2;
            let (width, height) = (size / sx, size / sy);
            for (ctb, &addr) in picture.slice_addr.iter().enumerate() {
                if addr != NOT_DECODED {
                    continue;
                }
                let x = ctb % picture.width_in_ctbs * width;
                let y = ctb / picture.width_in_ctbs * height;
                let end = (x + width).min(plane.width);
                for row in y..(y + height).min(plane.height) {
                    let range = row * plane.width + x..row * plane.width + end;
                    match source {
                        Some(p) => {
                            plane.data[range.clone()].copy_from_slice(&p.planes[c].data[range]);
                        }
                        None => plane.data[range].fill(1 << (self.sps.bit_depth(c) - 1)),
                    }
                }
            }
        }
    }
}

fn to_frame(picture: &Picture) -> Frame {
    let sps = &*picture.sps;
    let [left, right, top, bottom] = sps.window;
    let width = sps.width - left - right;
    let height = sps.height - top - bottom;
    let planes = picture.planes.iter().enumerate().map(|(c, plane)| {
        let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
        plane.crop(left / sx, top / sy, width / sx, height / sy)
    });
    Frame {
        width,
        height,
        chroma: sps.chroma,
        bit_depth_luma: sps.bit_depth_luma,
        bit_depth_chroma: sps.bit_depth_chroma,
        planes: planes.collect(),
        poc: picture.poc,
        damaged: picture.damaged,
        hash: picture.hash,
        color: sps.color,
        chroma_location: sps.chroma_loc,
    }
}
