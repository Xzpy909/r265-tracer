//! MP4 and MOV files (ISO/IEC 14496-12 and 14496-15), fragmented ones too.

use crate::container::{pixel_aspect, Config, DolbyVision, Edit, Packet, Track, FIRST_SHOWN};
use crate::error::{Error, Result};
use crate::source::Source;
use std::io::{Read, Seek};

/// Most samples in a track, which bounds the memory for the index. At 60
/// pictures per second this is a week.
const MAX_SAMPLES: usize = 1 << 25;
const MAX_INDEX_BYTES: u64 = 1 << 30;
/// Most parts that a video can be cut into, since each one costs time.
const MAX_PARTS: usize = 1000;

struct Sample {
    offset: u64,
    size: u32,
    key: bool,
    /// Presentation time in units of the track.
    time: i64,
}

pub(crate) struct Mp4 {
    samples: Vec<Sample>,
    parts: Vec<Part>,
    /// Current part, and the next sample in it.
    part: usize,
    next: usize,
}

/// Samples to be decoded one after the other.
struct Part {
    first: usize,
    /// Sample behind the last one.
    end: usize,
    clock: Clock,
    /// How long the part is to be shown, if there are several.
    length: Option<i64>,
}

impl Part {
    /// Time for the picture of a sample.
    fn timestamp(&self, sample: &Sample, index: usize) -> i64 {
        let time = self.clock.nanoseconds(sample.time);
        match self.length {
            // The same time may belong to a picture of another part.
            Some(length) if !(0..length).contains(&(time.saturating_sub(self.clock.delay))) => {
                i64::MIN + index as i64
            }
            _ => time,
        }
    }
}

/// Conversion of the time units of a track to nanoseconds.
#[derive(Clone, Copy)]
struct Clock {
    timescale: u32,
    /// Time in the track where the presentation starts.
    start: i64,
    /// When the presentation starts, in nanoseconds.
    delay: i64,
}

impl Clock {
    fn nanoseconds(&self, time: i64) -> i64 {
        to_nanoseconds(time as i128 - self.start as i128, self.timescale).saturating_add(self.delay)
    }
}

fn to_nanoseconds(time: i128, timescale: u32) -> i64 {
    let value = (time * 1_000_000_000).div_euclid(timescale as i128);
    value.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Big endian fields of a box.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() {
            return Err(Error::Truncated);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn uint(&mut self, bytes: usize) -> Result<u64> {
        Ok(self.bytes(bytes)?.iter().fold(0, |v, &b| v << 8 | b as u64))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(self.uint(4)? as u32)
    }

    /// Reads the version and the flags of a full box.
    fn version(&mut self) -> Result<(u8, u32)> {
        let v = self.u32()?;
        Ok(((v >> 24) as u8, v & 0xff_ffff))
    }

    /// The entries of a table with a 32-bit count, as many as there are.
    fn table(&mut self, entry_size: usize) -> Result<std::slice::ChunksExact<'a, u8>> {
        let count = self.u32()? as usize;
        let size = count.saturating_mul(entry_size).min(self.0.len());
        Ok(self.0[..size].chunks_exact(entry_size))
    }
}

fn be32(data: &[u8]) -> u32 {
    data.iter().take(4).fold(0, |v, &b| v << 8 | b as u32)
}

/// The boxes inside another one, up to the first that is damaged.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let mut fields = Fields(data);
        let size = fields.u32().ok()?;
        let kind = fields.bytes(4).ok()?.try_into().ok()?;
        let size = match size {
            0 => data.len(),
            1 => usize::try_from(fields.uint(8).ok()?).ok()?,
            _ => size as usize,
        };
        let header = data.len() - fields.0.len();
        let body = data.get(header..size)?;
        data = &data[size..];
        Some((kind, body))
    })
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _)| k == kind).map(|(_, body)| body)
}

fn required<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<&'a [u8]> {
    child(data, kind).ok_or(Error::Invalid("missing MP4 box"))
}

/// Values that samples of fragments have unless told otherwise.
#[derive(Clone, Copy, Default)]
struct Defaults {
    duration: u32,
    size: u32,
    flags: u32,
}

/// What stays the same for all fragments of the track.
struct Fragments {
    track_id: u32,
    defaults: Defaults,
    /// Decoding time of the next sample.
    time: i64,
    /// Duration of the last sample, if there are any fragments.
    last_duration: Option<u32>,
}

/// A track whose samples may not all be known yet.
struct Opened {
    samples: Vec<Sample>,
    clock: Clock,
    parts: Vec<Cut>,
    track: Track,
    fragments: Fragments,
}

/// One of several parts of the track that are shown one after the other.
struct Cut {
    clock: Clock,
    /// In nanoseconds.
    length: i64,
}

/// Whether the first bytes of a file look like this format.
pub(crate) fn detect(start: &[u8; 12]) -> bool {
    let kinds: [&[u8; 4]; 12] = [
        b"ftyp", b"moov", b"styp", b"mdat", b"free", b"skip", b"wide", b"pnot", b"moof", b"sidx",
        b"emsg", b"prft",
    ];
    kinds.iter().any(|kind| start[4..8] == kind[..])
}

/// Opens a file. The index can come from another one, `start`, if this is only
/// a segment of a video.
pub(crate) fn open<R: Read + Seek>(
    src: &mut Source<R>,
    start: Option<&[u8]>,
) -> Result<(Mp4, Track)> {
    let mut opened = None;
    if let Some(start) = start {
        scan(&mut Source::new(std::io::Cursor::new(start))?, &mut opened)?;
        if let Some(opened) = &mut opened {
            // Samples in that file are not in this one.
            opened.samples.clear();
        }
    }
    let is_segment = scan(src, &mut opened)?;
    let Some(Opened { samples, clock, parts, mut track, fragments }) = opened else {
        return Err(match is_segment {
            true => Error::Unsupported("segment without the start of the video"),
            false => Error::Invalid("MP4 file without an index"),
        });
    };
    // The header only counts what comes before the fragments.
    if let (Some(duration), true) = (fragments.last_duration, parts.is_empty()) {
        let last = samples.iter().map(|s| s.time).max();
        track.duration = last.map(|time| clock.nanoseconds(time.saturating_add(duration as i64)));
    }
    let mut parts: Vec<_> = parts.iter().filter_map(|cut| cut.find(&samples)).collect();
    if parts.is_empty() {
        parts.push(Part { first: 0, end: samples.len(), clock, length: None });
    }
    let next = parts[0].first;
    Ok((Mp4 { samples, parts, part: 0, next }, track))
}

impl Cut {
    /// Finds the samples to be decoded. `None` if there is nothing to show.
    fn find(&self, samples: &[Sample]) -> Option<Part> {
        let part = Part { first: 0, end: 0, clock: self.clock, length: Some(self.length) };
        let shown = |s: &Sample| part.timestamp(s, 0) >= FIRST_SHOWN;
        let end = samples.iter().rposition(shown)? + 1;
        let start = |s: &Sample| s.key && s.time <= self.clock.start;
        let first = samples[..end].iter().rposition(start).unwrap_or(0);
        Some(Part { first, end, ..part })
    }
}

/// Reads the boxes of a file. Returns whether there are any fragments.
fn scan<R: Read + Seek>(src: &mut Source<R>, opened: &mut Option<Opened>) -> Result<bool> {
    let mut any_fragment = false;
    while src.left() >= 8 {
        let start = src.pos();
        let header: [u8; 8] = src.array()?;
        let size = match be32(&header) {
            0 => src.len() - start,
            1 => {
                let Ok(size) = src.array().map(u64::from_be_bytes) else { break };
                size
            }
            size => size as u64,
        };
        let kind = &header[4..];
        let head = src.pos() - start;
        // The end of a file that has not been copied completely is missing.
        let Some(body) = size.checked_sub(head).filter(|&b| b <= src.left()) else { break };
        if (kind == b"moov" || kind == b"moof") && body > MAX_INDEX_BYTES {
            return Err(Error::TooLarge);
        }
        if kind == b"moov" && opened.is_none() {
            *opened = Some(movie(&src.bytes(body)?, src.len())?);
        } else if kind == b"moof" {
            any_fragment = true;
            if let Some(Opened { fragments, samples, .. }) = opened {
                // A damaged fragment does not affect the others.
                let _ = fragment(&src.bytes(body)?, start, src.len(), fragments, samples);
            }
        }
        src.seek(start + size)?;
    }
    Ok(any_fragment)
}

/// Reads moov.
fn movie(data: &[u8], file_len: u64) -> Result<Opened> {
    let mut problem = Error::Unsupported("file without H.265 video");
    let mut best = None;
    for (kind, trak) in boxes(data) {
        if kind != *b"trak" {
            continue;
        }
        match read_track(trak, data, file_len) {
            Ok(Some((enabled, result))) => {
                if enabled {
                    return Ok(result);
                }
                best.get_or_insert(result);
            }
            Ok(None) => {}
            Err(error) => problem = error,
        }
    }
    best.ok_or(problem)
}

/// Reads a track and whether it is enabled. `None` if it is no H.265 video.
fn read_track(trak: &[u8], moov: &[u8], file_len: u64) -> Result<Option<(bool, Opened)>> {
    let mdia = required(trak, b"mdia")?;
    let handler = required(mdia, b"hdlr")?;
    if handler.get(8..12) != Some(b"vide") {
        return Ok(None);
    }
    let table = required(required(mdia, b"minf")?, b"stbl")?;
    let Some(description) = sample_description(required(table, b"stsd")?)? else { return Ok(None) };

    let (timescale, duration) = time_header(required(mdia, b"mdhd")?)?;
    let movie_timescale = child(moov, b"mvhd").and_then(|b| time_header(b).ok()).map_or(1, |t| t.0);
    let header = TrackHeader::parse(required(trak, b"tkhd")?)?;

    let mut clock = Clock { timescale, start: 0, delay: 0 };
    let mut edit = None;
    let mut parts = Vec::new();
    if let Some(list) = child(trak, b"edts").and_then(|b| child(b, b"elst")) {
        (edit, parts) = edit_list(list, movie_timescale, &mut clock)?;
    }
    let mut duration = duration.map(|d| to_nanoseconds(d as i128, timescale));
    if let Some(Edit { end: Some(end), .. }) = edit {
        duration = Some(end);
    }
    if let Some(cut) = parts.last() {
        duration = Some(cut.clock.delay.saturating_add(cut.length));
    }
    let track = Track {
        config: description.config,
        width: header.width,
        height: header.height,
        rotation: header.rotation,
        mirrored: header.mirrored,
        pixel_aspect: description.pixel_aspect,
        dolby_vision: description.dolby_vision,
        duration,
        edit,
        origin: 0,
    };

    let mut defaults = Defaults::default();
    for (kind, body) in child(moov, b"mvex").into_iter().flat_map(boxes) {
        let mut f = Fields(body);
        if kind == *b"trex" && body.len() >= 24 {
            f.version()?;
            if f.u32()? == header.id {
                f.u32()?;
                defaults = Defaults { duration: f.u32()?, size: f.u32()?, flags: f.u32()? };
            }
        }
    }
    let (samples, time) = sample_table(table, file_len)?;
    let fragments = Fragments { track_id: header.id, defaults, time, last_duration: None };
    Ok(Some((header.enabled, Opened { samples, clock, parts, track, fragments })))
}

/// Timescale and duration of mvhd or mdhd.
fn time_header(data: &[u8]) -> Result<(u32, Option<u64>)> {
    let mut f = Fields(data);
    let long = f.version()?.0 == 1;
    f.bytes(if long { 16 } else { 8 })?;
    let timescale = f.u32()?;
    if timescale == 0 {
        return Err(Error::Invalid("MP4 timescale"));
    }
    let (duration, unknown) =
        if long { (f.uint(8)?, u64::MAX) } else { (f.uint(4)?, u32::MAX as u64) };
    Ok((timescale, Some(duration).filter(|&d| d != 0 && d != unknown)))
}

struct TrackHeader {
    id: u32,
    enabled: bool,
    rotation: u16,
    mirrored: bool,
    width: u32,
    height: u32,
}

impl TrackHeader {
    fn parse(data: &[u8]) -> Result<TrackHeader> {
        let mut f = Fields(data);
        let (version, flags) = f.version()?;
        let time_size = if version == 1 { 8 } else { 4 };
        f.bytes(2 * time_size)?;
        let id = f.u32()?;
        f.bytes(4 + time_size + 16)?;
        let mut matrix = [0i32; 9];
        for v in &mut matrix {
            *v = f.u32()? as i32;
        }
        let [a, b, _, c, d, ..] = matrix.map(i32::signum);
        // A mirrored picture is mirrored first and then rotated.
        let mirrored = a * d - b * c < 0;
        let (a, b) = if mirrored { (-a, -b) } else { (a, b) };
        let rotation = match (a, b, c, d) {
            (0, 1, -1, 0) => 90,
            (-1, 0, 0, -1) => 180,
            (0, -1, 1, 0) => 270,
            _ => 0,
        };
        let (width, height) = (f.u32()? >> 16, f.u32()? >> 16);
        Ok(TrackHeader { id, enabled: flags & 1 != 0, rotation, mirrored, width, height })
    }
}

struct Description {
    config: Config,
    pixel_aspect: Option<(u32, u32)>,
    dolby_vision: Option<DolbyVision>,
}

/// Reads stsd. `None` if it describes something else than H.265.
fn sample_description(data: &[u8]) -> Result<Option<Description>> {
    let entries = data.get(8..).ok_or(Error::Truncated)?;
    for (kind, entry) in boxes(entries) {
        match &kind {
            b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => {
                // The fields of a visual sample entry take 78 bytes.
                let inner = entry.get(78..).ok_or(Error::Truncated)?;
                let mut config = Config::parse(required(inner, b"hvcC")?)?;
                if let Some(layers) = child(inner, b"lhvC") {
                    // The base layer does not need these.
                    let _ = config.add_layers(layers);
                }
                let number = |b: &[u8]| be32(b) as u64;
                let pixel = child(inner, b"pasp").filter(|b| b.len() >= 8);
                let dolby_vision = [b"dvcC", b"dvvC", b"dvwC"];
                let dolby_vision = dolby_vision.iter().find_map(|kind| child(inner, kind));
                return Ok(Some(Description {
                    config,
                    pixel_aspect: pixel.and_then(|b| pixel_aspect(number(b), number(&b[4..]))),
                    dolby_vision: dolby_vision.and_then(DolbyVision::parse),
                }));
            }
            b"encv" => return Err(Error::Unsupported("encrypted video")),
            _ => {}
        }
    }
    Ok(None)
}

/// Reads elst: gaps and parts of the track to present. A single part becomes an
/// [`Edit`]; the list of parts is empty then.
fn edit_list(
    data: &[u8],
    movie_timescale: u32,
    clock: &mut Clock,
) -> Result<(Option<Edit>, Vec<Cut>)> {
    let mut f = Fields(data);
    let size = if f.version()?.0 == 1 { 8 } else { 4 };
    let convert = |time: i128| to_nanoseconds(time, movie_timescale);
    // Time since the start of the presentation, and the parts with that time.
    let mut now = 0i128;
    let mut parts = Vec::new();
    for entry in f.table(2 * size + 4)? {
        let mut f = Fields(entry);
        let duration = f.uint(size)?;
        let time = f.uint(size)?;
        let time = if size == 8 { time as i64 } else { time as u32 as i32 as i64 };
        // The rate 0 holds a picture, which stays on the screen in a gap, too.
        if time >= 0 && (f.uint(4)? != 0 || parts.is_empty()) {
            parts.push((now, time, duration));
        }
        now += duration as i128;
    }
    let Some(&(delay, start, duration)) = parts.first() else { return Ok((None, Vec::new())) };
    *clock = Clock { start, delay: convert(delay), ..*clock };
    if parts.len() == 1 {
        let end = (duration != 0).then(|| convert(delay + duration as i128));
        return Ok((Some(Edit { start: clock.delay, end }), Vec::new()));
    }
    if parts.len() > MAX_PARTS {
        // Show everything from the first part on.
        return Ok((Some(Edit { start: clock.delay, end: None }), Vec::new()));
    }
    let cut = |&(delay, start, duration): &(i128, i64, u64)| Cut {
        clock: Clock { start, delay: convert(delay), ..*clock },
        length: if duration == 0 { i64::MAX } else { convert(duration as i128) },
    };
    let cuts = parts.iter().map(cut).collect();
    Ok((None, cuts))
}

/// Combines the tables of stbl. Returns the samples and the decoding time
/// after the last one.
fn sample_table(table: &[u8], file_len: u64) -> Result<(Vec<Sample>, i64)> {
    let mut sizes: Box<dyn Iterator<Item = u32>> = if let Some(body) = child(table, b"stsz") {
        let mut f = Fields(body);
        f.version()?;
        match f.u32()? {
            0 => Box::new(f.table(4)?.map(be32)),
            size => Box::new(std::iter::repeat(size).take(f.u32()? as usize)),
        }
    } else {
        let mut f = Fields(required(table, b"stz2")?);
        f.version()?;
        match f.u32()? {
            4 => {
                let count = f.u32()? as usize;
                let nibbles = f.0.iter().flat_map(|&b| [b as u32 >> 4, b as u32 & 15]);
                Box::new(nibbles.take(count))
            }
            8 => Box::new(f.table(1)?.map(|b| b[0] as u32)),
            16 => Box::new(f.table(2)?.map(|b| (b[0] as u32) << 8 | b[1] as u32)),
            _ => return Err(Error::Invalid("MP4 sample sizes")),
        }
    };
    let runs = |kind: &[u8; 4]| -> Result<_> {
        let Some(body) = child(table, kind) else { return Ok(None) };
        let mut f = Fields(body);
        f.version()?;
        let entries = f.table(8)?.map(|e| (be32(e), be32(&e[4..])));
        Ok(Some(entries.flat_map(|(count, v)| std::iter::repeat(v).take(count as usize))))
    };
    let mut durations = runs(b"stts")?.ok_or(Error::Invalid("missing MP4 box"))?;
    let mut offsets = runs(b"ctts")?;
    let sync = match child(table, b"stss") {
        Some(body) => {
            let mut f = Fields(body);
            f.version()?;
            Some(f.table(4)?.map(be32))
        }
        None => None,
    };
    let all_sync = sync.is_none();
    let mut sync = sync.into_iter().flatten().peekable();

    let long = child(table, b"co64");
    let mut f = Fields(long.map_or_else(|| required(table, b"stco"), Ok)?);
    f.version()?;
    let chunks = f.table(if long.is_some() { 8 } else { 4 })?;
    let mut f = Fields(required(table, b"stsc")?);
    f.version()?;
    let mut groups = f.table(12)?.map(|e| (be32(e), be32(&e[4..]))).peekable();

    let mut samples = Vec::new();
    let mut time = 0i64;
    let mut duration = 0;
    let mut per_chunk = 0;
    'chunks: for (index, chunk) in chunks.enumerate() {
        while let Some((_, count)) = groups.next_if(|(first, _)| *first as usize <= index + 1) {
            per_chunk = count;
        }
        let mut offset = Fields(chunk).uint(chunk.len())?;
        for _ in 0..per_chunk {
            let Some(size) = sizes.next() else { break 'chunks };
            check_count(&samples, file_len)?;
            let number = samples.len() as u32 + 1;
            while sync.next_if(|&s| s < number).is_some() {}
            let key = all_sync || sync.peek() == Some(&number);
            let shift = offsets.as_mut().and_then(|o| o.next()).unwrap_or(0) as i32;
            samples.push(Sample { offset, size, key, time: time + shift as i64 });
            duration = durations.next().unwrap_or(duration);
            time += duration as i64;
            offset = offset.saturating_add(size as u64);
        }
    }
    Ok((samples, time))
}

/// Refuses more samples than there can be, before they take up memory.
fn check_count(samples: &[Sample], file_len: u64) -> Result<()> {
    if samples.len() as u64 >= file_len {
        return Err(Error::Invalid("MP4 sample table"));
    }
    if samples.len() == MAX_SAMPLES {
        return Err(Error::TooLarge);
    }
    Ok(())
}

/// Adds the samples of a moof box that starts at `start`.
fn fragment(
    data: &[u8],
    start: u64,
    file_len: u64,
    fragments: &mut Fragments,
    samples: &mut Vec<Sample>,
) -> Result<()> {
    // Without other information, data follows that of the previous track.
    let mut end = start;
    for (kind, traf) in boxes(data) {
        if kind != *b"traf" {
            continue;
        }
        let mut f = Fields(required(traf, b"tfhd")?);
        let (_, flags) = f.version()?;
        let ours = f.u32()? == fragments.track_id;
        let mut defaults = fragments.defaults;
        let mut base = if flags & 0x2_0000 != 0 { start } else { end };
        if flags & 1 != 0 {
            base = f.uint(8)?;
        }
        if flags & 2 != 0 {
            f.u32()?;
        }
        if flags & 8 != 0 {
            defaults.duration = f.u32()?;
        }
        if flags & 0x10 != 0 {
            defaults.size = f.u32()?;
        }
        if flags & 0x20 != 0 {
            defaults.flags = f.u32()?;
        }
        let mut time = fragments.time;
        if let Some(body) = child(traf, b"tfdt") {
            let mut f = Fields(body);
            let size = if f.version()?.0 == 1 { 8 } else { 4 };
            time = f.uint(size)? as i64;
        }
        end = base;
        for (kind, run) in boxes(traf) {
            if kind != *b"trun" {
                continue;
            }
            let mut f = Fields(run);
            let (_, flags) = f.version()?;
            let count = f.u32()?;
            if flags & 1 != 0 {
                end = base.wrapping_add_signed(f.u32()? as i32 as i64);
            }
            let first_flags = if flags & 4 != 0 { Some(f.u32()?) } else { None };
            for i in 0..count {
                let mut value = |flag: u32, default: u32| {
                    if flags & flag != 0 {
                        f.u32()
                    } else {
                        Ok(default)
                    }
                };
                let duration = value(0x100, defaults.duration)?;
                let size = value(0x200, defaults.size)?;
                let sample_flags = value(0x400, defaults.flags)?;
                let shift = value(0x800, 0)? as i32;
                let sample_flags = first_flags.filter(|_| i == 0).unwrap_or(sample_flags);
                if end > file_len {
                    return Err(Error::Truncated);
                }
                if ours {
                    check_count(samples, file_len)?;
                    fragments.last_duration = Some(duration);
                    samples.push(Sample {
                        offset: end,
                        size,
                        key: sample_flags & 0x1_0000 == 0,
                        time: time.saturating_add(shift as i64),
                    });
                    time = time.saturating_add(duration as i64);
                }
                end = end.saturating_add(size as u64);
            }
        }
        if ours {
            fragments.time = time;
        }
    }
    Ok(())
}

impl Mp4 {
    pub fn next_packet<R: Read + Seek>(&mut self, src: &mut Source<R>) -> Result<Option<Packet>> {
        let mut restart = false;
        if self.next >= self.parts[self.part].end {
            let Some(part) = self.parts.get(self.part + 1) else { return Ok(None) };
            self.part += 1;
            self.next = part.first;
            restart = true;
        }
        let Some(sample) = self.samples.get(self.next) else { return Ok(None) };
        let timestamp = self.parts[self.part].timestamp(sample, self.next);
        self.next += 1;
        if sample.offset > src.len() {
            return Err(Error::Truncated);
        }
        src.seek(sample.offset)?;
        let data = src.bytes(sample.size as u64)?;
        Ok(Some(Packet::new(data, timestamp, sample.key).restarting(restart)))
    }

    /// Goes to the last key frame at or before `time`, or else the first one.
    pub fn seek(&mut self, time: i64) {
        self.part = self.parts.iter().rposition(|p| p.clock.delay <= time).unwrap_or(0);
        let Part { first, end, clock, .. } = self.parts[self.part];
        let samples = self.samples.iter().enumerate().take(end).skip(first);
        let keys = || samples.clone().filter(|(_, s)| s.key);
        let before = keys().filter(|(_, s)| clock.nanoseconds(s.time) <= time);
        let found = before.max_by_key(|(_, s)| s.time).or_else(|| keys().next());
        self.next = found.map_or(first, |(index, _)| index);
    }
}
