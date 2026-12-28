use crate::container::{Container, Packet};
use crate::decoder::Decoder;
use crate::error::{Error, Result};
use crate::{Frame, Options};
use std::io::{Read, Seek};

/// Decodes the H.265 track of a file. [`Container`] says which
/// formats there are.
///
/// ```no_run
/// let file = std::fs::File::open("video.mp4").unwrap();
/// let mut video = r265_tracer::Video::open(file, r265_tracer::Options::default())?;
/// video.seek(5_000_000_000)?; // 5 seconds
/// while let Some(frame) = video.next_frame()? {
///     println!("{} x {} at {:?} ns", frame.width, frame.height, frame.timestamp);
/// }
/// # Ok::<(), r265_tracer::Error>(())
/// ```
pub struct Video<R> {
    container: Container<R>,
    decoder: Decoder,
    /// Time that a jump is heading for.
    target: Option<i64>,
    /// Latest frame so far that is not later than the target.
    nearest: Option<i64>,
    /// Frame to hand out next, unless a later one is nearer to the target.
    held: Option<Frame>,
    ended: bool,
    any_frame: bool,
    /// First error, in case there is nothing else to report.
    problem: Option<Error>,
}

impl<R: Read + Seek> Video<R> {
    /// Opens a file. The format is recognized by its contents.
    pub fn open(reader: R, options: Options) -> Result<Video<R>> {
        Self::new(Container::open(reader)?, options)
    }

    /// Decodes a file that has been opened already, for example with
    /// [`Container::open_segment`].
    pub fn new(container: Container<R>, options: Options) -> Result<Video<R>> {
        let mut video = Video {
            container,
            decoder: Decoder::new(options),
            target: None,
            nearest: None,
            held: None,
            ended: false,
            any_frame: false,
            problem: None,
        };
        video.push_parameter_sets()?;
        Ok(video)
    }

    /// The file, for its properties.
    pub fn container(&self) -> &Container<R> {
        &self.container
    }

    /// Returns the next frame in the order of presentation, or `None` at the
    /// end. [`Frame::timestamp`] is in nanoseconds.
    ///
    /// Damage in the file is no error as long as there are frames: those that
    /// suffer from it have [`Frame::damaged`] set.
    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        loop {
            if self.target.is_none() {
                if let Some(frame) = self.held.take() {
                    return Ok(Some(frame));
                }
            }
            if let Some(frame) = self.decoder.next_frame() {
                self.any_frame = true;
                let timestamp = frame.timestamp.unwrap_or(0);
                if !self.container.is_shown(timestamp) {
                    continue;
                }
                if self.target.is_some_and(|target| timestamp > target) {
                    self.target = None;
                }
                // Gives way to this frame, and is dropped if still too early.
                let previous = self.held.replace(frame);
                if self.target.is_none() && previous.is_some() {
                    return Ok(previous);
                }
                continue;
            }
            if self.ended {
                if self.held.is_some() {
                    return Ok(self.held.take());
                }
                let problem = self.problem.take().filter(|_| !self.any_frame);
                return problem.map_or(Ok(None), Err);
            }
            self.decode_packet()?;
        }
    }

    /// Goes to the frame that is on the screen at `time`, in nanoseconds: the
    /// next frame is the last one that does not start later.
    ///
    /// This decodes the frames since the key frame before it, except for those
    /// that neither appear nor help others to be decoded. To jump faster
    /// but less exactly, use a [`Container`] and a [`Decoder`].
    pub fn seek(&mut self, time: i64) -> Result<()> {
        self.held = None;
        self.decoder.reset();
        self.container.seek(time)?;
        self.push_parameter_sets()?;
        self.target = Some(time);
        self.nearest = None;
        self.ended = false;
        Ok(())
    }

    fn push_parameter_sets(&mut self) -> Result<()> {
        for set in self.container.parameter_sets() {
            push(&mut self.decoder, set, &mut self.problem)?;
        }
        Ok(())
    }

    /// Whether a frame before the target can be left out: another one is
    /// nearer to the target, and none refers to it.
    fn is_superfluous(&mut self, packet: &Packet) -> bool {
        let time = packet.timestamp;
        if packet.restart {
            self.nearest = None;
        }
        if !self.target.is_some_and(|target| time <= target) || !self.container.is_shown(time) {
            return false;
        }
        if self.nearest.is_some_and(|nearest| time < nearest) {
            // Delimiters, filler and SEI messages do not matter.
            let matters = |nal: &&[u8]| !matches!(nal[0] >> 1 & 63, 35 | 38..=40);
            let mut nals = packet.nals().filter(matters).peekable();
            return nals.peek().is_some() && nals.all(|nal| self.decoder.is_disposable(nal));
        }
        self.nearest = Some(time);
        false
    }

    fn decode_packet(&mut self) -> Result<()> {
        match self.container.next_packet() {
            Ok(Some(packet)) => {
                if self.is_superfluous(&packet) {
                    return Ok(());
                }
                if packet.restart {
                    self.decoder.flush();
                }
                self.decoder.set_timestamp(Some(packet.timestamp));
                for nal in packet.nals() {
                    push(&mut self.decoder, nal, &mut self.problem)?;
                }
                self.decoder.end_picture();
                Ok(())
            }
            Ok(None) => {
                self.decoder.flush();
                self.ended = true;
                Ok(())
            }
            Err(error) => note(Err(error), &mut self.problem),
        }
    }
}

fn push(decoder: &mut Decoder, nal: &[u8], problem: &mut Option<Error>) -> Result<()> {
    match (decoder.push_nal(nal), nal) {
        // The base layer can be shown if there is a problem with others. The
        // set for all layers only matters to those.
        (Err(error), &[first, second, ..]) if first & 1 != 0 || second >> 3 != 0 || first == 64 => {
            problem.get_or_insert(error);
            Ok(())
        }
        (result, _) => note(result, problem),
    }
}

/// Passes on errors that make it pointless to continue and remembers others.
fn note(result: Result<()>, problem: &mut Option<Error>) -> Result<()> {
    match result {
        Err(error @ (Error::Unsupported(_) | Error::TooLarge | Error::Io(_))) => Err(error),
        Err(error) => {
            problem.get_or_insert(error);
            Ok(())
        }
        Ok(()) => Ok(()),
    }
}
