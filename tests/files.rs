//! Reads video files. `tools/make_samples.py` makes them with FFmpeg: the same
//! clip of 24 frames with 25 frames per second, in several kinds of files.

use r265_tracer::{Container, Decoder, Error, Frame, HashCheck, Options, Video};
use std::io::Cursor;
use std::path::Path;

const FILES: [&str; 5] =
    ["clip.mp4", "clip_fragmented.mp4", "clip_rotated.mov", "clip.mkv", "clip_live.mkv"];
/// Nanoseconds per frame.
const STEP: i64 = 40_000_000;

fn file(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)).unwrap()
}

fn open(data: Vec<u8>) -> Result<Video<Cursor<Vec<u8>>>, Error> {
    open_with(data, 1)
}

fn open_with(data: Vec<u8>, threads: usize) -> Result<Video<Cursor<Vec<u8>>>, Error> {
    let mut options = Options::default();
    options.threads = threads;
    options.verify_hashes = true;
    Video::open(Cursor::new(data), options)
}

fn frames(video: &mut Video<Cursor<Vec<u8>>>) -> Vec<Frame> {
    std::iter::from_fn(|| video.next_frame().unwrap()).collect()
}

fn time(frame: &Frame) -> i64 {
    frame.timestamp.unwrap()
}

#[test]
fn all_kinds_of_files_hold_the_same_frames() {
    let mut planes = None;
    for name in FILES {
        let mut video = open(file(name)).unwrap();
        let container = video.container();
        assert_eq!((container.width(), container.height()), (192, 128), "{name}");
        assert_eq!(container.rotation(), if name == "clip_rotated.mov" { 90 } else { 0 });
        // Without an edit list, the reordering of pictures delays them all.
        let start = if name == "clip_fragmented.mp4" { 2 * STEP } else { 0 };
        let duration = (name != "clip_live.mkv").then_some(24 * STEP + start);
        assert_eq!(container.duration(), duration, "{name}");

        let frames = frames(&mut video);
        assert_eq!(frames.len(), 24, "{name}");
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(time(frame), start + i as i64 * STEP, "{name}");
            assert!(!frame.damaged && frame.hash == HashCheck::Match, "{name}, frame {i}");
        }
        let these: Vec<_> = frames.into_iter().map(|f| f.planes).collect();
        assert_eq!(*planes.get_or_insert_with(|| these.clone()), these, "{name}");
    }
}

#[test]
fn orientation_and_pixel_aspect() {
    for name in ["clip_wide.mp4", "clip_wide.mkv"] {
        let video = open(file(name)).unwrap();
        let container = video.container();
        assert_eq!((container.rotation(), container.mirrored()), (90, true), "{name}");
        assert_eq!(container.pixel_aspect(), Some((4, 3)), "{name}");
        assert_eq!(container.dolby_vision(), None);
    }
    let video = open(file("clip_rotated.mov")).unwrap();
    assert!(!video.container().mirrored());
}

#[test]
fn second_view() {
    let mut options = Options::default();
    options.layers = true;
    let mut video = Video::open(Cursor::new(file("clip_stereo.mp4")), options).unwrap();
    let frames = frames(&mut video);
    assert_eq!(frames.len(), 6);
    assert!(frames.iter().all(|f| f.layers.len() == 1 && !f.layers[0].frame.damaged));
}

#[test]
fn dolby_vision_profile() {
    for name in ["clip_dolby.mp4", "clip_dolby.mkv"] {
        let mut video = open(file(name)).unwrap();
        let kind = video.container().dolby_vision().unwrap();
        assert_eq!((kind.profile, kind.compatibility), (8, 1), "{name}");
        assert_eq!((kind.level, kind.enhancement_layer), (1, false), "{name}");
        assert_eq!(frames(&mut video).len(), 24, "{name}");
    }
}

#[test]
fn jumps_are_exact() {
    let names = FILES.into_iter().chain(["clip_cut.mp4"]);
    for (name, threads) in names.flat_map(|name| [(name, 1), (name, 3)]) {
        let mut video = open_with(file(name), threads).unwrap();
        let all = frames(&mut video);
        let last = time(all.last().unwrap());
        // Backwards and to the same place twice.
        for t in (-2..2 * last / STEP + 4).rev().map(|half| half * STEP / 2 + 1) {
            for _ in 0..2 {
                video.seek(t).unwrap();
                let expected = all.iter().rposition(|f| time(f) <= t).unwrap_or(0);
                let next = video.next_frame().unwrap();
                assert_eq!(next.as_ref(), Some(&all[expected]), "{name}, {t}");
            }
        }
        video.seek(last / 2).unwrap();
        let rest = frames(&mut video);
        assert_eq!(rest, all[all.len() - rest.len()..], "{name}");
        assert!(video.next_frame().unwrap().is_none());
    }
}

#[test]
fn cut_pictures_are_not_shown() {
    let mut video = open(file("clip_cut.mp4")).unwrap();
    // The cut is at 0.5 seconds, in the middle of a frame.
    let shown = frames(&mut video);
    assert_eq!(shown.len(), 11);
    assert_eq!(time(&shown[0]), STEP / 2);
    assert!(shown.iter().all(|f| f.hash == HashCheck::Match));
    let mut container = Container::open(Cursor::new(file("clip_cut.mp4"))).unwrap();
    let mut hidden = 0;
    while let Some(packet) = container.next_packet().unwrap() {
        hidden += !container.is_shown(packet.timestamp) as usize;
    }
    assert!(hidden > 0);
}

#[test]
fn packets_work_with_a_decoder() {
    for name in FILES {
        let mut container = Container::open(Cursor::new(file(name))).unwrap();
        container.seek(17 * STEP).unwrap();
        let mut decoder = Decoder::new(Options::default());
        for set in container.parameter_sets() {
            decoder.push_nal(set).unwrap();
        }
        let mut first = true;
        while let Some(packet) = container.next_packet().unwrap() {
            assert!(packet.key || !first, "{name}");
            assert!(!first || (8 * STEP..=17 * STEP).contains(&packet.timestamp), "{name}");
            first = false;
            decoder.set_timestamp(Some(packet.timestamp));
            for nal in packet.nals() {
                decoder.push_nal(nal).unwrap();
            }
        }
        decoder.flush();
        let frame = decoder.next_frame().unwrap();
        assert!(frame.key && !frame.damaged);
    }
}

#[test]
fn wrong_files_are_refused() {
    let error = |data: Vec<u8>| open(data).err().unwrap();
    assert_eq!(error(Vec::new()), Error::Truncated);
    assert_eq!(error(vec![1; 100]), Error::Unsupported("file format"));
    let mut data = file("clip.mp4");
    let codec = data.windows(4).position(|w| w == b"hev1" || w == b"hvc1").unwrap();
    data[codec..codec + 4].copy_from_slice(b"avc1");
    assert_eq!(error(data), Error::Unsupported("file without H.265 video"));
}

/// Files that end early play up to there.
#[test]
fn incomplete_files_play() {
    for name in ["clip_fragmented.mp4", "clip.mkv", "clip_live.mkv"] {
        let mut data = file(name);
        data.truncate(data.len() * 2 / 3);
        let mut video = open(data).unwrap();
        let frames = frames(&mut video);
        assert!((8..24).contains(&frames.len()), "{name}: {}", frames.len());
        assert!(frames.iter().all(|f| f.damaged || f.hash == HashCheck::Match), "{name}");
    }
}

/// Damaged files may give errors or odd frames, but must not panic, hang or
/// take up much memory. `FUZZ_ROUNDS` sets the number of rounds.
#[test]
fn damaged_files_do_not_panic() {
    let rounds = std::env::var("FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(30u64);
    let mut options = Options::default();
    options.max_pixels = 1 << 18;
    let run = |name: &str| {
        let original = file(name);
        // Where the index is, as opposed to the coded pictures.
        let index = original.windows(4).position(|w| w == b"moov").unwrap_or(0);
        for round in 0..rounds {
            let mut seed = round;
            let mut random = |limit: usize| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize % limit
            };
            let mut data = original.clone();
            for _ in 0..1 + round % 6 {
                let end = data.len().min(index + 1500);
                let at =
                    if random(3) == 0 { random(data.len()) } else { index + random(end - index) };
                match random(4) {
                    0 => data[at] ^= 1 << random(8),
                    1 => data[at] = [0, 0x7f, 0x80, 0xff][random(4)],
                    2 => {
                        let end = data.len().min(at + 4);
                        data[at..end].fill([0, 0xff][random(2)]);
                    }
                    _ => {
                        let end = data.len().min(at + 1 + random(8));
                        data.drain(at..end);
                    }
                }
            }
            let Ok(mut video) = Video::open(Cursor::new(data), options.clone()) else { continue };
            for target in [None, Some(12 * STEP), Some(0)] {
                if target.is_some_and(|t| video.seek(t).is_err()) {
                    break;
                }
                // A damaged index can list the same picture many times.
                for _ in 0..100 {
                    if !matches!(video.next_frame(), Ok(Some(_))) {
                        break;
                    }
                }
            }
        }
    };
    std::thread::scope(|scope| {
        let others = ["clip_cut.mp4", "clip_wide.mp4", "clip_wide.mkv", "clip_dolby.mkv"];
        for name in FILES.into_iter().chain(others) {
            let run = &run;
            scope.spawn(move || run(name));
        }
    });
}
