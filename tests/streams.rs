//! Compares decoded pictures with the output of other decoders and feeds
//! damaged streams to the decoder. See `tools/make_samples.py` for the origin
//! of the files.

use r265_tracer::{split_annex_b, Decoder, Frame, HashCheck, Options};
use std::path::Path;

fn streams() -> Vec<(String, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "hevc"))
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read(path).unwrap())
        })
        .collect();
    files.sort();
    assert!(!files.is_empty());
    files
}

fn stream(name: &str) -> Vec<u8> {
    streams().into_iter().find(|(n, _)| n == name).unwrap().1
}

/// Decodes NAL units and ignores errors.
fn decode<'a>(nals: impl IntoIterator<Item = &'a [u8]>, options: &Options) -> Vec<Frame> {
    let mut decoder = Decoder::new(options.clone());
    let mut frames = Vec::new();
    for nal in nals {
        let _ = decoder.push_nal(nal);
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    frames
}

fn verifying() -> Options {
    let mut options = Options::default();
    options.verify_hashes = true;
    options
}

fn nal_type(nal: &[u8]) -> u8 {
    nal[0] >> 1 & 63
}

/// FNV-1a over all planes of all frames, as 16-bit little endian samples if
/// there are more than 8 bits.
fn checksum(frames: &[Frame]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |byte: u8| hash = (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
    for frame in frames {
        for &v in frame.planes.iter().flat_map(|p| &p.data) {
            add(v as u8);
            if frame.bit_depth_luma > 8 {
                add((v >> 8) as u8);
            }
        }
    }
    hash
}

#[test]
fn streams_are_bit_exact() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/checksums.txt");
    let checksums = std::fs::read_to_string(path).unwrap();
    for (name, stream) in streams() {
        let mut decoder = Decoder::new(verifying());
        let mut frames = Vec::new();
        for nal in split_annex_b(&stream) {
            decoder.push_nal(nal).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        decoder.flush();
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
        assert!(frames.iter().all(|f| !f.damaged && f.hash != HashCheck::Mismatch), "{name}");
        let line = format!("{name} {} {:016x}", frames.len(), checksum(&frames));
        assert!(checksums.lines().any(|l| l == line), "{name} differs");
    }
}

#[test]
fn hashes_are_compared() {
    let stream = stream("b_frames");
    let frames = decode(split_annex_b(&stream), &verifying());
    assert!(frames.iter().all(|f| f.hash == HashCheck::Match));
    let frames = decode(split_annex_b(&stream), &Options::default());
    assert!(frames.iter().all(|f| f.hash == HashCheck::None));

    // A wrong hash: change the last SEI message of the stream.
    let mut nals: Vec<_> = split_annex_b(&stream).into_iter().map(<[u8]>::to_vec).collect();
    let sei = nals.iter_mut().rfind(|n| nal_type(n) == 40).unwrap();
    sei[8] ^= 0x40;
    let frames = decode(nals.iter().map(|n| &n[..]), &verifying());
    assert_eq!(frames.iter().filter(|f| f.hash == HashCheck::Mismatch).count(), 1);
}

#[test]
fn lost_picture_marks_dependent_ones() {
    let stream = stream("b_frames");
    let nals = split_annex_b(&stream);
    let complete = decode(nals.clone(), &verifying());
    // Drop the second picture in decoding order, which others refer to.
    let lost = nals.iter().enumerate().filter(|(_, n)| nal_type(n) < 32).nth(1).unwrap().0;
    let rest = nals.iter().enumerate().filter(|(i, _)| *i != lost).map(|(_, n)| *n);
    let frames = decode(rest, &verifying());
    assert_eq!(frames.len(), complete.len() - 1);
    assert!(frames.iter().any(|f| f.damaged));
    // Pictures that are not marked must be right.
    assert!(frames.iter().all(|f| f.damaged || f.hash == HashCheck::Match));
}

#[test]
fn lost_slice_is_concealed() {
    let stream = stream("slices");
    let nals = split_annex_b(&stream);
    let complete = decode(nals.clone(), &verifying());
    // A slice that is not the first one of its picture, after the key frame.
    let is_later = |n: &[u8]| nal_type(n) < 10 && n[2] >> 7 == 0;
    let lost = nals.iter().position(|n| is_later(n)).unwrap();
    let rest = nals.iter().enumerate().filter(|(i, _)| *i != lost).map(|(_, n)| *n);
    let frames = decode(rest, &verifying());
    assert_eq!(frames.len(), complete.len());
    assert!(frames.iter().any(|f| f.damaged));
    assert!(frames.iter().all(|f| f.damaged || f.hash == HashCheck::Match));
}

#[test]
fn decoding_starts_at_any_key_frame() {
    let stream = stream("open_gop");
    let nals = split_annex_b(&stream);
    let complete = decode(nals.clone(), &verifying());
    let is_cra = |n: &[u8]| nal_type(n) == 21;
    let keys: Vec<_> = (0..nals.len()).filter(|&i| is_cra(nals[i])).collect();
    assert!(!keys.is_empty());
    for key in keys {
        // Parameter sets, some slices that cannot be decoded, the key frame.
        let sets = nals.iter().filter(|n| (32..35).contains(&nal_type(n))).take(3);
        let from = key.saturating_sub(3);
        let frames = decode(sets.chain(&nals[from..]).copied(), &verifying());
        assert!(!frames.is_empty() && frames.len() < complete.len());
        assert!(frames.iter().all(|f| !f.damaged && f.hash == HashCheck::Match));
        let tail = &complete[complete.len() - frames.len()..];
        assert!(frames.iter().zip(tail).all(|(a, b)| a.planes == b.planes));
    }
}

#[test]
fn decoder_can_be_used_again_after_a_flush() {
    let stream = stream("b_frames");
    let nals = split_annex_b(&stream);
    let expected = decode(nals.clone(), &Options::default());
    let mut decoder = Decoder::new(Options::default());
    // Stop in the middle, as when seeking.
    for nal in &nals[..nals.len() / 2] {
        decoder.push_nal(nal).unwrap();
    }
    decoder.flush();
    while decoder.next_frame().is_some() {}
    for nal in &nals {
        decoder.push_nal(nal).unwrap();
    }
    decoder.flush();
    let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
    assert_eq!(frames, expected);
}

#[test]
fn large_pictures_are_refused() {
    let mut options = Options::default();
    options.max_pixels = 1000;
    assert!(decode(split_annex_b(&stream("b_frames")), &options).is_empty());
}

/// Damaged input may decode to garbage or fail, but must not panic. Debug
/// builds also catch arithmetic overflow here.
///
/// `FUZZ_ROUNDS` sets the number of variants per stream.
#[test]
fn damaged_streams_do_not_panic() {
    let rounds: u64 = std::env::var("FUZZ_ROUNDS").map_or(12, |v| v.parse().expect("FUZZ_ROUNDS"));
    let mut options = Options::default();
    options.max_pixels = 1 << 17;
    let inputs = streams();
    let run = |(name, original): &(String, Vec<u8>)| {
        for round in 0..rounds {
            let mut seed = round << 32 | original.len() as u64;
            let mut random = |n: usize| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize % n
            };
            let mut nals: Vec<_> =
                split_annex_b(original).into_iter().map(<[u8]>::to_vec).collect();
            for _ in 0..1 + random(5) {
                let i = random(nals.len());
                // Headers are small, so hit the start of units more often.
                let len = nals[i].len();
                let reach = if random(2) == 0 { len.min(24) } else { len };
                let at = random(reach);
                match random(8) {
                    0 | 1 => nals[i][at] ^= 1 << random(8),
                    2 | 3 => nals[i][at] = random(256) as u8,
                    4 => nals[i].truncate(at.max(1)),
                    5 if nals.len() > 1 => {
                        nals.remove(i);
                    }
                    6 => {
                        let j = random(nals.len());
                        nals.swap(i, j);
                    }
                    _ => {
                        let copy = nals[i].clone();
                        nals.insert(random(nals.len() + 1), copy);
                    }
                }
            }
            let nals: Vec<_> = nals.iter().map(|n| &n[..]).collect();
            let result = std::panic::catch_unwind(|| decode(nals, &options));
            assert!(result.is_ok(), "{name}, round {round}");
        }
    };
    std::thread::scope(|scope| {
        let run = &run;
        for part in 0..4 {
            let inputs = &inputs;
            scope.spawn(move || inputs.iter().skip(part).step_by(4).for_each(run));
        }
    });
}
