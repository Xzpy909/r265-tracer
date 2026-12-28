//! Compares decoded pictures with the output of other decoders and feeds
//! damaged streams to the decoder. See `tools/make_samples.py` for the origin
//! of the files.

use r265_tracer::{
    split_annex_b, starts_key_frame, Decoder, Error, Eye, Frame, HashCheck, Hdr, LayerKind,
    Options, Scan,
};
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

/// Decodes NAL units and ignores errors. Also checks that the number of
/// threads makes no difference.
fn decode<'a>(nals: impl IntoIterator<Item = &'a [u8]>, options: &Options) -> Vec<Frame> {
    let nals: Vec<_> = nals.into_iter().collect();
    let frames = decode_once(&nals, options);
    let parallel = decode_once(&nals, &with_threads(options, 3));
    assert_eq!(frames.len(), parallel.len());
    for (i, (a, b)) in frames.iter().zip(&parallel).enumerate() {
        assert!(a == b, "frame {i} is different with threads");
    }
    frames
}

fn with_threads(options: &Options, threads: usize) -> Options {
    let mut options = options.clone();
    options.threads = threads;
    options
}

fn decode_once(nals: &[&[u8]], options: &Options) -> Vec<Frame> {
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

fn all_layers() -> Options {
    let mut options = verifying();
    options.layers = true;
    options
}

#[test]
fn layers_are_bit_exact() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/layers.txt");
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let name = line.split(' ').next().unwrap();
        let stream = stream(name);
        let frames = decode(split_annex_b(&stream), &all_layers());
        let mut layers = Vec::new();
        for frame in &frames {
            let pictures = match &frame.layers[..] {
                // The stream changes to the other layer at picture 4.
                [] if name == "switch" && frame.poc < 4 => continue,
                [] if name == "switch" && frame.layer == 1 => vec![frame.clone()],
                higher => {
                    let ids: Vec<_> = higher.iter().map(|l| (l.id, l.frame.layer)).collect();
                    let expected: &[_] =
                        if name == "depth" { &[(1, 1), (2, 2), (3, 3)] } else { &[(1, 1)] };
                    assert_eq!((frame.layer, &ids[..]), (0, expected), "{name}");
                    higher.iter().map(|layer| layer.frame.clone()).collect()
                }
            };
            for (i, mut picture) in pictures.into_iter().enumerate() {
                assert_eq!(picture.poc, frame.poc);
                assert!(!picture.damaged && picture.hash != HashCheck::Mismatch, "{name}");
                let kind = frame.layers.get(i).map(|layer| layer.kind);
                if matches!(kind, Some(LayerKind::Alpha(_) | LayerKind::Depth)) {
                    picture.planes.truncate(1);
                }
                layers.push(picture);
            }
        }
        assert!(frames.windows(2).all(|f| f[0].poc < f[1].poc), "{name}");
        assert_eq!(line, format!("{name} 1 {} {:016x}", layers.len(), checksum(&layers)));
        // The base layer does not depend on the others.
        let base = decode(split_annex_b(&stream), &verifying());
        assert!(base.iter().all(|f| f.layers.is_empty()));
        let frames: Vec<_> = frames.into_iter().filter(|f| f.layer == 0).collect();
        assert_eq!(checksum(&base), checksum(&frames), "{name}");
    }
}

#[test]
fn meaning_of_layers() {
    let frames = decode(split_annex_b(&stream("alpha")), &all_layers());
    let LayerKind::Alpha(info) = frames[0].layers[0].kind else { panic!("no alpha") };
    assert_eq!((info.premultiplied, info.transparent, info.opaque), (Some(false), 0, 255));

    let frames = decode(split_annex_b(&stream("stereo")), &all_layers());
    for frame in &frames {
        let layer = &frame.layers[0];
        assert_eq!((layer.kind, layer.view), (LayerKind::View, 0));
        assert_eq!((frame.eye, layer.frame.eye), (Some(Eye::Left), Some(Eye::Right)));
    }

    let frames = decode(split_annex_b(&stream("gamut")), &all_layers());
    for frame in &frames {
        let layer = &frame.layers[0];
        assert_eq!(layer.kind, LayerKind::Enhancement);
        assert_eq!((frame.width, frame.height, frame.bit_depth_luma), (64, 48, 8));
        let larger = &layer.frame;
        assert_eq!((larger.width, larger.height, larger.bit_depth_luma), (128, 96, 10));
    }
}

/// Two views, each with a depth map.
#[test]
fn depth_maps() {
    let frames = decode(split_annex_b(&stream("depth")), &all_layers());
    for frame in &frames {
        let layers: Vec<_> = frame.layers.iter().map(|l| (l.kind, l.view)).collect();
        let expected = [(LayerKind::Depth, 1), (LayerKind::View, 0), (LayerKind::Depth, 0)];
        assert_eq!(layers, expected);
        // The ball is nearer than the wall.
        for map in [&frame.layers[0], &frame.layers[2]] {
            let plane = &map.frame.planes[0];
            let at = |x: usize, y: usize| plane.data[y * plane.width + x];
            let ball = 44 + 5 * frame.poc as usize;
            assert!(at(ball, 44 + 2 * frame.poc as usize) > at(2, 2) + 100);
        }
    }
}

/// A lost picture of a higher layer must not affect the base layer.
#[test]
fn damage_in_a_layer() {
    let stream = stream("stereo");
    let mut lost = 0;
    let nals = split_annex_b(&stream).into_iter().filter(|nal| {
        let second_view = nal_type(nal) < 32 && nal[1] >> 3 == 1;
        lost += second_view as u32;
        !(second_view && lost == 2)
    });
    let frames = decode(nals, &all_layers());
    assert_eq!(frames.len(), 6);
    assert!(frames.iter().all(|f| !f.damaged && f.hash == HashCheck::Match));
    assert_eq!(frames.iter().filter(|f| f.layers.is_empty()).count(), 1);
    assert!(frames.iter().flat_map(|f| &f.layers).any(|l| l.frame.damaged));
    assert!(frames.iter().flat_map(|f| &f.layers).any(|l| !l.frame.damaged));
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

#[test]
fn picture_without_its_first_slice_is_kept() {
    let stream = stream("slices");
    let nals = split_annex_b(&stream);
    let complete = decode(nals.clone(), &verifying());
    let lost = nals.iter().position(|n| nal_type(n) < 10 && n[2] >> 7 == 1).unwrap();
    let rest = nals.iter().enumerate().filter(|(i, _)| *i != lost).map(|(_, n)| *n);
    let frames = decode(rest, &verifying());
    assert_eq!(frames.len(), complete.len());
    assert!(frames[1].damaged);
    assert!(frames.iter().all(|f| f.damaged || f.hash == HashCheck::Match));
}

/// Whatever gets lost, frames that are not marked must be right.
#[test]
fn losses_never_go_unnoticed() {
    for name in ["b_frames", "low_delay_p", "slices", "open_gop", "weighted", "refresh"] {
        let stream = stream(name);
        let nals = split_annex_b(&stream);
        for round in 0..60u64 {
            let mut seed = round;
            let mut lost = |nal: &[u8]| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                nal_type(nal) < 32 && (seed >> 33) % 100 < 1 + round / 2
            };
            let rest: Vec<_> = nals.iter().copied().filter(|n| !lost(n)).collect();
            for f in decode(rest, &verifying()) {
                assert!(f.damaged || f.hash == HashCheck::Match, "{name}, {round}, POC {}", f.poc);
            }
        }
    }
}

/// An SEI message that promises right pictures from `distance` pictures on.
fn recovery_point(distance: u32) -> Vec<u8> {
    // se(v), then exact_match_flag, broken_link_flag and the alignment.
    let code = 2 * distance;
    let length = 32 - code.leading_zeros();
    let bits = 2 * length - 1 + 3;
    let value = (code << 3 | 0b101) << (32 - bits);
    let size = bits.div_ceil(8) as usize;
    [&[39 << 1, 1, 6, size as u8], &value.to_be_bytes()[..size], &[0x80]].concat()
}

#[test]
fn decoding_starts_at_a_recovery_point() {
    // The picture is refreshed column by column. Started in the middle, all
    // samples are right from the 15th picture on.
    const DISTANCE: u32 = 16;
    let stream = stream("refresh");
    let nals = split_annex_b(&stream);
    let sets: Vec<_> = (0..nals.len()).filter(|&i| nal_type(nals[i]) == 32).collect();
    let from = sets[1];
    let slice = (from..nals.len()).find(|&i| nal_type(nals[i]) < 32).unwrap();
    assert!(decode(nals[from..].to_vec(), &verifying()).is_empty());

    let message = recovery_point(DISTANCE);
    let mut with_message = nals[from..].to_vec();
    with_message.insert(slice - from, &message);
    let frames = decode(with_message, &verifying());
    assert_eq!(frames.len(), nals[from..].iter().filter(|n| nal_type(n) < 32).count());
    let first_poc = frames[0].poc;
    for f in &frames {
        assert_eq!(f.damaged, f.poc < first_poc + DISTANCE as i32, "POC {}", f.poc);
        assert!(f.damaged || f.hash == HashCheck::Match, "POC {}", f.poc);
    }

    // Without the message there is no way to tell when the pictures are right.
    let mut options = verifying();
    options.start_anywhere = true;
    let frames = decode(nals[from..].to_vec(), &options);
    assert!(frames.iter().all(|f| f.damaged));
    assert_eq!(frames.last().unwrap().hash, HashCheck::Match);
}

#[test]
fn timestamps_follow_the_pictures() {
    let stream = stream("b_frames");
    let mut decoder = Decoder::new(Options::default());
    let mut frames = Vec::new();
    let mut number = 0;
    for nal in split_annex_b(&stream) {
        if nal_type(nal) < 32 {
            decoder.set_timestamp(Some(number));
            number += 1;
        }
        decoder.push_nal(nal).unwrap();
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    // Timestamps here count in decoding order, frames come in output order.
    let mut times: Vec<_> = frames.iter().map(|f| f.timestamp.unwrap()).collect();
    assert!(!times.windows(2).all(|t| t[0] < t[1]));
    times.sort();
    assert!(times.into_iter().eq(0..number));
    assert!(frames[0].key && frames[1..].iter().all(|f| !f.key));
}

#[test]
fn hdr_metadata() {
    let stream = stream("hdr");
    let mut nals = split_annex_b(&stream);
    let check = |hdr: &Hdr| {
        let display = hdr.mastering_display.unwrap();
        assert_eq!(display.primaries, [(34000, 16000), (13250, 34500), (7500, 3000)]);
        assert_eq!(display.white_point, (15635, 16450));
        assert_eq!((display.max_luminance, display.min_luminance), (10_000_000, 50));
        let light = hdr.content_light.unwrap();
        assert_eq!((light.max_content, light.max_average), (1000, 400));
    };
    let frames = decode(nals.clone(), &Options::default());
    assert_eq!(frames.len(), 6);
    for frame in &frames {
        check(&frame.hdr);
        assert_eq!(frame.hdr.preferred_transfer, None);
        let color = frame.color.unwrap();
        assert_eq!((color.primaries, color.transfer, color.matrix), (9, 16, 9));
    }

    // Metadata end with the sequence they belong to. The second key frame
    // gets a preferred transfer function only.
    let key = nals.iter().rposition(|n| starts_key_frame(n)).unwrap();
    let transfer = [39 << 1, 1, 147, 1, 18, 0x80];
    let keep = nals[..key].iter().rposition(|n| nal_type(n) < 32).unwrap();
    let mut index = 0;
    nals.retain(|n| {
        index += 1;
        index <= keep + 1 || nal_type(n) != 39
    });
    let key = nals.iter().rposition(|n| starts_key_frame(n)).unwrap();
    nals.insert(key, &transfer);
    let frames = decode(nals, &Options::default());
    check(&frames[2].hdr);
    let mut expected = Hdr::default();
    expected.preferred_transfer = Some(18);
    assert!(frames[3..].iter().all(|f| f.hdr == expected));
}

#[test]
fn fields_and_pixel_aspect() {
    let frames = decode(split_annex_b(&stream("fields")), &Options::default());
    assert_eq!(frames.len(), 6);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.scan, [Scan::BottomField, Scan::TopField][i % 2]);
        assert_eq!(frame.pixel_aspect, Some((4, 3)));
    }
    let frames = decode(split_annex_b(&stream("main10")), &Options::default());
    assert!(frames.iter().all(|f| f.scan == Scan::Frame && f.pixel_aspect != Some((4, 3))));
}

/// Metadata for single pictures must stay with their picture, although the
/// order of output is different.
#[test]
fn metadata_of_single_pictures() {
    let stream = stream("b_frames");
    let mut nals: Vec<Vec<u8>> = Vec::new();
    let mut number = 0;
    let mut count = 0;
    for nal in split_annex_b(&stream) {
        if nal_type(nal) >= 32 {
            nals.push(nal.to_vec());
            continue;
        }
        // Every other picture gets captions, in two groups, and HDR10+.
        if number % 2 == 0 {
            let captions = [0xb5, 0, 0x31, b'G', b'A', b'9', b'4', 3, 0xc2, 0xff];
            let captions = [&captions[..], &[0xfc, number, 1, 0xfd, number, 2, 0xff]].concat();
            let hdr = [0xb5, 0, 0x3c, 0, 1, 4, 1, number];
            let other = [0x26, 0, 0x3c, 0, 1, 4, 1, 0xee];
            let mut sei = vec![39 << 1, 1];
            for message in [&captions[..], &hdr, &other] {
                sei.extend([4, message.len() as u8]);
                sei.extend(message);
            }
            sei.push(0x80);
            nals.push(sei);
        }
        nals.push(nal.to_vec());
        if number % 3 == 0 {
            nals.push(vec![62 << 1, 1, 25, number]);
        }
        number += 1;
    }
    let mut run = |threads| {
        let mut decoder = Decoder::new(with_threads(&Options::default(), threads));
        let mut index = 0;
        for nal in &nals {
            if nal_type(nal) == 39 || nal_type(nal) < 32 {
                decoder.set_timestamp(Some(index));
            }
            decoder.push_nal(nal).unwrap();
            index += (nal_type(nal) < 32) as i64;
        }
        decoder.flush();
        while let Some(frame) = decoder.next_frame() {
            let n = frame.timestamp.unwrap() as u8;
            let even = n % 2 == 0;
            let captions = if even { vec![0xfc, n, 1, 0xfd, n, 2] } else { vec![] };
            assert_eq!(frame.captions, captions);
            assert_eq!(frame.hdr10_plus, even.then(|| vec![0xb5, 0, 0x3c, 0, 1, 4, 1, n]));
            assert_eq!(frame.dolby_vision, (n % 3 == 0).then(|| vec![62 << 1, 1, 25, n]));
            count += 1;
        }
    };
    run(1);
    run(3);
    assert_eq!(count, 2 * number as usize);
}

#[test]
fn missing_base_layer_is_reported() {
    let mut decoder = Decoder::new(Options::default());
    let slice = [1 << 1, 1 << 3 | 1, 0x80];
    // The stream has a base layer; the others are left out.
    decoder.push_nal(&[32 << 1, 1, 0x0c, 0x01]).unwrap();
    assert_eq!(decoder.push_nal(&slice), Ok(()));
    // It comes separately, or is not available.
    for flags in [0x04, 0x08] {
        decoder.push_nal(&[32 << 1, 1, flags, 0x01]).unwrap();
        let error = Error::Unsupported("stream without a base layer");
        assert_eq!(decoder.push_nal(&slice), Err(error));
    }
}

#[test]
fn seeking_with_reset() {
    let stream = stream("open_gop");
    let nals = split_annex_b(&stream);
    let complete = decode(nals.clone(), &Options::default());
    for threads in [1, 3] {
        let mut decoder = Decoder::new(with_threads(&Options::default(), threads));
        for nal in &nals[..nals.len() / 2] {
            decoder.push_nal(nal).unwrap();
        }
        decoder.reset();
        assert!(decoder.next_frame().is_none());
        // Parameter sets are still known, so the key frame itself is enough.
        let key = nals.iter().rposition(|n| starts_key_frame(n)).unwrap();
        for nal in &nals[key..] {
            decoder.push_nal(nal).unwrap();
        }
        decoder.flush();
        let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
        assert!(!frames.is_empty() && frames[0].key && frames.iter().all(|f| !f.damaged));
        let tail = &complete[complete.len() - frames.len()..];
        assert!(frames.iter().zip(tail).all(|(a, b)| a.planes == b.planes));
    }
}

/// A decoder may be dropped while its threads are busy, at any point.
#[test]
fn threads_can_be_abandoned() {
    let stream = stream("open_gop");
    let nals = split_annex_b(&stream);
    for end in 0..nals.len() {
        let mut decoder = Decoder::new(with_threads(&Options::default(), 2));
        for nal in &nals[..end] {
            decoder.push_nal(nal).unwrap();
        }
        // Without a flush, frames come only when they are complete.
        while let Some(frame) = decoder.next_frame() {
            assert!(!frame.damaged);
        }
    }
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
    options.start_anywhere = true;
    options.layers = true;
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
