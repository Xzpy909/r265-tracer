//! Decodes H.265 video from a raw stream or an MP4, MOV, MKV or WebM file to
//! planar samples.
//!
//! `cargo run --release --example h265dec -- input.mp4 [output.yuv]`
//!
//! Samples are written as 8 bits, or as 16 bits little endian if any plane
//! has more. Without an output file it only checks the stream: it compares
//! the pictures with the hashes in the stream and reports the speed.
//!
//! The environment variable `THREADS` sets the number of threads, by default
//! one per processor core.

use r265_tracer::{split_annex_b, Decoder, Frame, HashCheck, Options, Video};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

#[derive(Default)]
struct Summary {
    frames: u32,
    damaged: u32,
    matching: u32,
    different: u32,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or("usage: h265dec <input> [output.yuv]")?;
    let mut output = args.next().map(File::create).transpose()?.map(BufWriter::new);

    let mut options = Options::default();
    options.verify_hashes = output.is_none();
    options.threads = std::env::var("THREADS").map_or(Ok(0), |threads| threads.parse())?;
    let mut summary = Summary::default();
    let mut errors = 0;
    let start = Instant::now();
    match Video::open(File::open(&input)?, options.clone()) {
        Ok(mut video) => {
            while let Some(frame) = video.next_frame()? {
                take(&frame, &mut summary, &mut output)?;
            }
        }
        Err(r265_tracer::Error::Unsupported("file format")) => {
            errors = decode_raw(&std::fs::read(input)?, options, &mut summary, &mut output)?;
        }
        Err(error) => return Err(error.into()),
    }
    if let Some(mut output) = output {
        output.flush()?;
    }
    let Summary { frames, damaged, matching, different } = summary;
    println!(
        "frames {frames}, damaged {damaged}, errors {errors}, hashes {matching} right, \
         {different} wrong, {:.1} fps",
        frames as f64 / start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Returns the number of errors.
fn decode_raw(
    stream: &[u8],
    options: Options,
    summary: &mut Summary,
    output: &mut Option<BufWriter<File>>,
) -> std::io::Result<u32> {
    let mut decoder = Decoder::new(options);
    let mut errors = 0;
    for nal in split_annex_b(stream) {
        if let Err(error) = decoder.push_nal(nal) {
            eprintln!("{error}");
            errors += 1;
        }
        while let Some(frame) = decoder.next_frame() {
            take(&frame, summary, output)?;
        }
    }
    decoder.flush();
    while let Some(frame) = decoder.next_frame() {
        take(&frame, summary, output)?;
    }
    Ok(errors)
}

fn take(
    frame: &Frame,
    summary: &mut Summary,
    output: &mut Option<BufWriter<File>>,
) -> std::io::Result<()> {
    summary.frames += 1;
    summary.damaged += frame.damaged as u32;
    summary.matching += (frame.hash == HashCheck::Match) as u32;
    summary.different += (frame.hash == HashCheck::Mismatch) as u32;
    match output {
        Some(output) => write(frame, output),
        None => Ok(()),
    }
}

fn write(frame: &Frame, output: &mut impl Write) -> std::io::Result<()> {
    let wide = frame.bit_depth_luma.max(frame.bit_depth_chroma) > 8;
    for plane in &frame.planes {
        let bytes: Vec<u8> = if wide {
            plane.data.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            plane.data.iter().map(|&v| v as u8).collect()
        };
        output.write_all(&bytes)?;
    }
    Ok(())
}
