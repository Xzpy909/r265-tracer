//! Decodes a raw H.265 stream to planar samples.
//!
//! `cargo run --release --example h265dec -- input.hevc [output.yuv]`
//!
//! Samples are written as 8 bits, or as 16 bits little endian if any plane
//! has more. Without an output file it only checks the stream: it compares
//! the pictures with the hashes in the stream and reports the speed.

use r265_tracer::{split_annex_b, Decoder, Frame, HashCheck, Options};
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
    let input = args.next().ok_or("usage: h265dec <input.hevc> [output.yuv]")?;
    let mut output = args.next().map(File::create).transpose()?.map(BufWriter::new);
    let stream = std::fs::read(input)?;

    let mut options = Options::default();
    options.verify_hashes = output.is_none();
    let mut decoder = Decoder::new(options);
    let mut summary = Summary::default();
    let mut errors = 0;
    let start = Instant::now();
    for nal in split_annex_b(&stream) {
        if let Err(error) = decoder.push_nal(nal) {
            eprintln!("{error}");
            errors += 1;
        }
        drain(&mut decoder, &mut summary, &mut output)?;
    }
    decoder.flush();
    drain(&mut decoder, &mut summary, &mut output)?;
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

fn drain(
    decoder: &mut Decoder,
    summary: &mut Summary,
    output: &mut Option<BufWriter<File>>,
) -> std::io::Result<()> {
    while let Some(frame) = decoder.next_frame() {
        summary.frames += 1;
        summary.damaged += frame.damaged as u32;
        summary.matching += (frame.hash == HashCheck::Match) as u32;
        summary.different += (frame.hash == HashCheck::Mismatch) as u32;
        if let Some(output) = output {
            write(&frame, output)?;
        }
    }
    Ok(())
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
