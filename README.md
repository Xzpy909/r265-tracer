<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/r265-tracer-logo-dark.svg">
    <img src="assets/r265-tracer-logo-light.svg" alt="r265-tracer" width="480">
  </picture>
</p>

# r265-tracer

H.265 (HEVC) video decoder in pure Rust without dependencies.

To use it, add this to `Cargo.toml`:

```toml
[dependencies]
r265-tracer = { git = "https://github.com/Xzpy909/r265-tracer", tag = "v1.0.0" }
```

To play a file:

```rust
let file = std::fs::File::open("video.mp4")?;
let mut video = r265_tracer::Video::open(file, r265_tracer::Options::default())?;
video.seek(5_000_000_000)?; // 5 seconds, in nanoseconds
while let Some(frame) = video.next_frame()? {
    // frame.timestamp, frame.width, frame.height, frame.planes
}
```

To decode a raw stream, or data from elsewhere:

```rust
let mut decoder = r265_tracer::Decoder::new(r265_tracer::Options::default());
for nal in r265_tracer::split_annex_b(&stream) {
    if let Err(error) = decoder.push_nal(nal) {
        eprintln!("{error}");
    }
    while let Some(frame) = decoder.next_frame() {
        // frame.width, frame.height, frame.planes
    }
}
decoder.flush();
// Take the remaining frames with next_frame().
```

The decoder takes NAL units in decoding order and returns frames in output
order, as planes of 16-bit samples.

For video players:

- An error concerns one NAL unit; decoding goes on with the next one. Lost
  parts are filled from the nearest picture, and every frame that suffers from
  a loss has `damaged` set. Bit errors that still give a valid stream can only
  be noticed with `Options::verify_hashes`, if the stream has hashes.
- `set_timestamp` attaches a timestamp to a picture, which its frame brings
  back in output order.
- `Video::seek` finds the exact frame. With a `Decoder` alone, call `reset` and
  go on with a key frame (`starts_key_frame`).
- `Container` reads a file without decoding it. It also has the duration, and
  the rotation that phones store with their videos. There is no audio.
- `Container::open_segment` takes a segment of a stream (HLS or DASH) and the
  file with its start, `init.mp4` or similar. There is no network access and
  no reading of playlists. Segments in MPEG-TS work like any other file.
- To look right, some videos need more than their samples. `Frame::pixel_aspect`
  and `Frame::scan` tell about pixels that are not square and about interlaced
  video; `Container` has the same for files, and `mirrored`. The colours of
  Dolby Vision profile 5 are not YCbCr: see `Container::dolby_vision`.
- With `Options::layers`, `Frame::layers` has the transparency of a video, what
  the other eye sees, or a larger version of the picture. This is off by
  default, as it takes time.

To try it on a file or a raw stream:

    cargo run --release --example h265dec -- video.mp4 video.yuv

## What works

| Area | Supported |
| --- | --- |
| Input | MP4, MOV (also fragmented), MKV, WebM, MPEG-TS (`.ts`, `.m2ts`), AVI and FLV files, segments for streaming, raw H.265 streams (Annex B), single NAL units |
| Profiles | Main, Main 10 and Main Still Picture: 8 and 10 bits, 4:2:0 |
| Range extensions | 4:0:0, 4:2:0, 4:2:2 and 4:4:4 with 8 to 16 bits and all coding tools |
| Metadata | colour description, HDR10 mastering display and light levels, HLG signalling, pixel aspect ratio, fields of interlaced video |
| Layers | transparency, stereo and multiview video with depth maps (MV-HEVC), 3D video with depth maps that the prediction uses (3D-HEVC), scalable video (SHVC), with `Options::layers` |
| Passed on as they are | HDR10+ and Dolby Vision metadata, closed captions |
| Start | at any key frame (IDR, BLA or CRA) or recovery point, or anywhere with `Options::start_anywhere` |

Not supported: screen content coding, encrypted files, scalable video on top
of H.264, 3D-HEVC with more than 12 bits per sample.

`Options::threads` lets several threads work, each on a different picture. The
frames are the same, but come a few pictures later. On four cores of a 2.1 GHz
server, 1080p streams run at about 95 to 120 frames per second, and at 40 to
55 with one thread. Each thread takes about as much memory as two pictures.

The decoder uses vector instructions on x86-64 processors with AVX2 and, for
8-bit video, on 64-bit ARM processors. These need `unsafe` code, all of which
is in `src/simd.rs` and `src/simd/`. Other processors get safe code with the
same results. To build without any `unsafe`, turn off the default
features with `default-features = false`.

## Tests

`cargo test` compares the frames of short streams with the output of FFmpeg,
libde265 and the reference software, and feeds damaged streams to the decoder. `FUZZ_ROUNDS=5000
cargo test --release damaged` runs more of the latter. The same goes for files.

`python3 tests/tools/conformance.py <directory>` downloads 178 of the public
conformance streams, 32 of them for the range extensions, and compares every
frame. All of them match. The official streams of
[ITU-T](https://www.itu.int/wftp3/av-arch/jctvc-site/bitstream_exchange/draft_conformance/)
match too, in all layers, except for those for screen content and the one with
a base layer in H.264.

Encoders use only part of H.265, so `src/stress.rs` also generates random
streams. `tests/tools/make_samples.py` documents how the files in `tests/data`
were made.

## Origin

Implements ITU-T H.265 (HEVC). Parsing, intra prediction, transforms and loop
filters started as a copy of [heic-tracer](https://github.com/Xzpy909/heic-tracer),
which has the same licenses. Claude wrote both from its knowledge of the
specification, without the document at hand, and corrected them by comparing
results with other decoders. No source code of other decoders was
copied. None was opened either, with one exception: for 3D-HEVC, that of the
reference software was read to find out where the official streams differ from
the text. The section numbers in comments have not been checked against the
document. Only the parts for videos with several layers were written with it.

HEVC is covered by patents in some countries. The licenses below do not grant
rights to patents of third parties.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

[NOTICE](NOTICE) has the copyright and credits the sources and programs that
this project relies on.
