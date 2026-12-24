<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/r265-tracer-logo-dark.svg">
    <img src="assets/r265-tracer-logo-light.svg" alt="r265-tracer" width="480">
  </picture>
</p>

# r265-tracer

H.265 (HEVC) video decoder in pure Rust. No dependencies, no unsafe code.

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
- To seek, call `reset` and go on with a key frame (`starts_key_frame`).

To try it on a raw stream:

    cargo run --release --example h265dec -- video.hevc video.yuv

## What works

| Area | Supported |
| --- | --- |
| Input | raw H.265 streams (Annex B) or single NAL units |
| Profiles | Main, Main 10 and Main Still Picture: 8 and 10 bits, 4:2:0 |
| Range extensions | 4:0:0, 4:2:0, 4:2:2 and 4:4:4 with 8 to 12 bits and all coding tools |
| Metadata | colour description, HDR10 mastering display and light levels, HLG signalling |
| Start | at any key frame (IDR, BLA or CRA) or recovery point, or anywhere with `Options::start_anywhere` |

Not supported yet: MP4 and MKV files, more than 12 bits per sample and screen
content coding. Of scalable and multiview streams only the base layer is
decoded.

The code is not optimized yet and uses one thread. The
[milestones](https://github.com/Xzpy909/r265-tracer/milestones) show what
comes next.

## Tests

`cargo test` compares the frames of short streams with the output of FFmpeg
and libde265, and feeds damaged streams to the decoder. `FUZZ_ROUNDS=5000
cargo test --release damaged` runs more of the latter.

`python3 tests/tools/conformance.py <directory>` downloads 178 of the public
conformance streams, 32 of them for the range extensions, and compares every
frame. All of them match.

Encoders use only part of H.265, so `src/stress.rs` also generates random
streams. `tests/tools/make_samples.py` documents how the files in `tests/data`
were made.

## Origin

Implements ITU-T H.265 (HEVC). Parsing, intra prediction, transforms and loop
filters started as a copy of [heic-tracer](https://github.com/Xzpy909/heic-tracer),
which has the same licenses. Claude wrote both from its knowledge of the
specification, without the document at hand, and corrected them by comparing
results with other decoders. No source code of other decoders was opened or
copied. The section numbers in comments have not been checked against the
document.

HEVC is covered by patents in some countries. The licenses below do not grant
rights to patents of third parties.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
