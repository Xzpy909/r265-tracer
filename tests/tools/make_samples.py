"""Creates the files in tests/data.

Usage: make_samples.py <directory with stress streams> <directory with HM>
       <directory with HTM> <directory with SHM>

Needs ffmpeg with libx265, libde265-dec265, MP4Box (GPAC), mkvmerge and the programs
TAppEncoderStatic and TAppDecoderStatic of HM, the reference software (ITU-T
H.265.2), built with RExt__HIGH_BIT_DEPTH_SUPPORT 1, as well as TAppEncoderStatic of HTM, built with HEVC_EXT=1, and of
SHM. FFmpeg must be recent enough for the alpha channel in H.265 (FFmpeg 9 is).
The pictures are synthetic (ffmpeg's test sources). Expected results come from other decoders, never from
r265-tracer: checksums.txt holds the number of frames and the FNV-1a hash of
all their planes. Streams from x265 are decoded with FFmpeg and also carry an
MD5 hash of each picture from the encoder.

`stressN` streams come from the generator in src/stress.rs. Only streams on
which FFmpeg and libde265 agree are taken: STRESS_SEEDS 0..800 and
100000..100600. Neither of them decodes more than 12 bits per sample, so for
200000..200100 the results come from HM.
"""

import math
import pathlib
import subprocess
import sys

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
MAX_SIZE = 12000
MAX_STRESS = 32
# Seeds from here on use the range extensions, see src/stress.rs.
FIRST_EXTENDED = 100_000
# And from here on more than 12 bits per sample.
FIRST_DEEP = 200_000
MAX_DEEP = 6
MOTION = "testsrc2=s=192x128:r=25"
ZOOM = "mandelbrot=s=192x128:r=25:start_scale=0.4:end_scale=0.1"

X265_COMMON = "log-level=none:info=0:hash=1:crf=32:pools=1:frame-threads=1:"
X265 = {
    "b_frames": (ZOOM, 14, "yuv420p", "bframes=4:b-pyramid=1:ref=4:keyint=50"),
    "low_delay_p": (MOTION, 8, "yuv420p", "bframes=0:ref=3:keyint=50"),
    "main10": (ZOOM, 8, "yuv420p10le", "bframes=3:keyint=50"),
    "weighted": (ZOOM + ",fade=in:0:10", 10, "yuv420p", "weightp=1:weightb=1:bframes=2:keyint=50"),
    "open_gop": (ZOOM, 24, "yuv420p", "open-gop=1:keyint=8:min-keyint=8:bframes=3:scenecut=0"),
    "amp_rect": (MOTION, 8, "yuv420p", "rect=1:amp=1:ctu=64:max-merge=5:bframes=3:keyint=50"),
    "slices": (MOTION, 5, "yuv420p", "slices=3:ctu=16:min-cu-size=8:bframes=0:keyint=50"),
    "lossless": (MOTION, 3, "yuv420p", "lossless=1:bframes=0:keyint=50"),
    # With filters or temporal motion vectors, x265's refresh is not exact.
    "refresh": (MOTION, 40, "yuv420p", "intra-refresh=1:keyint=12:bframes=0:ref=1:"
                "no-temporal-mvp=1:no-deblock=1:no-sao=1"),
    "hdr": (ZOOM, 6, "yuv422p10le", "bframes=2:keyint=3:min-keyint=3:open-gop=0:hdr10=1:"
            "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:max-cll=1000,400:"
            "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50)"),
    "fields": (MOTION, 6, "yuv420p", "interlace=bff:sar=14:bframes=2:keyint=50"),
    "yuv444": (ZOOM, 5, "yuv444p", "bframes=2:keyint=50"),
}


# The same video in several kinds of files, by name and arguments of FFmpeg.
CLIP = (ZOOM, 24, "yuv420p", "bframes=3:open-gop=1:keyint=8:min-keyint=8:scenecut=0")
FILES = {
    "clip.mp4": [],
    "clip_fragmented.mp4": ["-movflags", "frag_keyframe+empty_moov"],
    "clip_rotated.mov": [],
    "clip.mkv": [],
    "clip_live.mkv": ["-live", "1"],
    # Wide pixels, turned and mirrored.
    "clip_wide.mp4": ["-aspect", "2"],
    "clip_wide.mkv": ["-aspect", "2"],
    "clip.ts": [],
    "clip.m2ts": [],
    "clip.flv": [],
    # AVI files hold NAL units with start codes or with lengths.
    "clip.avi": ["-bsf:v", "hevc_mp4toannexb", "-r", "25"],
    "clip_lengths.avi": ["-r", "25"],
}


def run(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def fnv(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return h


def encode(source, frames, pix_fmt, params):
    return run(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-frames:v", str(frames),
        "-pix_fmt", pix_fmt, "-c:v", "libx265", "-x265-params",
        X265_COMMON + params,
        "-f", "hevc", "-",
    )  # fmt: skip


def write_overshoot():
    """Writes a stream in which interpolation goes far beyond the sample range.

    The second picture is the first one filtered at half-sample positions. The
    first has black and white samples where the filter has negative and positive
    coefficients. Results then exceed 16 bits unless an offset is subtracted.
    libde265 gets this wrong.
    """
    taps = [-1, 4, -11, 40, 40, -11, 4, -1]
    width, height = 128, 64
    first = [[255 * ((taps[x % 8] > 0) == (taps[y % 8] > 0)) for x in range(width)]
             for y in range(height)]  # fmt: skip

    def at(row, i):
        return row[min(max(i, 0), len(row) - 1)]

    def filtered(row):
        return [sum(t * at(row, i + k - 3) for k, t in enumerate(taps)) for i in range(len(row))]

    columns = zip(*map(filtered, first))
    second = zip(*(
        [min(max(((v >> 6) + 32) >> 6, 0), 255) for v in filtered(list(column))]
        for column in columns
    ))  # fmt: skip
    chroma = bytes([128]) * (width * height // 2)
    video = b"".join(b"".join(map(bytes, rows)) + chroma for rows in (first, second))
    stream = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{width}x{height}", "-i", "-", "-c:v", "libx265", "-preset", "slow",
         "-x265-params", X265_COMMON.replace("crf=32", "qp=12") + "bframes=0:me=full:subme=7",
         "-f", "hevc", "-"],
        input=video, check=True, capture_output=True,
    ).stdout  # fmt: skip
    path = DATA / "overshoot.hevc"
    path.write_bytes(stream)
    return path


def write_cross_depth(hm):
    """Writes a stream with 12 bits for luma, 8 bits for chroma and
    cross-component prediction, which FFmpeg and libde265 do not support.
    Returns the pictures from HM's decoder.
    """
    video, output = pathlib.Path("/tmp/in.yuv"), pathlib.Path("/tmp/out.yuv")
    video.write_bytes(run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x128:r=25",
                          "-frames:v", "3", "-vf", "noise=alls=8:allf=t,format=yuv444p12le",
                          "-f", "rawvideo", "-"))  # fmt: skip
    path = DATA / "cross_depth.hevc"
    run(hm / "bin/TAppEncoderStatic", "-c", hm / "cfg/encoder_lowdelay_P_main.cfg",
        "-i", video, "-b", path, "-o", output, "-wdt", "128", "-hgt", "128", "-fr", "25",
        "-f", "3", "--Profile=main_444_12", "--Level=4", "--InputBitDepth=12",
        "--InternalBitDepth=12", "--InternalBitDepthC=8", "--InputChromaFormat=444",
        "--ChromaFormatIDC=444", "--CrossComponentPrediction=1", "--QP=30",
        "--SEIDecodedPictureHash=1")  # fmt: skip
    run(hm / "bin/TAppDecoderStatic", "-b", path, "-o", output, "-d", "0")
    return output.read_bytes()


def take_deep(streams, hm):
    """Copies some streams with more than 12 bits per sample. Returns their
    lines for checksums.txt.
    """
    output = pathlib.Path("/tmp/out.yuv")
    lines = []
    for path in sorted(streams.glob("stress2?????.hevc")):
        if len(lines) == MAX_DEEP:
            break
        # HM refuses some valid streams, such as those with small blocks.
        result = subprocess.run([hm / "bin/TAppDecoderStatic", "-b", path, "-o", output, "-d", "0"],
                                capture_output=True)  # fmt: skip
        count = result.stdout.count(b"POC ")
        if result.returncode == 0 and path.stat().st_size <= MAX_SIZE and count >= 3:
            (DATA / path.name).write_bytes(path.read_bytes())
            lines.append(f"{path.stem} {count} {fnv(output.read_bytes()):016x}\n")
    return lines


def write_alpha():
    """Writes a stream with an alpha layer. Returns the alpha samples."""
    path = DATA / "alpha.hevc"
    alpha = "format=yuva420p,geq=lum='p(X,Y)':a='clip(255-4*abs(X-20-8*N),0,255)'"
    # FFmpeg cannot read the raw stream back unless it has been in a file.
    file = pathlib.Path("/tmp/alpha.mp4")
    run("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=25",
        "-frames:v", "6", "-vf", alpha, "-c:v", "libx265", "-x265-params",
        X265_COMMON + "keyint=4:bframes=2", file)  # fmt: skip
    path.write_bytes(run("ffmpeg", "-v", "error", "-i", file, "-c", "copy", "-f", "hevc", "-"))
    # The alpha plane is the last one of each picture.
    output, size = decode_ffmpeg(path, "-pix_fmt", "yuva420p"), 128 * 96
    return b"".join(output[i - size:i] for i in range(size * 5 // 2, len(output) + 1, size * 5 // 2))


SEI = """PayloadType : 176
ApplicableLayerIds : 0
ApplicablePocs :
ApplicableTids : 0
ApplicableVclNaluTypes : 19
SeiNaluId : 0
PositionInSeiNalu : 0
ModifyByEncoder : 0
PrecRefDisplayWidth : 2
RefViewingDistanceFlag : 0
NumRefDisplaysMinus1 : 0
LeftViewId : 1
RightViewId : 0
ExponentRefDisplayWidth : 36
MantissaRefDisplayWidth : 68
AdditionalShiftPresentFlag : 0
ThreeDimensionalReferenceDisplaysExtensionFlag : 0
"""


def write_stereo(htm):
    """Writes a stream with two views and an MP4 file with it. Returns the
    second view from the encoder.
    """
    work = pathlib.Path("/tmp")
    for i in range(2):
        run("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=192x144:r=25",
            "-frames:v", "6", "-vf", f"crop=128:96:{20 + 4 * i}:20,format=yuv420p",
            "-f", "rawvideo", work / f"in{i}.yuv")  # fmt: skip
    config = (htm / "cfg/MV-HEVC/baseCfg_2view.cfg").read_text().replace("\r", "")
    (work / "stereo.cfg").write_text(config)
    (work / "sei.cfg").write_text(SEI)
    path = DATA / "stereo.hevc"
    run(htm / "bin/TAppEncoderStatic", "-c", work / "stereo.cfg", "-b", path,
        f"--InputFile_0={work}/in0.yuv", f"--InputFile_1={work}/in1.yuv",
        f"--ReconFile_0={work}/out0.yuv", f"--ReconFile_1={work}/out1.yuv",
        f"--SeiCfgFileName_0={work}/sei.cfg", "-wdt", "128", "-hgt", "96", "-fr", "25", "-f", "6",
        "--QP=32", "--IntraPeriod=8", "--SEIDecodedPictureHash=1")  # fmt: skip
    run("MP4Box", "-add", f"{path}:fps=25", "-new", DATA / "clip_stereo.mp4")
    return (work / "out1.yuv").read_bytes()


# Number, first and last picture, focal length, position, shift, nearest and
# farthest depth of two cameras.
CAMERAS = """1 0 99 100 8 0 100 1000
2 0 99 100 0 0 100 1000
"""


def scene(view, time, width, height):
    """A ball in front of a slanted wall, and how near they are."""
    luma, depth = bytearray(), bytearray()
    for y in range(height):
        for x in range(width):
            near = 40 + y // 8 * 8
            for near, inside in ((200, True), (near, False)):
                place = x - view * 8 * (near / 255 * 0.9 + 0.1)
                dx, dy = place - 44 - 5 * time, y - 44 - 2 * time
                if not inside or dx * dx + dy * dy < 700:
                    break
            u, v = (dx, dy) if inside else (place, y)
            value = 128 + 50 * math.sin(u / 5 + v / 9) + 40 * math.cos(v / 6 - u * v / 300)
            # The second camera takes brighter pictures.
            luma.append(int(value * (0.85, 0.95)[view]))
            depth.append(near)
    chroma = [luma[y * width + x] // 2 + 64 for y in range(0, height, 2)
              for x in range(0, width, 2)]  # fmt: skip
    chroma += [255 - value for value in chroma]
    grey = bytes([128]) * (width * height // 2)
    return bytes(luma) + bytes(chroma), bytes(depth) + grey


def write_depth(htm):
    """Writes a stream with two views and their depth maps. Returns the four
    layers from the encoder.
    """
    work = pathlib.Path("/tmp")
    frames = 9
    for view in range(2):
        pictures = [scene(view, time, 128, 128) for time in range(frames)]
        for kind in range(2):
            (work / f"in{2 * view + kind}.yuv").write_bytes(b"".join(p[kind] for p in pictures))
    config = (htm / "cfg/3D-HEVC/baseCfg_2view+depth.cfg").read_text().replace("\r", "")
    (work / "depth.cfg").write_text(config)
    (work / "cameras.txt").write_text(CAMERAS)
    (work / "sei.cfg").write_text(SEI)
    arguments = [f"--InputFile_{i}={work}/in{i}.yuv" for i in range(4)]
    arguments += [f"--ReconFile_{i}={work}/out{i}.yuv" for i in range(4)]
    run(htm / "bin/TAppEncoderStatic", "-c", work / "depth.cfg", "-b", DATA / "depth.hevc",
        *arguments, f"--CameraParameterFile={work}/cameras.txt", "--BaseViewCameraNumbers=1 2",
        "-wdt", "128", "-hgt", "128", "-fr", "25", "-f", str(frames), "--QP=30 39",
        "--IntraPeriod=8", "--SEIDecodedPictureHash=1")  # fmt: skip
    return [(work / f"out{i}.yuv").read_bytes() for i in range(4)]


def in_turn(layers):
    """The pictures of depth map, view and depth map, without the empty chroma
    of the maps.
    """
    size = 128 * 128
    whole = size * 3 // 2
    parts = []
    for i in range(0, len(layers[0]), whole):
        parts += [layers[0][i:i + size], layers[1][i:i + whole], layers[2][i:i + size]]
    return b"".join(parts)


# Sizes and bits per sample of two layers, filter for the lower one, and options.
SCALABLE = {
    "spatial": ((96, 64, 8), (144, 96, 8), "null", []),
    "gamut": ((64, 48, 8), (128, 96, 10), "hue=h=20:s=0.7",
              ["--CGS=1", "--Profile2=scalable-main10"]),
    # From picture 4 on, the higher layer takes over.
    "switch": ((96, 64, 8), (144, 96, 8), "null",
               ["--AdaptiveResolutionChange=4", "--CrossLayerIrapAlignFlag=0",
                "--CrossLayerPictureTypeAlignFlag=0", "--IntraPeriod0=4", "--IntraPeriod1=4",
                "--DecodingRefreshType=1"]),
}  # fmt: skip


def write_scalable(shm, name):
    """Writes a stream with two sizes. Returns both layers from the encoder."""
    work = pathlib.Path("/tmp")
    *formats, change, options = SCALABLE[name]
    path = DATA / f"{name}.hevc"
    arguments = [shm / "bin/TAppEncoderStatic"]
    for config in ["encoder_lowdelay_P_scalable.cfg", "layers.cfg"]:
        (work / config).write_text((shm / "cfg" / config).read_text().replace("\r", ""))
        arguments += ["-c", work / config]
    for i, (width, height, depth) in enumerate(formats):
        pix_fmt = "yuv420p" if depth == 8 else f"yuv420p{depth}le"
        crop = "crop={}:{}:40:20".format(*formats[1])
        run("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=288x192:r=25",
            "-frames:v", "6", "-vf", f"{crop},{'null' if i else change},scale={width}:{height},"
            f"format={pix_fmt}", "-f", "rawvideo", work / f"in{i}.yuv")  # fmt: skip
        layer = {"InputFile": work / f"in{i}.yuv", "ReconFile": work / f"out{i}.yuv",
                 "SourceWidth": width, "SourceHeight": height, "FrameRate": 25,
                 "InputBitDepth": depth, "InternalBitDepth": depth, "OutputBitDepth": depth,
                 "RepFormatIdx": i, "LayerPTLIndex": i + 1, "IntraPeriod": 8,
                 "QP": 32}  # fmt: skip
        arguments += [f"--{key}{i}={value}" for key, value in layer.items()]
    levels = [f"--Level{i}=3.1" for i in range(3)]
    run(*arguments, "-b", path, "-f", "6", *levels, *options)
    return [(work / f"out{i}.yuv").read_bytes() for i in range(2)]


def write_files():
    """Writes the clip. A cut one starts at a picture that is no key frame."""
    clip = DATA / "clip.mp4"
    source, frames, pix_fmt, params = CLIP
    start = ["ffmpeg", "-v", "error", "-y"]
    exact = ["-fflags", "+bitexact", "-map_metadata", "-1"]
    run(*start, "-f", "lavfi", "-i", source, "-frames:v", str(frames), "-pix_fmt", pix_fmt,
        "-c:v", "libx265", "-x265-params", X265_COMMON + params, *exact, clip)  # fmt: skip
    for name, arguments in FILES.items():
        if name != clip.name:
            rotate = ["-display_rotation", "270"] if "rotated" in name else []
            if "wide" in name:
                rotate = ["-display_rotation", "90", "-display_hflip"]
            if name.endswith(".avi"):
                rotate = ["-r", "25"]
            run(*start, *rotate, "-i", clip, "-c", "copy", *arguments, *exact, DATA / name)
    run("mkvmerge", "-q", "--deterministic", "1", "--no-date", "-o", DATA / "clip_zlib.mkv",
        "--compression", "0:zlib", clip)  # fmt: skip
    # Frames 7 to 11 and then 1 to 7, after a gap of one frame.
    parts = DATA / "clip_parts.mp4"
    parts.write_bytes(clip.read_bytes())
    run("MP4Box", "-edits", "1=re0-0.04e0.04-0.2,0.36e0.24-0.28,0.12", parts)
    work = pathlib.Path("/tmp/segments")
    work.mkdir(exist_ok=True)
    run(*start, "-i", clip, "-c", "copy", *exact, "-f", "hls", "-hls_time", "0.3",
        "-hls_segment_type", "fmp4", "-hls_fmp4_init_filename", "init.mp4",
        "-hls_segment_filename", work / "%d.m4s", work / "list.m3u8")  # fmt: skip
    (DATA / "clip_init.mp4").write_bytes((work / "init.mp4").read_bytes())
    (DATA / "clip_segment.m4s").write_bytes((work / "1.m4s").read_bytes())
    # Only the file claims to be Dolby Vision; the video has no metadata for it.
    dolby = DATA / "clip_dolby.mp4"
    raw = pathlib.Path("/tmp/clip.hevc")
    run(*start, "-i", clip, "-c", "copy", raw)
    run("MP4Box", "-add", f"{raw}:dvp=8.1:fps=25", "-new", dolby)
    raw.unlink()
    run(*start, "-i", dolby, "-c", "copy", "-strict", "unofficial", *exact,
        dolby.with_suffix(".mkv"))  # fmt: skip
    run(*start, "-ss", "0.5", "-i", clip, "-c", "copy", *exact, DATA / "clip_cut.mp4")


def decode_ffmpeg(path, *arguments):
    return run("ffmpeg", "-v", "error", "-f", "hevc", "-i", path, *arguments,
               "-fps_mode", "passthrough", "-f", "rawvideo", "-")  # fmt: skip


def decode_libde265(path):
    output = pathlib.Path(f"/tmp/{path.stem}.yuv")
    run("libde265-dec265", "-q", "-o", output, path)
    data = output.read_bytes()
    output.unlink()
    return data


def frame_count(path):
    out = run("ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames",
              "-of", "csv=p=0", path)  # fmt: skip
    return int(out.split()[0])


def main():
    DATA.mkdir(exist_ok=True)
    for old in [*DATA.glob("*.hevc"), *DATA.glob("clip*")]:
        old.unlink()
    write_files()
    lines = []

    def add(path, check):
        output = decode_ffmpeg(path)
        if check and output != decode_libde265(path):
            return False
        lines.append(f"{path.stem} {frame_count(path)} {fnv(output):016x}\n")
        return True

    add(write_overshoot(), check=False)
    lines.append(f"cross_depth 3 {fnv(write_cross_depth(pathlib.Path(sys.argv[2]))):016x}\n")
    layers = [("alpha", write_alpha()), ("stereo", write_stereo(pathlib.Path(sys.argv[3])))]
    # FFmpeg refuses scalable streams.
    scalable = {name: write_scalable(pathlib.Path(sys.argv[4]), name) for name in SCALABLE}
    depth = write_depth(pathlib.Path(sys.argv[3]))
    lines.append(f"depth 9 {fnv(depth[0]):016x}\n")
    for name, (base, _) in scalable.items():
        lines.append(f"{name} {5 if name == 'switch' else 6} {fnv(base):016x}\n")
    (DATA / "layers.txt").write_text(
        "".join(f"{name} 1 {2 if name == 'switch' else 6} {fnv(output):016x}\n"
                for name, output in layers + [(n, both[1]) for n, both in scalable.items()])
        + f"depth 1 27 {fnv(in_turn(depth[1:])):016x}\n")
    for name, _ in layers:
        path = DATA / f"{name}.hevc"
        output = decode_ffmpeg(path, "-pix_fmt", "yuv420p")
        lines.append(f"{name} {frame_count(path)} {fnv(output):016x}\n")
    for name, arguments in X265.items():
        path = DATA / f"{name}.hevc"
        path.write_bytes(encode(*arguments))
        add(path, check=False)

    lines += take_deep(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    taken = [0, 0]
    streams = pathlib.Path(sys.argv[1]).glob("stress*.hevc")
    for path in sorted(streams, key=lambda p: int(p.stem[6:])):
        seed = int(path.stem[6:])
        if seed >= FIRST_DEEP:
            break
        extended = seed >= FIRST_EXTENDED
        # Every fourth of the extended ones uses tools that both decoders ignore.
        if taken[extended] == MAX_STRESS or extended and seed % 4 == 0:
            continue
        if path.stat().st_size <= MAX_SIZE and frame_count(path) >= 3 and add(path, check=True):
            (DATA / path.name).write_bytes(path.read_bytes())
            taken[extended] += 1
    (DATA / "checksums.txt").write_text("".join(sorted(lines)))


main()
