"""Creates the files in tests/data.

Usage: make_samples.py <directory with stress streams>

Needs ffmpeg with libx265 and libde265-dec265. The pictures are synthetic
(ffmpeg's test sources). Expected results come from other decoders, never from
r265-tracer: checksums.txt holds the number of frames and the FNV-1a hash of
all their planes. Streams from x265 are decoded with FFmpeg and also carry an
MD5 hash of each picture from the encoder.

`stressN` streams come from the generator in src/stress.rs. Only streams on
which FFmpeg and libde265 agree are taken: STRESS_SEEDS 0..800 and
100000..100600.
"""

import pathlib
import subprocess
import sys

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
MAX_SIZE = 12000
MAX_STRESS = 32
# Seeds from here on use the range extensions, see src/stress.rs.
FIRST_EXTENDED = 100_000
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
            run(*start, *rotate, "-i", clip, "-c", "copy", *arguments, *exact, DATA / name)
    run(*start, "-ss", "0.5", "-i", clip, "-c", "copy", *exact, DATA / "clip_cut.mp4")


def decode_ffmpeg(path):
    return run("ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough",
               "-f", "rawvideo", "-")  # fmt: skip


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
    for name, arguments in X265.items():
        path = DATA / f"{name}.hevc"
        path.write_bytes(encode(*arguments))
        add(path, check=False)

    taken = [0, 0]
    streams = pathlib.Path(sys.argv[1]).glob("stress*.hevc")
    for path in sorted(streams, key=lambda p: int(p.stem[6:])):
        seed = int(path.stem[6:])
        extended = seed >= FIRST_EXTENDED
        # Every fourth of the extended ones uses tools that both decoders ignore.
        if taken[extended] == MAX_STRESS or extended and seed % 4 == 0:
            continue
        if path.stat().st_size <= MAX_SIZE and frame_count(path) >= 3 and add(path, check=True):
            (DATA / path.name).write_bytes(path.read_bytes())
            taken[extended] += 1
    (DATA / "checksums.txt").write_text("".join(sorted(lines)))


main()
