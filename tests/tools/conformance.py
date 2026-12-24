"""Checks the decoder with the public HEVC conformance streams.

Usage: conformance.py <directory for the streams>

Downloads the streams on first use, about 120 MB, from the public test files of
ChromiumOS, which also has the MD5 of every frame. Compares each frame that
`cargo run --release --example h265dec` writes with those. The streams are not
part of this repository.
"""

import concurrent.futures
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DECODER = ROOT / "target/release/examples/h265dec"
BUCKET = "https://storage.googleapis.com/chromiumos-test-assets-public"
PREFIX = "tast/cros/video/test_vectors/hevc/"
SETS = ["main", "main_10", "main_still_picture", "rext"]
# The only stream whose pictures differ in size.
SIZES = {
    "VPSSPSPPS_A_MainConcept_1": [
        (176, 144), (320, 240), (352, 288), (640, 480), (704, 576), (1280, 720)
    ]
}  # fmt: skip


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def download(directory):
    jobs = {}
    for name in SETS:
        query = urllib.parse.urlencode({"prefix": f"{PREFIX}{name}/", "max-keys": 1000})
        listing = fetch(f"{BUCKET}?{query}").decode()
        # Keys end in a date; a later one replaces an earlier one.
        for key in sorted(re.findall(r"<Key>(.*?)</Key>", listing)):
            if match := re.fullmatch(r"(.*\.hevc(?:\.json)?)_[\d-]+", key.rsplit("/", 1)[1]):
                jobs[directory / name / match[1]] = key
    for path in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for path, data in zip(jobs, pool.map(lambda key: fetch(f"{BUCKET}/{key}"), jobs.values())):
            path.write_bytes(data)


def check(path):
    info = json.loads(path.with_name(path.name + ".json").read_text())
    expected = info["md5_checksums"]
    size = (info["width"], info["height"])
    sizes = SIZES.get(path.stem, [size] * len(expected))
    with tempfile.TemporaryDirectory() as directory:
        output = pathlib.Path(directory) / "output.yuv"
        subprocess.run([DECODER, path, output], check=True, capture_output=True)
        # Tells how many bytes there are per pixel.
        scale = output.stat().st_size / max(1, sum(w * h for w, h in sizes))
        with output.open("rb") as file:
            got = [hashlib.md5(file.read(int(w * h * scale))).hexdigest() for w, h in sizes]
            complete = not file.read(1)
    return complete and got == expected


def main():
    directory = pathlib.Path(sys.argv[1])
    if not directory.exists():
        download(directory)
    subprocess.run(["cargo", "build", "--release", "--example", "h265dec"], cwd=ROOT, check=True)
    streams = sorted(directory.glob("*/*.hevc"))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, streams))
    for path, right in zip(streams, results):
        if not right:
            print(f"{path.stem} differs")
    print(f"{sum(results)} of {len(streams)} streams are right")
    sys.exit(not all(results))


main()
