"""Source gate and timestamp handling. Every interval has an exclusive end."""

from pathlib import Path
from fractions import Fraction
import os, hashlib, json, subprocess as sp, sys
import cv2 as cv
import numpy as np
from .paths import CACHE, OUT, ROOT, PORTRAITS, OVERRIDES


def probe(movie, stop):
    if not movie.is_file():
        raise ValueError("Supply your own reference movie with --source.")
    item = json.loads(
        sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(movie)])
    )
    src = next((s for s in item["streams"] if s["codec_type"] == "video"), None)
    if (
        src is None
        or (src["width"], src["height"]) not in [(1920, 1080), (1440, 1080)]
        or Fraction(src["avg_frame_rate"]) != 25
    ):
        raise ValueError("Expected 25 fps at 1920×1080 (centered 4:3 gate) or 1440×1080.")
    if int(src.get("nb_frames", stop)) < stop:
        raise ValueError(f"Reference must contain at least {stop} frames.")
    return src["width"]


def frames(movie, start, end):
    w = probe(movie, end)
    vf = (
        "crop=1440:1080:240:0," if w == 1920 else ""
    ) + "scale=1440:1080:in_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int"
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "3",
        "-ss",
        f"{start / 25:.6f}",
        "-i",
        str(movie),
        "-vf",
        vf,
        "-frames:v",
        str(end - start),
        "-an",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    with sp.Popen(args, stdout=sp.PIPE) as dec:
        try:
            for n in range(start, end):
                b = dec.stdout.read(1440 * 1080 * 3)
                if len(b) != 1440 * 1080 * 3:
                    raise ValueError(f"Cannot decode source frame {n}.")
                yield n, np.frombuffer(b, "u1").reshape(1080, 1440, 3)
            if dec.wait():
                raise RuntimeError("FFmpeg could not decode the requested frames.")
        finally:
            if dec.poll() is None:
                dec.terminate()


def run_module(mod, *args):
    sp.run(
        [sys.executable, "-m", mod, *map(str, args)],
        cwd=ROOT / "src",
        env={**os.environ, "REBUILD_OUT": str(OUT)},
        check=True,
    )


def faces(movie, retrack=False):
    """Rebuild multi-view textures whenever the source or fit changes."""
    dest = CACHE / "ref"
    dest.mkdir(exist_ok=True, parents=True)
    tag = CACHE / "atlas.sha256"
    key = hashlib.sha256()
    with movie.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            key.update(chunk)
    for pat in ["src/portraits/*.py", "assets/cast/*", "assets/depth/portraits.npz"]:
        for path in sorted(ROOT.glob(pat)):
            if path.is_file():
                key.update(path.read_bytes())
    for n in PORTRAITS:
        path = OVERRIDES / f"{n:04}.npy"
        if path.is_file():
            key.update(path.name.encode())
            key.update(path.read_bytes())
    key.update(b"tracked" if retrack else b"fitted")
    if (
        not retrack
        and tag.is_file()
        and tag.read_text() == key.hexdigest()
        and all((dest / f"{n}.rgb").is_file() for n in PORTRAITS)
        and all((CACHE / f"tex{k}.npz").exists() for k in [2, 3])
    ):
        return
    print("Preparing the two portrait atlases…", flush=True)
    tag.unlink(missing_ok=True)
    for n, a in frames(movie, 196, 274):
        a.tofile(dest / f"{n}.rgb")
        if retrack:
            y = cv.cvtColor(a, cv.COLOR_RGB2GRAY)
            y = cv.createCLAHE(2, (8, 8)).apply(np.uint8(255 * (y / 255.0) ** 0.53))
            cv.imwrite(
                str(dest / f"{n}.jpg"),
                cv.resize(y, (864, 648), interpolation=cv.INTER_AREA),
                [1, 97],
            )
    for k in [2, 3]:
        for name in ("points", "pose"):
            (CACHE / f"{name}{k}.npy").unlink(missing_ok=True)
    if retrack:
        run_module("portraits.track")
    run_module("portraits.atlas")
    tag.write_text(key.hexdigest())


def save(path, im):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv.imwrite(str(path), im[:, :, ::-1]):
        raise OSError(str(path))


def video(path, stream, count, movie=None, start=0):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial.mp4")
    pipe = None
    written = 0
    try:
        for im in stream:
            if pipe is None:
                shape = im.shape
                h, w = shape[:2]
                cmd = [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    "25",
                    "-i",
                    "-",
                ]
                if movie:
                    cmd += [
                        "-ss",
                        str(start / 25),
                        "-t",
                        str(count / 25),
                        "-i",
                        str(movie),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0?",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                    ]
                cmd += [
                    "-map_metadata",
                    "-1",
                    "-vf",
                    "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p,setsar=1",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "14",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-colorspace",
                    "bt709",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ]
                pipe = sp.Popen(cmd, stdin=sp.PIPE)
            if im.dtype != np.uint8 or im.shape != shape:
                raise ValueError("Inconsistent frame format.")
            pipe.stdin.write(np.ascontiguousarray(im))
            written += 1
        if written != count or not pipe:
            raise RuntimeError(f"Expected {count} frames, received {written}")
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("FFmpeg encoding failed.")
        tmp.replace(path)
    finally:
        if pipe and pipe.poll() is None:
            pipe.terminate()
            pipe.wait()
    print(path)
