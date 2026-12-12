"""Keep source, calibrated data, and generated pixels in separate trees."""

import json
import os
from pathlib import Path
from functools import lru_cache
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("REBUILD_OUT", ROOT / "build")).resolve()
ASSETS = ROOT / "assets"
CAST = ASSETS / "cast"
CACHE = OUT / ".local"
OVERRIDES = OUT / "depth"
LIB = CACHE / "raster.so"
CLOUD = CACHE / "cloud.so"
RUNS = ((183, 196), (415, 428), (521, 576), (765, 837), (943, 959), (972, 1011), (1058, 1112))
PORTRAITS = range(196, 274)
AUDIENCE = ((576, 653), (693, 765))
EXPOSURES = json.loads((ASSETS / "depth/exposures.json").read_text())


def group(n):
    if n in PORTRAITS:
        return "portraits"
    for kind, ranges in [("row", AUDIENCE), ("run", RUNS)]:
        for a, b in ranges:
            if a <= n < b:
                return f"{kind}-{a}"
    return "stage"


@lru_cache(3)
def bundle(key):
    with np.load(ASSETS / "depth" / (key + ".npz"), allow_pickle=False) as data:
        return dict(data)


def unpack(arr):
    return np.cumsum(arr, dtype=np.uint16, axis=1)


def read_depth(n):
    key = group(n)
    override = OVERRIDES / f"{n:04}.npy"
    if override.exists():
        d = np.load(override, allow_pickle=False)
        size = (504, 672) if key == "portraits" else (540, 720)
        if d.shape != size or not np.isfinite(d).all() or np.min(d) < -0.25 or np.max(d) > 1.5:
            raise ValueError(f"Expected relative inverse depth at {size} in {override}.")
        return d.astype("f")
    return calibrated(n)


def calibrated(n):
    key = group(n)
    m = EXPOSURES.get(str(n), n)
    d = unpack(bundle(key)[str(m)])
    if key.startswith("run"):
        return d.view(np.float16).astype("f")
    if key == "portraits":
        return cv.resize(d.astype("f") / 16384.0, (672, 504), interpolation=cv.INTER_CUBIC)
    return cv.resize(d.astype("f") / 65535.0, (720, 540), interpolation=cv.INTER_LINEAR)
