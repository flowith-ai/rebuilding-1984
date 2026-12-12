"""Geometry-only runner priors. Color always comes from the local frame."""

from functools import lru_cache
import cv2 as cv
import numpy as np
from studio.paths import CLOUD, RUNS as shots, group, bundle, unpack, read_depth as depth, EXPOSURES


def ref(n):
    return EXPOSURES[str(n)]


def met(n):
    data = bundle(group(n).replace("run", "prior"))
    z = unpack(data[f"z{n}"]).astype("f") * 0.001
    return (
        cv.resize(z, (1440, 1080), interpolation=cv.INTER_NEAREST),
        data[f"intr{n}"],
        data[f"cam{n}"],
    )
