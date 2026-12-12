"""Per-shot print curves. The only input is the CG frame and the scene index."""

import numpy as np, cv2 as cv, json
from pathlib import Path
from functools import lru_cache


@lru_cache(None)
def density(i):
    path = Path("stock.json")
    if not path.exists():
        return
    d = json.loads(path.read_text()).get(str(i))
    if not d:
        return
    x = np.arange(256)
    table = [cv.GaussianBlur(np.interp(x, k, v)[:, None], (1, 17), 0, 3.37).ravel() for k, v in d]
    return np.uint8(np.clip(np.stack([*table, x], axis=-1)[None] + 0.5, 0, 255))


def bath(im, i):
    table = density(i)
    if table is None:
        return im
    out = cv.LUT(im, table)
    return out
