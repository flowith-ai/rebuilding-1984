"""Shot-specific exposure and print timing. Centres are fixed by hand in the aperture."""

import numpy as np, cv2 as cv
from functools import lru_cache
from optics import lookups


@lru_cache(38)
def fields(i, w, h):
    y, x = np.mgrid[0:h, 0:w].astype("f")
    x = (x + 0.5) / w
    y = (y + 0.5) / h
    a = [np.ones_like(x), (x - 0.5) * 1.65, (y - 0.5) * 1.6, (x - 0.5) * (y - 0.5) * 3.6]

    def beam(px, py, s, t):
        a.append(np.exp(-(((x - px) / s) ** 2) - ((y - py) / t) ** 2))

    if i in [2, 7, 9]:
        for j in (0.25, 0.48, 0.76):
            for k in (0.18, 0.485, 0.83):
                beam(j, k, 0.183, 0.258)
        beam(0.47, 0.302, 0.091, 0.144)
        beam(0.528, 0.511, 0.127, 0.174)
        beam(0.489, 0.90, 0.213, 0.092)
    elif i in [16, 18, 20]:
        for u in (0.087, 0.254, 0.48, 0.728, 0.932):
            for v in (0.212, 0.626, 0.932):
                beam(u, v, 0.162, 0.274)
        beam(0.248, 0.574, 0.083, 0.169)
        beam(0.478, 0.397, 0.145, 0.225)
        beam(0.226, 0.873, 0.089, 0.212)
    elif i in [10, 12, 25]:
        for u in [0.12, 0.36, 0.633, 0.899]:
            for v in [0.11, 0.327, 0.612, 0.92]:
                beam(u, v, 0.211, 0.196)
    elif i == 3:
        for u in [0.12, 0.36, 0.59, 0.75, 0.94]:
            for v in [0.151, 0.387, 0.655, 0.92]:
                beam(u, v, 0.146, 0.23)
    elif i == 19:
        for u in [0.13, 0.387, 0.569, 0.786, 0.933]:
            for v in [0.19, 0.417, 0.727, 0.935]:
                beam(u, v, 0.174, 0.161)
    return np.stack(a, axis=-1)


def light(i, n, w=60, h=45):
    p = lookups("exposures", i, n)
    if p is None:
        return None, None
    b = fields(i, w, h)
    k = b.shape[-1]
    # independent per-channel exposure and scattered fill
    g = (b @ p[: k * 3].reshape(k, 3)).clip(-0.44, 0.53)
    lift = (b @ p[k * 3 :].reshape(k, 3)).clip(-0.137, 0.131)
    return (1 + g).astype("f"), np.float32(lift * 255.0)


def finishlight(im, i, n):
    g, b = light(i, n)
    if g is None:
        return im
    h, w = im.shape[:2]
    a = cv.multiply(cv.cvtColor(im, cv.COLOR_RGBA2RGB), cv.resize(g, (w, h)), dtype=cv.CV_32F)
    return cv.cvtColor(cv.add(a, cv.resize(b, (w, h)), dtype=cv.CV_8U), cv.COLOR_RGB2RGBA)
