import json, numpy as np, os
from functools import lru_cache
from pathlib import Path
from scipy.interpolate import PchipInterpolator


@lru_cache(None)
def track(asset, i):
    p = Path(asset + ".json")
    if not p.exists():
        return None, None, None
    values = json.loads(p.read_text()).get(str(i))
    if not values:
        return None, None, None
    a = np.asarray(values)
    if len(a) == 1:
        return a[0, 1:], 0.0, 0.0
    return PchipInterpolator(a[:, 0], a[:, 1:], axis=0), a[0, 0], a[-1, 0]


def lookups(asset, i, n):
    f, x, y = track(asset, i)
    if f is None:
        return None
    if not callable(f):
        return f
    return f(max(x, min(y, n)))


def offset(n, j):
    q = lookups("camera", j, n)
    return q if q is not None else (0, 0, 0)


# Soft pools of light in normalized aperture coordinates. All colours in display space.
@lru_cache(8)
def aperture(w, h):
    x, y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)

    def lamp(px, py, s, t):
        return np.exp(-(((x - px) / s) ** 2) - ((y - py) / t) ** 2)

    g = [np.ones_like(x), x - 0.5, y - 0.5, (x - 0.5) * (y - 0.5) * 3]
    for u, v, s, t in [
        (0.14, 0.18, 0.24, 0.37),
        (0.53, 0.16, 0.251, 0.371),
        (0.86, 0.18, 0.25, 0.38),
        (0.23, 0.62, 0.316, 0.51),
        (0.512, 0.48, 0.18, 0.27),
        (0.789, 0.61, 0.293, 0.478),
        (0.489, 0.915, 0.431, 0.283),
    ]:
        g.append(lamp(u, v, s, t))
    return np.float32(np.stack(g, axis=-1))


def lightmap(p, w, h):
    # Five controls for RGB lift plus eleven for local exposure.
    k = aperture(w, h)
    shift = p[:15].reshape(5, 3)
    gain = p[15:].reshape(11, 3)
    b = k[:, :, [0, 1, 2, 8, 10]] @ shift
    return (1 + k @ gain).clip(0.56, 1.475).astype("f"), b.clip(-0.134, 0.152).astype("f")


def relight(im, i, n):
    import cv2 as cv

    p = lookups("lighting", i, n)
    if p is None:
        return im
    a, b = lightmap(p, 40, 30)
    h, w = im.shape[:2]
    # Downsampled analytic masks, interpolated on the sensor.
    gain = cv.resize(a, (w, h), interpolation=cv.INTER_LINEAR)
    bias = cv.resize(b * 255, (w, h), interpolation=cv.INTER_LINEAR)
    out = cv.multiply(cv.cvtColor(im, cv.COLOR_RGBA2RGB), gain, dtype=cv.CV_32F)
    out = cv.add(out, bias, dtype=cv.CV_8U)
    return cv.cvtColor(out, cv.COLOR_RGB2RGBA)


@lru_cache(None)
def curve(i):
    import cv2 as cv

    p = Path("contrast.json")
    x = np.arange(256)
    if not p.exists():
        return None
    key = json.loads(p.read_text()).get(str(i))
    if key is None:
        return None
    lines = []
    for ab in key:
        a, b = np.asarray(ab).T
        v = cv.GaussianBlur(
            np.interp(x, a, b)[:, None], (1, 13), 0, 2.17, borderType=cv.BORDER_REPLICATE
        ).ravel()
        # Keep the additional print contrast in the close-ups, flash and end roll.
        amount = {
            0: 0.16,
            1: 0.15,
            2: 1.0,
            3: 0.22,
            4: 0.31,
            5: 0.19,
            6: 0.19,
            7: 1.0,
            8: 0.56,
            9: 0.381,
            10: 0.27,
            11: 0.93,
            12: 0.28,
            13: 0.16,
            14: 0.34,
            15: 0.37,
            16: 0.17,
            17: 0.41,
            18: 0.16,
            19: 0.24,
            20: 0.16,
            21: 0.22,
            22: 0.62,
            23: 1.0,
            24: 1.0,
            25: 1.0,
        }.get(i, 0.18)
        lines.append(x * (1.0 - amount) + v * amount)
    return np.uint8(np.clip(np.stack([*lines, x], axis=-1)[None, :, :] + 0.5, 0, 255))


def printfilm(im, i):
    import cv2 as cv

    v = curve(i)
    return cv.LUT(im, v) if v is not None else im
