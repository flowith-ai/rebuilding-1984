"""Wide, smoothly varying exposure controls for the print. These are shared
across a shot and apply to the rendered film before the type is exposed."""

from optics import *
import cv2 as cv


@lru_cache(10)
def lights(i, w=64, h=48):
    y, x = np.mgrid[:h, :w].astype("f")
    x = (x + 0.5) / w
    y = (y + 0.5) / h
    L = [np.ones_like(x), x - 0.5, y - 0.5, (x - 0.5) * (y - 0.5) * 4]
    wx, wy = (0.147, 0.197) if i in [1, 5, 6] else (0.192, 0.221)
    for p in [0.075, 0.283, 0.5, 0.704, 0.92]:
        for q in [0.092, 0.357, 0.616, 0.913]:
            L.append(np.exp(-(((x - p) / wx) ** 2 + ((y - q) / wy) ** 2)))
    if i == 1:
        for p, q, wx, wy in [
            (0.486, 0.8, 0.109, 0.16),
            (0.558, 0.732, 0.071, 0.225),
            (0.523, 0.363, 0.114, 0.31),
            (0.812, 0.75, 0.176, 0.2),
            (0.261, 0.701, 0.157, 0.247),
            (0.565, 0.486, 0.075, 0.21),
        ]:
            L.append(np.exp(-(((x - p) / wx) ** 2 + ((y - q) / wy) ** 2)))
    return np.stack(L, 2)


def develop(img, i, n):
    p = lookups("pool", i, n)
    if p is None:
        return img
    b = lights(i)
    k = b.shape[-1]
    g = (b @ p[: k * 3].reshape(k, 3)).clip(-0.357, 0.484)
    lift = (b @ p[k * 3 :].reshape(k, 3)).clip(-0.156, 0.152)
    a = np.float32((1 + g))
    q = np.float32(255 * lift)
    h, w = img.shape[:2]
    x = cv.multiply(cv.cvtColor(img, cv.COLOR_RGBA2RGB), cv.resize(a, (w, h)), dtype=cv.CV_32F)
    return cv.cvtColor(cv.add(x, cv.resize(q, (w, h)), dtype=cv.CV_8U), cv.COLOR_RGB2RGBA)
