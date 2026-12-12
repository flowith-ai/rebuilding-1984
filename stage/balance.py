"""A final broad light pass. Preserve facial detail and film grain by using the
low-frequency exposure of the rendered plate for the contrast pivot."""

from optics import *
from pool import lights
import cv2 as cv


def balance(im, i, n):
    if i == 25 and n >= 1269:
        return im
    curve = lookups("balance", i, n)
    if curve is None:
        return im
    h, w = im.shape[:2]
    b = lights(i)
    k = b.shape[-1]
    a = (b @ curve[: 3 * k].reshape(k, 3)).clip(-0.343, 0.279)
    d = (b @ curve[3 * k :].reshape(k, 3)).clip(-0.108, 0.121)
    power = {
        1: 0.653,
        2: 0.69,
        3: 0.722,
        5: 0.942,
        6: 0.855,
        7: 0.665,
        9: 0.772,
        10: 0.674,
        12: 0.576,
        16: 0.66,
        18: 0.748,
        20: 0.706,
        25: 0.619,
    }[i]
    if i == 25:
        power *= float(np.clip((1269.0 - n) / 13.0, 0.0, 1.0))
    # Work in camera-relative coordinates. The remaining high spatial
    # frequencies receive a smaller adjustment to preserve local contrast.
    proxy = cv.resize(im, (128, 96), interpolation=cv.INTER_AREA)[:, :, :3].astype("f") / 255.0
    avg = cv.GaussianBlur(proxy, (9, 9), 2.15)
    avg = cv.resize(avg, (64, 48), interpolation=cv.INTER_AREA)
    bias = (avg - 0.157) * a + d
    intensity = 0.352
    g = np.float32(1.0 + intensity * power * a)
    o = np.float32(255 * power * (bias - intensity * avg * a))
    lit = cv.multiply(cv.cvtColor(im, cv.COLOR_RGBA2RGB), cv.resize(g, (w, h)), dtype=cv.CV_32F)
    return cv.cvtColor(cv.add(lit, cv.resize(o, (w, h)), dtype=cv.CV_8U), cv.COLOR_RGB2RGBA)
