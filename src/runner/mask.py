from .rim import streak
from .inputs import *

from functools import lru_cache
import sys

X, Y = np.meshgrid(np.arange(720, dtype="f") + 0.5, np.arange(540, dtype="f") + 0.5)


def sat(a):
    return np.clip(a, 0, 1)


def smooth(a):
    x = sat(a)
    return x * x * (3 - 2 * x)


def blk(a, r):
    return cv.boxFilter(a, -1, (2 * r + 1,) * 2)


def guided(g, b, r=4, eps=42):
    i = blk(g, r)
    p = blk(b, r)
    A = (blk(g * b, r) - i * p) / (blk(g * g, r) - i * i + eps)
    return sat(blk(A, r) * g + blk(p - A * i, r))


def disk(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def connected(img):
    m, c, st, _ = cv.connectedComponentsWithStats(img.astype("uint8"), connectivity=8)
    if m <= 1:
        raise ValueError("No foreground")
    return (c == 1 + np.argmax(st[1:, 4])).astype("uint8")


def draft(n, d, C, z):
    r, g, b = cv.split(C.astype("f"))
    if n < 428:
        threshold = (
            (0.256 if n < 400 else 0.229)
            + 0.0049 * np.maximum(np.abs(X - 350) - 143, 0)
            + 0.125 * sat((Y - 220) / 170)
        )
        threshold = np.minimum(threshold, 0.707)
        if n >= 415:
            threshold -= 0.092
        key = (d > threshold) & (X > 50) & (X < 670)
        key &= (np.abs(X - 355) < 205) | ((Y > 275) & (Y < 534))
    elif n <= 575:
        t = (n - 521) / 54
        threshold = 0.221 + 0.047 * t + 0.0054 * np.maximum(np.abs(X - 367) - 111, 0)
        key = (d > threshold) & (X > 174) & (X < 563)
        fg = (
            ((b - r) < 16)
            & ((b < 142) | (b < r - 21) | (d > 0.352 + 0.06 * t))
            & (Y > 445)
            & (np.abs(X - 363) < 73)
        )
        key = (key & (Y < 455)) | fg
    elif n <= 836:
        t = (n - 765) / 71
        xmid = 344.0 + t * 6
        top = 342 - 27 * t - 19 * t * t
        dx = np.abs(X - xmid)
        base = 0.079 + 0.058 * t + 0.118 * t * t
        key = (d > base) & (dx < 45 + 16 * t) & (Y > top - 21) & (Y < 407)
        edge = cv.dilate(np.uint8(d < 0.04 + base * 0.06), disk(12)) > 0
        key &= (dx < 29 + t * 5) | (edge & (d < 0.158 + 0.24 * t + 0.19 * t * t))
        foot = (
            ((b - r) < 22)
            & ((b < 146) | (b < r + 6))
            & (dx < 23 + t * 13)
            & (Y >= 399)
            & (Y < 452 + 63 * t)
        )
        key &= (dx < 27 + 10 * t) | ((Y > top + 14) & (Y < 393) & (b < 99) & (d < base * 2.18))
        key &= (dx < 26) | (Y < (396 - 22 * t))
        foot = (
            ((b - r) < (17.0 - 10 * sat((Y - 430) / 14) - 5 * sat((Y - 475) / 12)))
            & ((b < 127) | (b < r + 1))
            & (dx < 23 + t * 9)
            & (Y >= 399)
            & (Y < 447 + 41 * t + 32 * t**3)
        )
        key |= foot
    else:
        threshold = (
            0.261
            + 0.178 * sat((Y - 312) / 126)
            + 0.173 * sat((265 - X) / 185)
            - 0.111 * sat((X - 350) / 200)
        )
        threshold += 0.14 * sat((Y - 304) / 60) if n >= 1081 else 0.05 * sat((Y - 343) / 60)
        key = d > threshold
        key &= (X > 76) | (Y < 350)
        key &= (X > 180) | (Y < 411)
        key &= (X < 590) | (Y < 341)
        key &= (X < 520) | (Y < 416)
        key &= (X > 190) | (Y < 358)
        if 1076 <= n <= 1082:
            m = streak(n)
            cv.line(
                m,
                (
                    125,
                    round(
                        2.4
                        * {1076: 151, 1077: 151, 1078: 104, 1079: 77, 1080: 45, 1081: 45, 1082: 19}[
                            n
                        ]
                    ),
                ),
                (
                    275,
                    round(
                        2.4
                        * {1076: 72, 1077: 72, 1078: 80, 1079: 68, 1080: 55, 1081: 55, 1082: 50}[n]
                    ),
                ),
                1,
                39,
            )
            key |= m > 0.6
    a = connected(cv.morphologyEx(key.astype("uint8"), cv.MORPH_CLOSE, disk(1)))
    return a


def matte(n, d, C, z):
    s = cv.resize(C, (720, 540), interpolation=cv.INTER_AREA)
    a = draft(n, d, s, z)
    # Edge-aware alpha, estimated at half resolution and refined against the unscaled plate.
    sm = cv.GaussianBlur(a.astype("f"), (0, 0), 1.26 if n < 940 else 1.63)
    g = cv.cvtColor(s, cv.COLOR_RGB2GRAY).astype("f")
    edge = guided(g, sm, 4, 43.0)
    alpha = smooth((0.72 * edge + 0.28 * sm - 0.117) * 1.31)
    if n >= 943:
        alpha = np.maximum(alpha, streak(n) * 0.994)
        # Reconnect fast exposure arcs lost to low confidence near the lamps.
        links = {
            1076: [(64, 151), (79, 160), (105, 151)],
            1078: [(51, 105), (64, 114), (84, 120), (109, 113)],
            1079: [(48, 75), (58, 87), (82, 102), (104, 98)],
            1080: [(59, 44), (74, 68), (91, 85), (106, 88)],
            1082: [(77, 14), (72, 30), (80, 56)],
        }
        if ref(n) in links:
            patch = np.zeros_like(alpha)
            cv.polylines(
                patch, [np.int32(np.float32(links[ref(n)]) * 2.4)], False, 1.0, 22, cv.LINE_AA
            )
            alpha = np.maximum(alpha, cv.GaussianBlur(patch, (0, 0), 4.4))
        # Remove the old light sources where the background shows through long exposures.
        if 998 <= n <= 1006 or 1076 <= n <= 1082:
            hot = smooth((108 - X / 2.4) / 18) * smooth((180 - Y / 2.4) / 25)
            if n <= 1006:
                hot *= smooth((94 - X / 2.4) / 16)
            fade = smooth((g - 54) / 84)
            alpha *= 1.0 - hot * fade
            from .rim import track

            if ref(n) in track:
                i, j, x, y, w, t = track[ref(n)]
                px = X / 2.4
                py = Y / 2.4
                q = (px - i) * (x - i) + (py - j) * (y - j)
                length = (x - i) ** 2 + (y - j) ** 2
                line = j + (y - j) * q / length
                e = abs(py - line)
                narrow = smooth((w * 0.76 - e) / (0.69 * w)) * smooth((q / length + 0.07) * 16.0)
                alpha = np.maximum(alpha, narrow * 0.86 * hot)
    if 521 <= n < 576:
        # A floor reflection and a pale sole may share intensity. Keep warm shoe pixels.
        r, g, b = cv.split(s.astype("f"))
        strip = (
            (Y > 448) & (Y < 517) & (d < 0.373 + 0.053 * (n - 521) / 54) & (b > 130) & (r - b < 23)
        )
        if n < 541:
            strip |= (Y > 470) & (b > 139) & (r - b < 24)
        alpha[strip] *= 0.045
        alpha *= cv.GaussianBlur(connected(alpha > 0.26).astype("f"), (0, 0), 1.41) * 0.68 + 0.32
    return cv.resize(alpha, (1440, 1080), interpolation=cv.INTER_LINEAR)
