"""Geometry in metres, Y up. Actors face +Z in bind pose."""

from math import sin, cos, pi, sqrt, atan2, acos
from functools import lru_cache
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

a = np.array
I = np.eye(4)


def v(x, y, z):
    return np.array([x, y, z], float)


def unit(x):
    return x / np.maximum(1e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def frame(x, y, z, o=(0, 0, 0)):
    m = I.copy()
    m[:3, :3] = np.column_stack((x, y, z))
    m[:3, 3] = o
    return m


def T(x, y, z):
    m = I.copy()
    m[:3, 3] = (x, y, z)
    return m


def S(x, y=None, z=None):
    return np.diag([x, x if y is None else y, x if z is None else z, 1.0])


def X(x):
    c, s = cos(x), sin(x)
    return frame((1, 0, 0), (0, c, s), (0, -s, c))


def Y(x):
    c, s = cos(x), sin(x)
    return frame((c, 0, -s), (0, 1, 0), (s, 0, c))


def Z(x):
    c, s = cos(x), sin(x)
    return frame((c, s, 0), (-s, c, 0), (0, 0, 1))


def xf(m, p):
    return np.asarray(p) @ m[:3, :3].T + m[:3, 3]


def look(eye, target, roll=0):
    z = unit(a(eye) - target)
    x = unit(np.cross([0, 1, 0], z))
    return frame(x, np.cross(z, x), z, eye) @ Z(roll)


def segment(p, q, up=(0, 0, 1)):
    p = a(p)
    q = a(q)
    y = q - p
    x = np.cross(y, up)
    if x @ x < 1e-10:
        x = np.cross(y, [1, 0, 0])
    x = unit(x)
    return frame(x, y, unit(np.cross(x, y)), p)


def smooth(lo, hi, x):
    f = np.clip((x - lo) / (hi - lo), 0, 1)
    return f * f * (3 - 2 * f)


def bell(x):
    return np.exp(-x * x)


def subdiv(p, q):
    # One Catmull-Clark level, kept as quads for topology inspection
    e = np.stack([q, np.roll(q, -1, axis=1)], axis=2).reshape(-1, 2)
    e.sort(axis=1)
    k = e[:, 0] * len(p) + e[:, 1]
    _, ids, inv, num = np.unique(k, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1, 4)
    e = e[ids]
    f = p[q].mean(1)
    r = p[e].mean(1)
    ep = r * 2
    np.add.at(ep, inv, np.broadcast_to(f[:, None, :], (len(q), 4, p.shape[1])))
    ep /= 4
    ep[num == 1] = r[num == 1]
    deg = np.bincount(q.ravel(), minlength=len(p)).clip(1)[:, None]
    vp = np.zeros_like(p)
    np.add.at(vp, q, np.broadcast_to(f[:, None], (len(q), 4, p.shape[1])))
    np.add.at(vp, e, np.broadcast_to(2 * r[:, None], (len(e), 2, p.shape[1])))
    vp = (vp / deg + p * (deg - 3)) / deg
    idx = e[num == 1].ravel()
    vp[idx] = p[idx]
    mid = inv + len(p)
    fi = np.broadcast_to(np.arange(len(f))[:, None] + len(p) + len(e), q.shape)
    return np.vstack([vp, ep, f]), np.stack([q, mid, fi, np.roll(mid, 1, axis=1)], axis=2).reshape(
        -1, 4
    )


def grid(r, k, loop=True):
    co = np.arange(r * k, dtype="i").reshape(r, k)
    i = co[:-1, : k if loop else k - 1]
    j = np.roll(co, -1, axis=1)[:-1, : i.shape[1]]
    return np.stack([i, j, j + k, i + k], axis=2).reshape(-1, 4)


def normals(p, t):
    no = np.zeros_like(p, dtype=float)
    n = np.cross(p[t[:, 2]] - p[t[:, 0]], p[t[:, -1]] - p[t[:, 1]])
    for j in range(t.shape[1]):
        np.add.at(no, t[:, j], n)
    return unit(no)


# Material numbers are shared with stage.metal.
(
    STEEL,
    CLOTH,
    SKIN,
    FACE,
    WOMAN,
    EYE,
    HAIR,
    WALL,
    BLACK,
    METAL,
    LIGHT,
    MONITOR,
    WHITE,
    RED,
    TILES,
    BILL,
    GLASS,
    PRINT,
    CRT,
    ORAL,
    CONCRETE,
    GLINT,
    RUBBER,
) = range(23)
ink = (0.077, 0.09, 0.117)
iron = (0.26, 0.31, 0.37)
flesh = (0.72, 0.45, 0.315)
grey = (0.47, 0.49, 0.51)
silver = (0.74, 0.77, 0.80)


class Mesh:
    def __init__(self):
        self.v = []
        self.t = []
        self.n = 0

    def add(self, p, q, col, tag=0, n=None, M=None, wt=0, mask=7):
        p = np.asarray(p, float).reshape(-1, 3)
        q = np.asarray(q, dtype="i")
        if n is None:
            n = normals(p, q)
        if M is not None:
            p = xf(M, p)
            n = unit(n @ np.linalg.inv(M[:3, :3]))
        b = np.empty((len(p), 12), "f")
        b[:, :3] = p
        b[:, 3] = tag
        b[:, 4:7] = n
        b[:, 7] = wt
        b[:, 8:11] = col
        b[:, 11] = 1
        if q.shape[1] == 4:
            tr = np.empty((2 * len(q), 4), "i")
            tr[::2, :3] = q[:, [0, 1, 2]]
            tr[1::2, :3] = q[:, [0, 2, 3]]
            tr[::2, 3] = mask & 5
            tr[1::2, 3] = mask & 3
        else:
            tr = np.empty((len(q), 4), "i")
            tr[:, :3] = q
            tr[:, 3] = mask
        tr[:, :3] += self.n
        self.n += len(p)
        self.v.append(b)
        self.t.append(tr)

    def merge(self, m, M=I):
        b, tr = m.done()
        b = b.copy()
        tr = tr.copy()
        b[:, :3] = xf(M, b[:, :3])
        b[:, 4:7] = unit(b[:, 4:7] @ np.linalg.inv(M[:3, :3]))
        tr[:, :3] += self.n
        self.n += len(b)
        self.v.append(b)
        self.t.append(tr)

    def done(self):
        if len(self.v) > 1:
            self.v = [np.concatenate(self.v)]
            self.t = [np.concatenate(self.t)]
        return self.v[0], self.t[0]

    def box(self, o, size, col, tag=0, m=I):
        r = a(size) * 0.5
        p = (
            a(
                [
                    [-1, -1, -1],
                    [1, -1, -1],
                    [1, 1, -1],
                    [-1, 1, -1],
                    [-1, -1, 1],
                    [1, -1, 1],
                    [1, 1, 1],
                    [-1, 1, 1],
                ]
            )
            * r
            + o
        )
        f = a([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [1, 2, 6, 5], [0, 4, 7, 3]])
        self.add(p[f].reshape(-1, 3), np.arange(24).reshape(-1, 4), col, tag, M=m)

    def orb(self, o, r, col, tag=0, k=16, l=10, m=I, wt=0):
        t, h = np.meshgrid(
            np.arange(k) * 2 * pi / k, np.linspace(-pi / 2 + 0.00003, pi / 2 - 0.00003, l + 1)
        )
        u = np.stack([np.sin(t) * np.cos(h), np.sin(h), np.cos(t) * np.cos(h)], axis=2).reshape(
            -1, 3
        )
        self.add(u * r + o, grid(l + 1, k), col, tag, n=unit(u / r), M=m, wt=wt)

    def lathe(self, profile, col, tag=0, k=20, m=I, f=0, steps=0, seed=0, power=1, mask=7):
        # Columns are height, half width, half depth and optional z and x offsets
        prof = np.asarray(profile)
        if steps:
            prof = PchipInterpolator(prof[:, 0], prof, axis=0)(
                np.linspace(prof[0, 0], prof[-1, 0], steps)
            )
        t, y = np.meshgrid(np.arange(k) * 2 * pi / k, prof[:, 0])
        d = (y - y.min()) / (y.ptp() if hasattr(y, "ptp") else np.ptp(y))
        b = np.sin(t)
        c = np.cos(t)
        if power != 1:
            b = np.sign(b) * abs(b) ** power
            c = np.sign(c) * abs(c) ** power
        a0 = seed * 3.17
        if f:
            l = d * 6 + t * 0.45 + a0
            u = 1 + f * (
                0.29 * np.sin(9 * t + 1.8 * np.sin(l))
                + 0.23 * np.sin(15 * t - 3 * d + a0)
                + 0.11 * np.sin(21 * t + 6 * d)
                + 0.18 * np.sin(5 * t + 13 * d)
                + 0.41 * np.sin(d * 26 + 3 * np.sin(3 * t + d * 5) + a0) ** 3
                + 0.38 * np.cos(d * 45 + 2 * t + 4 * np.sin(5 * t + d * 9)) ** 5
                + 0.31 * np.sin(5 * t - d * 11)
                + 0.27 * np.sin(12 * t + 2.4 * np.sin(13 * d + 4 * t) + a0) ** 7
            )
        else:
            u = 1
        x = b * u * prof[:, 1, None]
        z = c * u * prof[:, min(2, prof.shape[1] - 1), None]
        if prof.shape[1] >= 4:
            z += prof[:, 3, None]
        if prof.shape[1] >= 5:
            x += prof[:, 4, None]
        self.add(np.stack([x, y, z], axis=2), grid(len(prof), k), col, tag, M=m, mask=mask)

    def pipe(self, p, q, r, col, tag=0, k=10, m=I):
        self.lathe([(0, 0.00001), (0, r), (1, r), (1, 0.00001)], col, tag, k, m @ segment(p, q))

    def cord(self, points, r, col, tag=0, k=8, steps=0, m=I):
        points = np.array(points, float)
        if steps:
            points = CubicSpline(np.linspace(0, 1, len(points)), points)(np.linspace(0, 1, steps))
        tang = unit(np.gradient(points, axis=0))
        u = unit(np.cross(tang, np.eye(3)[np.argmin(np.max(abs(tang), axis=0))]))
        side = unit(np.cross(u, tang))
        ang = np.arange(k)[None, :, None] * 2 * pi / k
        norm = u[:, None] * np.sin(ang) + side[:, None] * np.cos(ang)
        self.add(
            points[:, None, :] + norm * np.asarray(r).reshape(-1, 1, 1),
            grid(len(points), k),
            col,
            tag,
            n=norm.reshape(-1, 3),
            M=m,
        )

    def ring(self, o, r, h, col, tag=0, k=48, m=I):
        t = np.arange(k + 1) * 2 * pi / k
        self.cord(np.stack([r * np.sin(t), r * np.cos(t), t * 0], axis=1) + o, h, col, tag, 7, m=m)

    def cheap(self, cell):
        b, q = self.done()
        _, i, j = np.unique(
            np.int32(np.c_[b[:, :3] / cell, b[:, 3]]),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        t = j.reshape(-1)[q[:, :3]]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 0] != t[:, 2]) & (t[:, 2] != t[:, 1])
        m = Mesh()
        m.v = [b[i]]
        m.t = [np.ascontiguousarray(np.c_[t[ok], q[ok, 3]], "i")]
        m.n = len(i)
        return m
