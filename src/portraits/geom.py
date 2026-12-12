import os, ctypes as ct, cv2 as cv, numpy as np, sys
from pathlib import Path
from functools import lru_cache
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.ndimage import gaussian_filter1d
from studio.paths import CACHE as r, CAST, LIB, read_depth
from .mesh import unit, subdiv, normals, Mesh, METAL, GLASS

cv.setNumThreads(3)


def rot(rx=0, ry=0, rz=0):
    return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()


def img(n):
    return np.fromfile(r / "ref" / f"{n}.rgb", np.uint8).reshape(1080, 1440, 3)


def ref(n):
    return cv.imread(str(r / "ref" / f"{n}.jpg"), 0)


def depth(n):
    return read_depth(n)


def sat(x):
    return np.clip(x, 0.0, 1.0)


def ramp(a, b, x):
    u = sat((x - a) / (b - a))
    return u * u * (3.0 - 2.0 * u)


def rgb(a):
    return np.uint8(np.clip(a + 0.5, 0, 255))


def save(name, a):
    cv.imwrite(str(r / name), rgb(a)[:, :, ::-1] if a.ndim == 3 else rgb(a), [1, 96])


dll = ct.CDLL(str(LIB))
dll.fill.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int]
dll.fill.restype = None


def blank(w=864, h=648):
    b = np.zeros((h, w, 8), "f")
    b[:, :, 0] = -4000
    return b


def draw(buf, xyz, t, no, tag, uv=None):
    h, w, _ = buf.shape
    vert = np.ascontiguousarray(np.c_[xyz, no, tag, xyz[:, :2] if uv is None else uv], "f")
    t = np.ascontiguousarray(t, "i")
    dll.fill(buf.ctypes.data, w, h, vert.ctypes.data, t.ctypes.data, len(t))


@lru_cache(None)
def load(key):
    a = np.load(CAST / f"{key}.npz")
    p = a["p"].astype(float)
    t = a["t"]
    p[:, :3] *= 1000
    if key == "actor3":
        t = t[p[t[:, 0], 3] != METAL]
    return p, t


def pose(k):
    if k == 2:
        return [432, 206, 3.04, -2, 15, 0]
    if k == 3:
        return [391, 213, 2.95, -9, 8, 1]


def project(p, pa):
    tx, ty, s, rx, ry, rz = pa
    R = rot(rx, ry, rz)
    return ((p @ R.T) * [s, -s, 1] + [tx, ty, 0]), R


def one(k):
    p, t = load("actor" + str(k))
    v, R = project(p[:, :3], pose(k))
    b = blank()
    draw(b, v, t, p[:, 4:7] @ R.T, p[:, 3])
    return b


def remap_points(layer, u, v):
    return np.concatenate(
        [
            cv.remap(layer, u[j : j + 24576], v[j : j + 24576], cv.INTER_LINEAR).ravel()
            for j in range(0, len(u), 24576)
        ]
    )
