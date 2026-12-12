from .geom import *
from scipy.spatial import cKDTree


def surface(k, v, j, no):
    # Local, confidence-limited displacement on the visible side of the face.
    # Depth bands contribute broad relief, attenuated texture adds folds.
    tex = np.load(r / f"tex{k}.npz")
    C = cv.cvtColor(tex["image"], cv.COLOR_RGB2GRAY)
    I = 280.0 * ((C.astype("f") + 6.0) / 260.0) ** 0.52 - 39.0
    D = tex["depth"]
    W = tex["weight"]

    def filt(a, s):
        return cv.GaussianBlur(a, (0, 0), s)

    def filtmask(a, s):
        return filt(a * W, s) / (filt(W, s) + 0.0001)

    med = filtmask(I, 3.8) - filtmask(I, 11.0)
    wide = filtmask(D, 7.0) - filtmask(D, 20.0)
    texel = 1.1 * np.tanh(3.6 * wide) + 0.38 * np.tanh(med / 32.0)
    x, y, z = v.T
    tx, ty, s = pose(k)[:3]
    u = np.float32((tx + x * s) * 1.25)
    v0 = np.float32((ty - y * s) * 1.25)
    mask = ramp(-20, 13, z) * ramp(0.32, 0.83, no[:, 2]) * ramp(-105, -81, y) * (j == 3)
    mask *= 1.0 - ramp(12, 4, np.abs(y)) * ramp(0.0, 18, abs(x))
    mask *= 1.0 - ramp(12, 3, abs(y + 66)) * ramp(34, 19, abs(x))
    # Keep the separate eyelids, nostrils and rim in contact.
    if k == 3:
        mask *= ramp(-3, -28, y) + ramp(9, 45, y)
    xyz = v.copy()
    dz = mask * remap_points(W * texel, u, v0)
    xyz[:, 2] += dz
    return xyz


def fuse(parts):
    # Normal blending along the intersecting neck skins. The two parts remain
    # individually addressable for inspection and reuse.
    for i in [0, 1]:
        v, t, j, no = parts[i]
        u, f, l, n = parts[1 - i]
        cand = (v[:, 1] < -38) & (v[:, 1] > -127) & (v[:, 2] < 3.0)
        idx = np.flatnonzero(cand)
        right = np.unique(f[:, :3])
        dd, ii = cKDTree(u[right]).query(v[idx], k=6)
        desired = unit(n[right[ii]].mean(1))
        w = ramp(13.0, 1.0, dd[:, 0]) * 0.50 * ramp(-0.5, 0.0, (no[idx] * desired).sum(1))
        no[idx] = unit(no[idx] + w[:, None] * (desired - no[idx]))
