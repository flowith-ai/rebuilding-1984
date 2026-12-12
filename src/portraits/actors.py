from .sculpt import *

make_atlas = False
from .track import manual_keys, align, register, fitted


@lru_cache(None)
def track(k):
    if k == 2 or k == 3:
        a = np.load(fitted(f"pose{k}.npy"))
        g = manual_keys(k)
        n = np.arange(len(a)) + 196
        u = (ramp(206, 210, n) if k == 2 else ramp(218, 224, n))[:, None]
        a += (1.0 - u) * (g - a)
        if k == 3:
            offset = np.array(
                [
                    [216, 0, 0],
                    [220, -24, 13],
                    [224, -12, 7],
                    [226, -10, 5],
                    [230, -22, 7],
                    [235, -12, 0],
                    [239, 0, 0],
                    [245, 0.0, 0.0],
                    [249, 1.0, -0.8],
                    [253, 0.0, -1.0],
                    [263, 1.0, -1.0],
                    [271, 2.0, 0.0],
                    [273, 2.0, 1.0],
                ]
            )
            a[:, :2] += PchipInterpolator(offset[:, 0], offset[:, 1:], axis=0)(np.maximum(n, 216))
        return register(k, a)
    a = manual_keys(k)
    n = np.arange(len(a)) + 196
    if k == 0:
        a[:, 0] += 76.0
        a[:, 1] -= 5.0
    if k == 1:
        keys = np.array(
            [
                [196, -8, -1],
                [201, 4, 1],
                [206, 0, 0],
                [210, -4, -1],
                [213, 6, 0],
                [215, 10, 2],
                [218, -14, 8],
                [220, -22, 7],
                [222, -28, 2],
                [224, -12, -3],
                [226, -5, 1],
                [228, 10, 3],
                [230, 6, 0],
                [232, 21, 2],
                [235, 14, -3],
                [238, 9, -3],
                [240, 13, -2],
                [242, 13, 4],
                [244, 8, 9],
                [247, 0, 0],
            ]
        )
        a[:, :2] += PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)(np.minimum(247, n))
    if k == 4:
        a[:, 1] += 48.0
        a[:, 2] *= 0.89
    return a


def maskparts(k):
    pa = [564, 238, 2.79, -3, 14, 1] if k else [926, 137, 3.27, 1, 22, 3]
    out = []
    for name, org in [
        ("actor" + str(k), [0.0, 0.0, 0.0]),
        ("mask", [0, -6, -2]),
        ("neck" + str(k), [0, -693, -64]),
        ("coat", [-14, -723, -85]),
    ]:
        if k == 0 and name == "mask":
            continue
        p, t = load(name)
        v = p[:, :3] + org
        if name.startswith("actor"):
            v = v * [1.0, 1.03, 1.0]
        V = project(v, pa)[0]
        if k:
            x, y, z = V.T
            outer = ramp(457, 289, x)
            x += outer * (29 + 8 * ramp(0, -57, z))
            y += outer * (32.0 * np.exp(-(((y - 327) / 152) ** 2)))
            if name == "mask":
                y -= 21.0 + ramp(210, 465, y) * 22.0
                x -= ramp(400, 527, y) * 29.0 + ramp(511, 592, y) * 32.0
                y -= ramp(377, 449, y) * 10.0
                x += outer * 23
            elif name == "actor" + str(k):
                x -= 9 * ramp(351, 265, x)
                y -= 7.0 * np.exp(-(((y - 218) / 40.0) ** 2))
        out.append((V, t, p[:, 3]))
    return out


@lru_cache(None)
def fixed(k):
    parts = make(k) if k in (2, 3) else maskparts(k)
    out = []
    for i, (v, t, j) in enumerate(parts):
        u = v if k in (2, 3) else v * [1, -1, 2.92]
        no = normals(u, t[:, :3])
        if np.mean(no[u[:, 2] > np.percentile(u[:, 2], 80.0), 2]) < 0:
            no = -no
        if k in (2, 3) and len(out) == 0 and not make_atlas:
            from .finalforms import surface

            v = surface(k, v, j, no)
            no = normals(v, t[:, :3])
        out.append((v, t, j, no))
    if k in (2, 3) and not make_atlas:
        from .finalforms import fuse

        fuse(out)
    return out


def moving(n, k):
    pa = track(k)[n - 196]
    for v, t, j, no in fixed(k):
        if k in (2, 3):
            V, R = align(k, v, pa)
        else:
            x, y, s = pa
            R = np.eye(3)
            x0, y0 = (620, 127) if k == 0 else (582, 218)
            V = (v - [x0, y0, 0]) * [s, s, 1] + [x, y, 0]
        yield V, t, j, no @ R.T


def scene(n, ks=(4, 3, 2, 1, 0), w=864, h=648):
    buf = blank(w, h)
    for k in ks:
        if (k == 0 and n >= 222) or (k == 1 and n > 250):
            continue
        for v, t, j, no in moving(n, k):
            v = v.copy()
            v[:, 2] -= k * 380.0
            if v[:, 0].min() > 864 or v[:, 0].max() < 0:
                continue
            if k == 3 and np.max(j) == 16:
                t = t[j[t[:, 0]] != 16]
            draw(buf, v * [w / 864, h / 648, 1], t, no, j + k * 32.0)
    return buf
