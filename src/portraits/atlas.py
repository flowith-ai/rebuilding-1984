from .actors import *
from .track import anchor
from .studio import wide, lum, blur, tint, mix, tile


def atlas(k):
    n0 = 235 if k == 2 else 250
    ns = (
        [226, 227, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241]
        if k == 2
        else [
            245,
            246,
            247,
            248,
            249,
            250,
            251,
            252,
            253,
            254,
            255,
            256,
            257,
            258,
            270,
            271,
            272,
            273,
        ]
    )
    base = pose(k)
    s = base[2]
    # Project each recovered surface point into multiple film exposures.
    h, w = 810, 1080
    res = w / 864.0
    y, x = np.mgrid[:h, :w].astype("f") / res
    b = blank(w, h)
    for v, t, j, no in fixed(k)[:2]:
        draw(b, (v * [s, -s, 1] + [*base[:2], 0]) * [res, res, 1], t, no, j)
    support = b[:, :, 4] != 0
    z = b[:, :, 0]
    xyz = np.stack(
        [(x - anchor[k][0]) / s, (anchor[k][1] - y) / s, np.maximum(z, -200) - anchor[k][2]], axis=2
    ).astype("f")
    frames = []
    depths = []
    weights = []
    for n in ns:
        pa = track(k)[n - 196]
        tx, ty, sc, yaw, pitch, roll = pa
        cam = cv.transform(xyz, np.float32(rot(pitch, yaw, roll)[:2]))
        u = cam[:, :, 0] * np.float32(s * sc) + np.float32(tx)
        v = -cam[:, :, 1] * np.float32(s * sc) + np.float32(ty)
        c = scene(n)
        good = c[:, :, 4] // 32 == k
        # Stop a few pixels short of the passing ear to exclude its defocused fringe.
        foreground = ((c[:, :, 4] // 32 < k) & (c[:, :, 4] != 0)).astype("u1")
        valid = (
            cv.erode(1 - foreground, cv.getStructuringElement(cv.MORPH_ELLIPSE, (37, 37))) * good
        )
        visible = cv.remap(valid.astype("f"), u, v, cv.INTER_LINEAR)
        rgb0 = cv.remap(img(n), u * (1440 / 864), v * (1440 / 864), cv.INTER_CUBIC)
        d = cv.remap(depth(n), u * (672 / 864), v * (672 / 864), cv.INTER_LINEAR)
        valid = (
            support
            * visible
            * ramp(0.0, 10.0, np.minimum(v, 648 - v))
            * ramp(0.0, 10.0, np.minimum(u, 864 - u))
        )
        # Suppress bright contamination near the silhouette. Estimate per-frame relief.
        foot = ((x - base[0]) ** 2 + (y - base[1]) ** 2 < 150**2) & (valid > 0.5)
        med = np.percentile(d[foot], [5, 50, 95])
        dep = (d - med[1]) / max(0.055, med[2] - med[0])
        l = lum(rgb0)
        valid *= ramp(227, 178, l)
        wt = np.exp(-0.5 * ((n - n0) / 6.5) ** 2) + 0.16
        weights.append(valid * float(wt))
        frames.append(rgb0)
        depths.append(dep.astype("f"))
    f = np.stack(frames).astype("f")
    wgt = np.stack(weights).astype("f")

    def avg(a, c):
        return (a * c).sum(0) / (c.sum(0) + 1.0e-5)

    g = np.mean(f, axis=-1)
    delta = g - avg(g, wgt)
    robust = wgt / (1.0 + (delta / (15.0 + 0.18 * g)) ** 2)
    A = np.stack([avg(f[:, :, :, j], robust) for j in range(3)], axis=2)
    D = avg(np.stack(depths), robust)
    W = sat(wgt.sum(0) / 2.1)
    pick = ns.index(n0)
    A = mix(A, frames[pick].astype("f"), 0.43 * sat(wgt[pick]))
    # Suppress high light from the edge of the photographed set. Use a visibility mask for unobserved areas.
    W *= ramp(0.0, 0.72, blur(W, 8.0))
    W *= ramp(240.0, 182.0, lum(A))
    W = blur(W, 2.2)
    np.savez(r / f"tex{k}.npz", image=rgb(A), depth=D, weight=W)
    log = 275.0 * ((lum(A) + 6.0) / 260.0) ** 0.52 - 39.0
    plate = rgb(mix(tint(log), np.array([22.0, 28.0, 36.0]), 1 - W))
    save(f"tex{k}.jpg", cv.resize(plate, (576, 432), interpolation=cv.INTER_AREA))
    print(k, "done")


if __name__ == "__main__":
    # The atlas derives from the fitted base, before fine displacement.
    from . import actors

    actors.make_atlas = True
    for k in [2, 3]:
        atlas(k)
