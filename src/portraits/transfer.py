from .actors import *
from .track import anchor


@lru_cache(None)
def reference(k):
    data = np.load(r / f"tex{k}.npz")
    F = data["image"].astype("f")
    base = cv.GaussianBlur(F, (0, 0), 4.0)
    return np.dstack([F, data["weight"]]).astype("f"), (F - base)


def stabilize(n, a, b):
    from .studio import mix, tile, lum

    k = 2 if n < 245 else 3
    amp = ramp(213, 225, n) * ramp(245, 240, n) if k == 2 else ramp(245, 249, n) * ramp(274, 270, n)
    if amp <= 0.0001:
        return a
    mask = b[:, :, 4] // 32 == k
    tex, enhance = reference(k)
    x, y, size, yaw, pitch, roll = track(k)[n - 196]
    s = pose(k)[2]
    X, Y, Z = anchor[k]
    ray = np.stack(
        [
            (b[:, :, 6] * 0.6 - x) / (s * size),
            (y - b[:, :, 7] * 0.6) / (s * size),
            b[:, :, 0] + 380 * k - Z,
        ],
        axis=2,
    ).astype("f")
    c = cv.transform(ray, np.float32(rot(pitch, yaw, roll).T[:2]))
    u = np.float32((X + c[:, :, 0] * s) * 1.25)
    v = np.float32((Y - c[:, :, 1] * s) * 1.25)
    layer = cv.remap(tex, u, v, cv.INTER_CUBIC)
    detail = cv.remap(enhance, u, v, cv.INTER_LINEAR)
    confidence = ramp(2.0, 14.0, cv.GaussianBlur(mask.astype("f"), (0, 0), 5.0) * 15.0)
    confidence *= sat(layer[:, :, 3]) * mask
    confidence *= ramp(48.0, 12.0, cv.GaussianBlur(abs(lum(a) - lum(layer[:, :, :3])), (0, 0), 5.0))
    confidence *= ramp(0.13, 0.58, b[:, :, 3])
    weight = confidence * amp
    # Preserve the moving light on the spectacle, stabilize only the skin.
    weight *= np.where(b[:, :, 4] % 32 == 9, 0.0, 1.0)
    weight *= ramp(3.0, 18.0, lum(a))
    return a + tile(weight) * (0.104 * (layer[:, :, :3] - a) + 0.25 * detail)
