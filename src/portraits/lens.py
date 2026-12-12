from .actors import *


def optics(n, b):
    h, w = b.shape[:2]
    # Render the curved glass in front of its own portrait, behind any nearer figure.
    v, t, j, no = list(moving(n, 3))[-1]
    from .studio import swing, cast, blur

    v = v.copy()
    vx = v[:, 0].copy()
    vy = v[:, 1].copy()
    kx = swing(n)
    focus = cast(n)
    v[:, 0] -= kx * ((focus - 3) * 8.1 + (v[:, 2] - 17) * 0.067)
    v[:, 1] += kx * ((focus - 3) * 0.91 + v[:, 2] * 0.0062)
    v[:, 2] -= 3.0 * 380.0
    lens = blank(w, h)
    draw(lens, v * [w / 864, h / 648, 1], t[j[t[:, 0]] == 16], no, j, np.c_[vx, vy])
    visible = (lens[:, :, 4] > 0) & (lens[:, :, 0] > b[:, :, 0] - 0.008) & (b[:, :, 4] // 32 == 3)
    # Reflected strip lights in the tunnel, at an oblique angle.
    nx, ny, nz = lens[:, :, 1:4].transpose(2, 0, 1)
    nx, ny, nz = [a * np.sign(nz) for a in (nx, ny, nz)]
    bend = 0.27 * (1.0 - ramp(247, 274, n))
    u = nx + 0.11 * ny - 0.102 + bend * 0.11
    v = ny - 0.16 * nx - 0.070
    peak = np.exp(-np.minimum((u / 0.043) ** 4 + (v / 0.052) ** 4, 20))
    rim = sat((1.0 - nz) * 7.0)
    glint = (9 * rim + 14 * peak + 6 * sat(nz - 0.35)) * visible.astype("f")
    return blur(glint, 1.7)
