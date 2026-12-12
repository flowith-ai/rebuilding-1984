"""Orbit the lead marcher or three seated actors in the native viewer."""

from film import *
from benches import sit


@lru_cache(None)
def floor():
    b = Mesh()
    b.box((0, -0.019, 0), (4.21, 0.037, 6.64), (0.064, 0.083, 0.108), STEEL)
    for s in range(-8, 9):
        b.box((s * 0.25, 0.0, 0), (0.0012, 0.0002, 6.64), silver, METAL)
        b.box((0, 0.0, s * 0.375), (4.21, 0.0002, 0.0014), silver, METAL)
    return b


def studied(n):
    return 105 <= n < 183 or 576 <= n < 653 or 1205 <= n < 1265


def isolate(f, n, mode, yaw=0.0, orbit=False):
    if n < 183:
        z = -1.58 + (n - 105) * 0.0324
        walk_man(f, n, T(0, 0, z), 0, 1, mask)
        f.add(floor(), T(0, 0, -0.32), cast=False)
        wave = sin(pi * (n - 105) / 77.0) ** 2 if orbit else 0.0
        angle = -0.21 - 1.01 * wave + yaw
        aim = v(0, 0.827, z)
        eye = aim + v(4.5 * sin(angle), -0.118, 4.5 * cos(angle))
        h = 2.075
        return f.draw(
            n,
            1,
            eye,
            aim,
            h,
            mode=mode,
            key=(0.726, 0.477, 0.388),
            lens=0.0,
            anchor=aim,
            extent=1.16,
            bloom=0.16,
        )
    else:
        for j in range(3):
            x = 0.605 * j + (0.013 if j > 1 else -0.048 if j == 1 else 0.0)
            z = 0.018 * sin(j * 1.67)
            if n >= 1205 and j == 1:
                x -= 0.012
                z -= 0.052
            sit(f, n, z, x, 0, 23 + j * 7, n >= 1205, row=0, place=j)
        aim = v(0.406, 0.944, 0)
        phase = (n - 1205.0) / 59.0 if n >= 1205 else (n - 576.0) / 76.0
        angle = -0.826 - 0.133 * phase + yaw
        if orbit:
            angle += 0.561 * sin(phase * pi) ** 2
        eye = aim + v(3.1 * sin(angle), -0.157, 3.1 * cos(angle))
        h = 1.17 - 0.136 * phase
        return f.draw(
            n,
            11 if n >= 1205 else 5,
            eye,
            aim,
            h,
            mode=mode,
            key=(0.89, 0.31, 0.49),
            lens=0.0,
            anchor=aim,
            extent=1.43,
            bloom=0.13,
        )
