"""Close inspection of the same pose in a second, subject-tracking camera."""

from film import *
from dynamics import clips
from kinematics import recorded, approach


def featured(n):
    return any(start <= n < end for start, end in clips)


def detail(f, n, mode, yaw=0.0, height=None):
    i = tc(n)
    t = fraction(n)
    M = recorded(n)[4]
    eyes = M[:3, 3]
    if i in (2, 7):
        z = -8.966 + 0.613 * t
        runner(f, n, T(0, 0, z), (n - 185) * 0.071 + 0.207 if i == 2 else (n - 415) * 0.057 + 0.281)
    elif i == 9:
        runner(f, n, T(0.014, 0, approach(n)), (n - 521) * 0.063 + 0.765)
    else:
        runner(f, n, T(0, 0.051, 0.0), n * 0.062, spin_keys(n))
    h = height if height is not None else 0.523 if i in (2, 7) else 1.032 if i == 9 else 0.812
    aim = eyes + v(0.0, -0.5 * h + 0.209 if h < 0.63 else -0.24 if h < 0.95 else -0.365, -0.04)
    if h >= 1.25:
        # Protect the raised wrists and keep space below the moving feet.
        center = -0.741 if i == 9 else -0.164 if i == 20 else -0.187
        aim = eyes + v(0.0, center, -0.028)
    offset = (Y(yaw) @ X(0.077 if n < 940 else 0.216))[:3, :3] @ v(0, 0, 1.19 + h)
    return f.draw(
        n,
        3 if n < 940 else 6,
        aim + offset,
        aim,
        h,
        mode=mode,
        key=(0.904, 0.447, 0.128) if n < 940 else (-0.774, 0.427, -0.29),
        strength=1.29,
        extent=h * 0.81,
        anchor=aim,
        lens=0.0,
        fill=(0.091, 0.107, 0.135, 0.047),
        fog=(0.187, 0.221, 0.279, 0.008),
        bloom=0.128,
        aux=(0.47, 2.46, 0.12),
    )
