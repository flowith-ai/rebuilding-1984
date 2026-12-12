"""Grounded contact curves and locomotion in the camera's moving frame."""

from twill import *
from faces import head


# Position of the ankle relative to heel strike. The sole first rolls about
# the heel, stays stationary for the support phase and pivots around the toes.
def stride_at(n, j, shot):
    times = {1: (105.45, 28.18, 0.0324), 5: (288.6, 28.54, 0.034), 6: (375.55, 28.07, 0.0368)}
    strike, period, velocity = times[shot]
    return (n - strike) / period + j * 0.113 + 0.038 * sin(1.713 * j), period * velocity


@lru_cache(None)
def contact_values():
    a0 = a(
        [
            [0, -0.176, 0.0],
            [0.043, -0.047, 0.0],
            [0.081, 0.0, 0.0],
            [0.405, 0.0, 0.0],
            [0.49, 0.147, 0.0],
            [0.573, 0.492, 0.0],
            [0.651, 0.549, 0.015],
            [0.732, 0.236, 0.056],
            [0.79, 0.079, 0.074],
            [0.873, -0.177, 0.045],
            [0.952, -0.223, 0.012],
            [1.0, -0.176, 0.0],
        ]
    )
    return PchipInterpolator(a0[:, 0], a0[:, 1:], axis=0)


def foot_contact(phase, span, side):
    t = phase % 1.0
    theta, h = contact_values()(t)
    heel = -0.069
    toe = 0.171
    pivot = toe if theta >= 0 else heel
    # Two smooth endpoints in the forward path. Local positions are measured from the hip line.
    r = float(smooth(0.617, 1.0, t))
    u = 0.281 * span - span * t + span * r
    xo = side * (0.070 - 0.022 * float(smooth(0.575, 0.764, t)) * float(smooth(1.0, 0.764, t)))
    y = 0.082 * cos(theta) + pivot * sin(theta) + h
    z = u + pivot * (1.0 - cos(theta)) + 0.082 * sin(theta)
    yaw = 0.065 * side
    return v(xo, y, z), Y(yaw) @ X(theta)


def knee_ik(a1, ankle, side):
    axis = ankle - a1
    d = np.linalg.norm(axis)
    axis /= d
    length1 = 0.423
    length2 = 0.437
    p = (d * d + length1**2 - length2**2) / (2 * d)
    alt = unit(v(0.054 * side, 0, 1) - axis * (axis @ v(0.054 * side, 0, 1)))
    return a1 + p * axis + sqrt(max(0.00027, length1**2 - p * p)) * alt


def gait(n, seed, shot):
    phase, span = stride_at(n, seed, shot)
    ang = 2 * pi * phase
    # Body weight passes over the support foot; the chest counter-rotates with a short delay.
    sway = (
        0.0237 * sin(ang - 0.204)
        + 0.0031 * sin(3 * ang - 0.414)
        + 0.003 * sin(seed * 4.72 + n * 0.079)
    )
    y = (
        0.926
        - 0.0138 * cos(ang * 2 - 0.69)
        + 0.0024 * cos(ang * 4 - 0.14)
        + 0.0021 * cos(ang - 0.3)
    )
    hip = v(sway, y, 0.0027 * sin(2 * ang))
    a0 = 0.041 * sin(seed * 17.09)
    trunk = (
        T(*hip)
        @ Y(-0.093 * cos(ang - 0.27) + a0)
        @ X(0.055 + 0.017 * sin(ang * 2 - 0.21) + 0.012 * cos(seed * 4.8))
        @ Z(0.017 * sin(ang - 0.369) + 0.008 * sin(seed))
    )
    return hip, trunk, ang, phase, span


def walk_man(f, n, root, j, shot, mask_fn):
    lod = 0 if j < 2 else 1 if j < 5 else 2
    H, B, ang, phase, span = gait(n, j, shot)
    h = sin(j * 5.216)
    q = cos(j * 11.51)
    cut = (j * 3) % 7
    scale = 1.0 + 0.029 * h
    base = root @ S(0.961 + 0.034 * h, scale, 1.0)
    chest = base @ B
    brightness = 1.06 + 0.207 * sin(j * 2.935)
    knees = []
    local = np.linalg.inv(B)
    f.add(throat_m(cut, lod), chest, 0.948)
    face = (
        chest
        @ T(0, 0.686 + 0.006 * sin(2 * ang + 0.91), 0.015)
        @ Y(0.085 * cos(ang - 0.34) + 0.021 * sin(ang - 0.457) + 0.045 * sin(j * 4.2))
        @ X(-0.022 - 0.023 * sin(2 * ang - 0.85) + 0.011 * h)
        @ Z(-0.021 * sin(ang - 0.53))
        @ T(0, 0, 0.079)
        @ S(1.151, 1.083, 1.143)
    )
    if shot != 6:
        f.add(
            head("m", lod if j < 3 else min(2, lod + 1), [4, 3, 1, 6, 2, 7, 9][j % 7]),
            face,
            0.963 + 0.045 * q,
            jaw=0.001,
            wind=0.61 * float(bell(((n + j * 7.83) % 89 - 55.0) / 1.24)),
        )
        if j % 4 in (0, 3):
            f.add(mask_fn(), face)
    for s in (-1, 1):
        # Match the weight-bearing hip to the stationary sole. A longer arm stays nearly straight by the side.
        F, O = foot_contact(phase + (0 if s > 0 else 0.5), span, s)
        F[1] /= scale
        hip = H + v(s * 0.09, -0.004 - 0.013 * s * sin(ang), s * 0.029 * cos(ang))
        kne = knee_ik(hip, F, s)
        knees.append(xf(local, a([hip, kne])))
        f.add(limb(hip, kne, F, True, lod, cut, idx=(j, s)), base, brightness)
        f.add(shoe(lod), base @ T(*F) @ O @ S(1.19, 1.0, 1.0), brightness)
        if shot == 6:
            continue
        w = s * cos(ang - 0.22)
        amp = (1.035 + 0.12 * cos(j * 1.22)) * (1.0 if s > 0 else 0.79)
        A = v(s * 0.211, 0.427 + 0.005 * s * sin(ang), 0.004)
        a0 = -0.097 - 0.325 * w * amp + 0.017 * sin(n * 0.29 + j + 0.35 * s)
        a1 = (
            a0
            + 0.224
            + 0.173 * max(0, -w)
            + 0.069 * sin(ang - 0.66) * s
            + 0.019 * cos(2 * ang - 0.173)
        )
        E = A + v(0.028 * s, -0.272 * cos(a0), 0.272 * sin(a0))
        F = E + v(-0.008 * s, -0.25 * cos(a1), 0.25 * sin(a1))
        f.add(limb(A, E, F, False, lod, cut, idx=(j, s)), chest, brightness)
        if lod < 2:
            wrist = (
                chest
                @ T(*(F + v(0, 0.024, -0.012)))
                @ X(-a1 - 0.031 * s * cos(ang - 0.43))
                @ Y(s * 0.21)
                @ S(0.966, 0.69, 0.891)
            )
            f.add(palm(s, (j + (s == 1)) % 3, lod), wrist, 0.937)
    if shot != 6:
        f.add(
            draped(cut, lod, j, knees, ang - 0.4), chest, brightness, wind=0.23 * sin(ang + 0.415)
        )
