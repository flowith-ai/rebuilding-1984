"""World-space shoe contacts. Angles in radians, dimensions in metres."""

from mesh import *
from kinematics import approach, beat
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from functools import lru_cache

# Contact frames picked at the first deceleration of the lead shoe. The
# last and first intervals extend off camera for consistent shutter samples.
marks = {-1: (510.39, 538.78, 566.48, 593.4), 1: (497.8, 525.17, 552.64, 580.0)}
line = {-1: (-0.102, -0.115, -0.094, -0.082), 1: (-0.002, -0.029, 0.015, 0.029)}
pitch0 = -0.107
stance = 0.337
femur, tibia = 0.425, 0.409


def interval(n, s):
    j = int(np.clip(np.searchsorted(marks[s], n, "right") - 1, 0, 2))
    t0, t1 = marks[s][j : j + 2]
    return j, (n - t0) / (t1 - t0), t0, t1


def carriage(n):
    # Smooth centre-of-mass path with a short loading response and a longer flight.
    p = (n - 525.17) / 13.755
    wt = cos(2 * pi * (p - 0.213))
    return 0.877 - 0.029 * wt + 0.004 * cos(4 * pi * (p - 0.218)) + 0.003 * sin(pi * p - 0.4)


def ground(p, s):
    # Ground support polygon from boot(True) after scaling the upper.
    a0 = float(smooth(0.0, 0.066, p))
    u = max(0.0, (p - 0.166) / (stance - 0.166))
    pitch = pitch0 * (1.0 - a0) + 0.65 * u * u * (1.44 - 0.44 * u)
    # Lift about the toe box. Use the lower envelope of the two sole rings.
    heel = -0.03272
    toe = 0.170962
    z = heel if pitch <= 0.0 else toe
    h = max(
        0.087 * cos(pitch) + (0.15542 if pitch > 0 else heel) * sin(pitch),
        0.083 * cos(pitch) + (toe if pitch > 0 else -0.05644) * sin(pitch),
    )
    dz = z * (1.0 - cos(pitch)) + (0.083 if pitch > 0 else 0.087) * sin(pitch)
    return v(sin(0.073 * s) * dz, h, cos(0.073 * s) * dz), pitch


def stancepoint(j, s, p):
    t = marks[s][j]
    loc = v(line[s][j], 0, approach(t) + 0.191)
    mobile, tilt = ground(p, s)
    return np.r_[loc + mobile, tilt]


@lru_cache(None)
def swing(j, s):
    # Fit C1 tangents at both pivots in inertial coordinates. During the
    # recovery the heel overtakes the knee only after the femur swings forward.
    a0, b = marks[s][j : j + 2]
    T0 = b - a0
    bias = 0.011 * s
    kn = [
        [0.388, 0.044, 0.268, -0.359, 1.05],
        [0.447, 0.089, 0.462, -0.429, 1.476],
        [0.521, 0.104, 0.573 + bias, -0.411, 1.914],
        [0.583, 0.098, 0.587 + bias, -0.332, 1.905],
        [0.657, 0.071, 0.535, -0.217, 1.59],
        [0.729, 0.042, 0.476, -0.033, 1.257],
        [0.793, 0.008, 0.363, 0.157, 0.807],
        [0.854, -0.002, 0.242, 0.259, 0.421],
        [0.918, -0.006, 0.158, 0.258, 0.122],
        [0.961, -0.002, 0.109, 0.236, -0.059],
    ]
    cn = [stancepoint(j, s, stance)]
    for p, l, y, z, u in kn:
        # The legs recover at different rates as she crosses the pools of light.
        high = 0.059 if s < 0 and j == 0 else 0.053 if s > 0 and j == 1 else -0.012
        y += high * float(bell((p - 0.854) / 0.072))
        if s > 0 and j == 1:
            y -= 0.06 * float(bell((p - 0.421) / 0.046))
        if s < 0 and j == 1:
            y += 0.024 * float(bell((p - 0.412) / 0.054))
        x = (
            line[s][j]
            + (line[s][j + 1] - line[s][j]) * float(smooth(0.13, 0.813, p))
            + l * s
            + 0.016 * float(bell((p - 0.848) / 0.067)) * (-1.0 if s < 0 else 0.121)
        )
        cn.append(a([x, y, approach(a0 + p * T0) + z, u]))
    cn.append(stancepoint(j + 1, s, 0.0))
    ab = a([stance] + [k[0] for k in kn] + [1.0])
    tang = PchipInterpolator(ab, a(cn))(ab, 1)
    tang[0] = (cn[0] - stancepoint(j, s, stance - 1e-6)) / 1e-6
    tang[-1] = 0
    return CubicHermiteSpline(ab, cn, tang)


def goal(n, s, root):
    close = n < 428.0
    if close:
        p = (beat(n) + (0.5 if s > 0 else 0.0)) % 1.0
        j = 1
        t0, t1 = marks[s][j : j + 2]
        tick = t0 + (t1 - t0) * p
    else:
        j, p, t0, t1 = interval(n, s)
        tick = n
    vals = stancepoint(j, s, p) if p <= stance else swing(j, s)(p)
    foot = vals[:3].copy()
    if close:
        foot += root[:3, 3] - v(line[s][j] - 0.046 * s, 0, approach(tick))
        foot[0] -= (line[s][j + 1] - line[s][j]) * float(smooth(stance, 0.813, p))
    yaw = s * (
        0.073 + 0.223 * float(bell((p - 0.52) / 0.12)) - 0.104 * float(bell((p - 0.84) / 0.068))
    )
    bank = s * 0.114 * float(bell((p - 0.583) / 0.109))
    return foot, Y(yaw) @ X(vals[3]) @ Z(bank), p


def running_leg(n, s, hip, root):
    foot, ankle, p = goal(n, s, root)
    delta = foot - hip
    reach = np.linalg.norm(delta)
    direction = delta / reach
    d = min(reach, femur + tibia - 0.003)
    foot = hip + direction * d
    high = float(bell((p - 0.662) / 0.174))
    axial = s * (-0.066 + 0.097 * high - 0.139 * float(bell((p - 0.497) / 0.103)))
    pole = v(axial, -0.16, 1.0)
    bend = unit(pole - direction * (direction @ pole))
    t = (femur * femur + d * d - tibia * tibia) / (2.0 * d)
    knee = hip + t * direction + sqrt(femur * femur - t * t) * bend
    return knee, foot, ankle
