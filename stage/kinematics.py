"""Camera-calibrated performance rig. All positions in metres except hand-marked
tracks in a 300 by 225 film gate. Interpolate observations at shutter samples."""

from mesh import *
from optics import offset
from scipy.spatial.transform import Rotation

# frame, eyes, waistband centre, left and right grip centres, thoracic twist, head roll
jog = [
    [183, 146, 83, 142, 170, 104, 164, 197, 178, -0.174, -0.09],
    [186, 143, 76, 145, 171, 103, 163, 201, 179, -0.122, -0.026],
    [189, 140, 76, 146, 174, 103, 167, 205, 191, -0.035, -0.048],
    [192, 141, 76, 140, 181, 104, 174, 210, 190, 0.108, -0.084],
    [195, 143, 69, 134, 174, 107, 169, 212, 177, 0.223, -0.036],
    [415, 146, 76, 130, 180, 110, 176, 214, 190, 0.254, -0.071],
    [418, 146, 72, 132, 183, 109, 180, 218, 199, 0.237, -0.053],
    [419, 146, 72, 131, 184, 108, 182, 219, 209, 0.211, -0.031],
    [421, 145, 69, 135, 185, 104, 183, 222, 216, 0.123, 0.004],
    [424, 143, 70, 139, 191, 88, 182, 221, 214, 0.003, 0.032],
    [427, 142, 64, 140, 192, 78, 177, 216, 208, -0.122, 0.046],
    [521, 152, 81, 151, 132, 133, 131, 188, 130, 0.099, 0.02],
    [524, 154, 79, 152, 135, 133, 130, 188, 137, 0.182, 0.04],
    [527, 154, 78, 151, 137, 132, 132, 187, 141, 0.119, -0.028],
    [530, 155, 81, 151, 136, 128, 127, 185, 138, -0.03, -0.04],
    [533, 153, 78, 149, 134, 124, 125, 182, 136, -0.155, -0.016],
    [536, 152, 79, 149, 133, 124, 125, 181, 137, -0.143, -0.064],
    [539, 152, 78, 150, 137, 125, 130, 183, 143, -0.058, -0.072],
    [542, 153, 80, 151, 140, 126, 134, 187, 143, 0.074, -0.066],
    [545, 155, 78, 152, 138, 128, 134, 190, 135, 0.18, -0.058],
    [548, 156, 74, 152, 137, 130, 130, 191, 129, 0.237, -0.05],
    [551, 157, 73, 153, 135, 131, 130, 192, 131, 0.242, -0.077],
    [554, 157, 72, 154, 135, 131, 130, 194, 135, 0.194, -0.054],
    [557, 157, 74, 153, 136, 129, 129, 194, 136, 0.096, -0.01],
    [560, 156, 72, 152, 134, 125, 123, 192, 135, -0.029, 0.02],
    [563, 153, 66, 149, 131, 122, 121, 190, 138, -0.147, 0.02],
    [566, 152, 64, 149, 133, 122, 123, 189, 146, -0.137, 0.031],
    [569, 152, 68, 148, 137, 123, 132, 191, 148, -0.037, 0.056],
    [572, 156, 68, 152, 139, 124, 133, 195, 141, 0.127, 0.04],
    [575, 160, 62, 155, 134, 128, 126, 201, 133, 0.226, -0.014],
]
# Upper spine, pelvis, palm centre, yaw, head yaw, head roll, elevation of prop, lean
turns = [
    [943, 171, 65, 181, 138, 210, 68, 2.90, 3.74, 0.033, 0.32, -0.061],
    [949, 466 - 300, 65, 181, 138, 505 - 300, 133, 3.47, 4.12, 0.013, -0.26, 0.09],
    [954, 159, 68, 197, 143, 152, 161, 4.58, 5.03, 0.061, -0.39, 0.231],
    [958, 165, 61, 193, 140, 117, 143, 5.03, 5.69, 0.098, -0.237, 0.242],
    [972, 171, 55, 170, 136, 190, 2, 7.071, 6.88, -0.15, 1.46, -0.12],
    [977, 162, 53, 160, 132, 215, 20, 7.97, 8.53, 0.012, 0.94, -0.131],
    [982, 159, 55, 166, 132, 215, 70, 8.54, 9.61, 0.101, 0.74, -0.044],
    [987, 151, 62, 168, 132, 195, 132, 9.23, 9.94, 0.016, 0.339, 0.048],
    [992, 141, 76, 177, 136, 145, 169, 10.335, 10.48, 0.011, -0.39, 0.137],
    [997, 143, 69, 179, 142, 112, 157, 11.09, 11.374, 0.114, -0.51, 0.224],
    [1000, 146, 68, 176, 143, 96, 121, 11.435, 11.93, 0.238, -0.402, 0.262],
    [1002, 146, 66, 171, 143, 104, 102, 11.771, 12.141, 0.24, -0.04, 0.21],
    [1005, 148, 61, 164, 141, 125, 26, 12.242, 12.398, 0.18, 0.756, 0.09],
    [1008, 144, 55, 159, 139, 151, 2, 12.918, 12.898, 0.032, 1.398, -0.057],
    [1010, 148, 53, 154, 139, 160, -2, 13.23, 13.13, -0.07, 1.53, -0.153],
    [1058, 136, 53, 134, 137, 197, 32, 14.247, 14.971, -0.165, 1.183, -0.05],
    [1063, 136, 62, 124, 143, 191, 95, 14.96, 15.81, -0.109, 0.362, -0.04],
    [1068, 122, 82, 126, 154, 165, 154, 15.64, 16.286, -0.06, -0.169, 0.129],
    [1073, 115, 77, 129, 152, 89, 169, 16.469, 16.843, -0.027, -0.552, 0.167],
    [1075, 116, 70, 128, 147, 74, 166, 16.793, 17.258, -0.039, -0.697, 0.123],
    [1077, 116, 65, 129, 141, 58, 154, 17.093, 17.49, 0.095, -0.584, 0.023],
    [1079, 122, 58, 125, 132, 42, 90, 17.346, 17.87, 0.169, 0.013, -0.134],
    [1081, 122, 58, 121, 128, 57, 48, 17.596, 18.066, 0.201, 0.398, -0.18],
    [1083, 120, 54, 116, 123, 130, -8, 17.973, 18.415, 0.202, 1.355, -0.247],
    [1085, 121, 54, 115, 120, 142, -16, 18.068, 18.443, 0.137, 1.682, -0.256],
    [1088, 121, 52, 113, 118, 163, -14, 18.082, 18.462, 0.061, 1.782, -0.254],
    [1091, 120, 51, 111, 116, 174, -11, 18.06, 18.411, -0.018, 1.796, -0.239],
    [1094, 118, 51, 109, 117, 180, -6, 17.99, 18.319, -0.104, 1.824, -0.215],
    [1099, 114, 61, 107, 127, 178, 9, 18.048, 18.378, -0.148, 1.836, -0.185],
    [1105, 116, 67, 109, 134, 176, 20, 18.283, 18.459, -0.108, 1.85, -0.154],
    [1111, 119, 69, 110, 139, 170, 29, 18.612, 18.61, -0.171, 1.864, -0.143],
]
# Along the release we see the near forearm and the far elbow emerge from behind the head.
recover = [
    [1083, 96, -12, 135, -10, 79, 31, 140, 28],
    [1085, 98, -12, 150, -10, 86, 32, 149, 24],
    [1088, 142, 2, 171, -6, 92, 41, 161, 28],
    [1091, 148, 20, 189, 10, 96, 53, 163, 39],
    [1094, 140, 28, 195, 25, 109, 64, 166, 50],
    [1099, 126, 36, 191, 53, 105, 73, 162, 73],
    [1105, 112, 49, 193, 70, 97, 75, 161, 85],
    [1111, 101, 56, 197, 78, 86, 64, 165, 90],
]


@lru_cache(None)
def curve(key):
    data = [jog[:5], jog[5:11], jog[11:], turns[:4], turns[4:15], turns[15:], recover][key]
    c = a(data)
    return PchipInterpolator(c[:, 0], c[:, 1:], axis=0)


def sample(key, n):
    c = curve(key)
    return c(np.clip(n, c.x[0], c.x[-1]))


def aperture(n):
    if n < 428:
        i = 2 if n < 196 else 7
        u = (n - (183 if i == 2 else 415)) / 12
        z = -8.966 + 0.613 * u
        eye = v(-0.085, 1.047, -3.62)
        aim = v(0, 1.268, z)
        h = 1.204 - 0.202 * u if i == 7 else 1.592 - 0.263 * u
    elif n < 576:
        i = 9
        eye = v(0, 0.786, -0.34)
        aim = v(0.012, 1.275, -8.42)
        h = 2.124
    else:
        i = 16 if n < 959 else 18 if n < 1011 else 20
        eye = v(-0.463, 0.619, 2.23)
        aim = v(-0.139 + 0.279 * float(smooth(1058, 1083, n)), 1.15, 0.04)
        h = 1.462 if n < 1058 else 1.436
    R = look(eye, aim, -0.069 if n >= 943 else 0)[:3, :3]
    dx, dy, k = offset(n, i)
    scale = h / (1 + k) / 225 / np.linalg.norm(eye - aim)

    def ray(px, py, p):
        z = (eye - p) @ R[:, 2]
        return eye + R @ v(
            (px - 150 - 300 * dx) * scale * z, (112.5 + 225 * dy - py) * scale * z, -z
        )

    return ray, R


def align(origin, tip, orientation, pelvis, eyes):
    # Least rigid rotation that keeps the original longitudinal twist.
    d = unit(tip - origin)
    b = unit(eyes - pelvis)
    axis = np.cross(d, b)
    a1 = atan2(np.linalg.norm(axis), d @ b)
    rot = I.copy()
    rot[:3, :3] = Rotation.from_rotvec(unit(axis) * a1).as_matrix()
    scale = np.linalg.norm(eyes - pelvis) / np.linalg.norm(tip - origin)
    return (
        T(*pelvis) @ rot @ orientation @ S(1, np.clip(scale, 0.802, 1.112), 1.0) @ T(0, -0.931, 0)
    )


@lru_cache(None)
def registered(key):
    import json
    from pathlib import Path

    a0 = np.array(json.loads(Path("tracking.json").read_text())[str(key)])
    return CubicSpline(a0[:, 0], a0[:, 1:], axis=0, bc_type="natural")


def beat(n):
    if n < 196:
        return 0.774 + (n - 183.0) / 28.19
    if n < 428:
        return 0.388 + (n - 415.0) / 28.67
    if n < 576:
        return 0.5 + (n - 525.32) / 27.28
    return 0.337 + (n - 765.0) / 15.28


def perform(n, base, t, spin):
    phase = t * 2 * pi
    rc = None
    if spin is None and n >= 765:
        return None
    ray, R = aperture(n)
    if spin is not None:
        from pivot import rotation

        return rotation(n, ray, R)
    if spin is None:
        key = 0 if n < 196 else 1 if n < 428 else 2
        phase = 2 * pi * beat(n)
        c = registered(key)
        ex, ey, wx, wy, lx, ly, rx, ry, u1, v1, u2, v2, yaw, roll, d1, d2, d3, d4 = c(
            np.clip(n, c.x[0], c.x[-1])
        )
        lean = 0.081 + 0.015 * cos(2 * phase + 0.72)
        tilt = -0.018 + 0.023 * cos(phase * 2 - 0.83) + 0.008 * sin(phase + 0.45)
        headYaw = 0.012 + 0.033 * sin(phase + 0.16) - 0.069 * yaw + 0.016 * cos(0.364 * n)
        hipYaw = -0.48 * yaw + 0.029 * sin(phase - 0.6)
        rot = 0.0
        roll = roll * 0.78 - 0.025 * sin(phase + 0.84) - 0.033 * float(bell((n - 419.0) / 4.3))
        strafe = 0.0
        pitch = 0.0
    if 521 <= n < 576:
        base = T(0.014, 0, approach(n))
    init = base @ T(0, 0.931, strafe)
    orientation = Y(yaw) @ X(lean)
    start = init[:3, 3]
    end = xf(init @ orientation, (0, 0.60, 0.058))
    pelvis = ray(wx, wy, start)
    eyes = ray(ex, ey, end)
    if 521 <= n < 576:
        from footwork import carriage

        load = carriage(n)
        dy = load + 0.084 - pelvis[1]
        pelvis[1] += dy
        pelvis[0] += 0.009 * sin(phase + 0.375)
        pelvis[2] = approach(n)
        eyes[1] += 0.38 * dy + 0.004 * sin(2 * phase - 0.93)
        eyes[0] += 0.005 * sin(phase - 0.1)
        hipYaw = hipYaw * 1.52 + 0.036 * cos(phase + 0.96)
        headYaw -= 0.045 * cos(phase - 0.64)
        roll += 0.015 * sin(phase - 0.14)
        tilt += 0.031 * sin(phase * 2 - 1.28)
    torso = align(start, end, orientation, pelvis, eyes)
    if spin is None:
        # An independent clavicular roll about the sternum. The head stays stabilized.
        trunk = -0.033 * sin(phase + 0.26) + 0.016 * cos(phase * 2 - 0.3) - 0.028
        torso = torso @ T(0, 1.207, 0) @ Z(trunk) @ T(0, -1.207, 0)
    if spin is None and n < 428:
        if n < 196:
            eyes[1] -= 0.012 - 0.01 * float(smooth(183.0, 192.0, n))
            eyes[0] += 0.005 * float(smooth(183.0, 190.0, n))
        else:
            eyes[1] -= (
                0.0111 + 0.013 * float(bell((n - 423.2) / 2.19)) + 0.0028 * cos(phase * 2 - 0.71)
            )
            eyes[0] += 0.0055 * float(smooth(419.0, 426.0, n))
        # The head stabilizes in pitch as the upper trunk begins its counterturn.
        headYaw += 0.032 * cos(phase - 0.95) + 0.018 * sin(n * 0.091)
        tilt += 0.047 * float(bell((n - 420.8) / 5.4)) + 0.017 * sin(phase + 0.81)
        roll += 0.016 * sin(phase + 0.06)
        if n >= 415:
            tilt -= 0.033 * float(bell((n - 423.45) / 2.19))
            headYaw += 0.029 * sin(phase - 0.75) - 0.017
            torso = (
                torso
                @ T(0, 1.17, 0)
                @ Z(0.021 * cos(phase - 0.97) - 0.028 * sin(2 * phase - 0.78))
                @ T(0, -1.17, 0)
            )
        torso = (
            torso @ T(0, 0.934, 0) @ S(1.0, 0.974 + 0.013 * sin(0.42 * n), 1.0) @ T(0, -0.934, 0)
        )
    M = (
        T(*eyes)
        @ Y(headYaw)
        @ X(tilt)
        @ Z(roll)
        @ S(1.254 if n < 428 else 1.105, 1.082 if n < 428 else 1.105, 1.098)
    )
    hips = (
        T(*pelvis)
        @ Y(hipYaw)
        @ Z(0.057 * sin(phase - 0.65) if spin is None else 0.047 * sin(yaw - 0.49))
        @ T(0, -0.084, 0)
    )
    root = T(*(pelvis - v(0, 0.931, 0))) @ Y(rot)
    if spin is None:
        A = xf(torso, [-0.234, 0.97, 0.248])
        B = xf(torso, [0.365, 0.97, 0.249])
        l = ray(lx, ly, A + R[:, 2] * d1)
        r = ray(rx, ry, B + R[:, 2] * d2)
        elbowA = ray(u1, v1, A + R[:, 2] * d3)
        elbowB = ray(u2, v2, B + R[:, 2] * d4)
        rc = [(elbowA, 0.961), (elbowB, 0.966)]
        axis = unit(r - l)
        front = unit(np.cross(axis, [0, 1, 0]))
        bar = frame(axis, np.cross(front, axis), front, (r + l) / 2.0)
        hands = [l, r]
    return root, torso, hips, bar, M, hands, rc, phase


@lru_cache(None)
def footcurve():
    # Metres in the sagittal plane. Time zero is the instant of first contact.
    tab = a(
        [
            [0, 0.094, 0.235, 0.031],
            [0.075, 0.087, 0.106, 0.005],
            [0.170, 0.087, -0.087, 0.016],
            [0.263, 0.113, -0.224, 0.161],
            [0.324, 0.132, -0.33, 0.283],
            [0.381, 0.173, -0.421, 0.571],
            [0.442, 0.407, -0.481, 1.257],
            [0.528, 0.572, -0.437, 1.678],
            [0.603, 0.541, -0.317, 1.64],
            [0.693, 0.492, -0.174, 1.269],
            [0.746, 0.413, 0.064, 1.053],
            [0.826, 0.292, 0.25, 0.747],
            [0.905, 0.201, 0.306, 0.451],
            [0.953, 0.135, 0.286, 0.209],
            [1.0, 0.094, 0.235, 0.031],
        ]
    )
    return CubicSpline(tab[:, 0], tab[:, 1:], bc_type="periodic")


def stride(n, s, phase):
    # At 25 fps, contacts in the approach fall near 525, 539, 553 and 566.
    cycle = beat(n) + (0.009 - 0.102 * float(bell((n - 415.0) / 2.86)) if 415 <= n < 428 else 0.0)
    phase = (cycle + (0.5 if s > 0 else 0)) % 1.0
    y, z, pitch = footcurve()(phase)
    side = s * (0.048 + 0.028 * sin(pi * phase) ** 2 - 0.014 * cos(pi * 2 * phase))
    if 521 <= n < 576:
        # In stance the heel travels backward in hip space at the forward tracking speed.
        t0 = n - phase * 27.28
        w = 1.0 - float(smooth(0.173, 0.34, phase))
        z = w * (0.246 - (approach(n) - approach(t0))) + (1.0 - w) * z
        y += 0.014 * float(bell((phase - 0.82) / 0.117))
        if phase < 0.8:
            side += 0.056 * s * float(bell((phase - 0.511) / 0.124))
        side -= 0.015 * s * float(bell((phase - 0.859) / 0.089))
    return v(side, y, z), Y(0.084 * s) @ X(pitch)


def approach(n):
    return (
        -10.47
        + 4.31 * (n - 521) / 54
        - np.interp(n, [521, 541, 554, 575], [0.0, 0.32, 0.595, 1.166])
    )


def recorded(n):
    if n < 428:
        t = (n - (183 if n < 196 else 415)) / 12
        return perform(
            n,
            T(0, 0, -8.966 + 0.613 * t),
            (n - 185) * 0.071 + 0.207 if n < 196 else (n - 415) * 0.057 + 0.281,
            None,
        )
    if n < 576:
        return perform(n, I, (n - 521) * 0.063 + 0.765, None)
    return perform(n, T(0, 0.051, 0), n * 0.062, True)
