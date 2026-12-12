"""The turn. Measurements are in the 300 x 225 aperture. The render itself is 3D."""

from mesh import *
from scipy.interpolate import CubicSpline

# Eye line, waist, palm midpoint, torso / head / pelvis azimuth, extension,
# centre of knees in the gate. Axes are attached to the camera.
beat_sheet = [
    [943, 168, 64, 180, 138, 210, 65, 2.88, 3.82, 2.72, -0.11, 192, 158],
    [947, 165, 67, 182, 138, 214, 105, 3.24, 4.02, 3.14, -0.075, 193, 151],
    [951, 158, 69, 187, 141, 194, 148, 3.86, 4.68, 3.72, -0.056, 192, 158],
    [954, 158, 66, 190, 145, 150, 166, 4.34, 5.24, 4.03, -0.026, 180, 174],
    [958, 165, 61, 193, 145, 118, 152, 4.96, 5.62, 4.34, -0.019, 165, 182],
    [972, 165, 56, 171, 137, 190, 1, 7.05, 7.26, 7.43, -0.14, 184, 212],
    [975, 163, 54, 163, 134, 207, 13, 7.56, 7.84, 7.83, -0.087, 183, 211],
    [978, 159, 54, 164, 131, 215, 39, 8.03, 8.82, 8.22, -0.078, 153, 193],
    [981, 154, 60, 161, 133, 218, 64, 8.61, 9.66, 8.75, -0.103, 154, 190],
    [984, 150, 61, 164, 132, 205, 111, 9.12, 9.88, 9.19, -0.047, 142, 191],
    [987, 150, 64, 166, 132, 192, 134, 9.46, 10.03, 9.47, -0.062, 147, 188],
    [990, 143, 74, 174, 136, 163, 155, 9.88, 10.46, 9.77, -0.091, 153, 175],
    [992, 142, 76, 178, 137, 144, 173, 10.25, 10.76, 9.97, -0.072, 162, 174],
    [995, 139, 74, 182, 138, 118, 175, 10.7, 11.30, 10.17, -0.033, 169, 161],
    [997, 144, 70, 181, 142, 106, 162, 10.98, 11.77, 10.53, -0.042, 162, 148],
    [1000, 147, 68, 175, 144, 90, 125, 11.43, 12.03, 11.2, -0.057, 152, 147],
    [1002, 144, 66, 172, 143, 98, 102, 11.79, 12.15, 11.73, -0.115, 144, 161],
    [1004, 145, 61, 167, 142, 116, 38, 12.08, 12.27, 12.12, -0.117, 138, 176],
    [1006, 143, 59, 163, 142, 130, 25, 12.36, 12.48, 12.58, -0.14, 143, 194],
    [1008, 144, 54, 155, 138, 152, 3, 12.92, 12.96, 12.96, -0.14, 150, 206],
    [1010, 144, 52, 153, 136, 158, -3, 13.23, 13.26, 13.23, -0.14, 159, 211],
    [1058, 137, 54, 134, 133, 198, 24, 14.03, 14.71, 14.02, -0.09, 140, 148],
    [1061, 135, 61, 124, 137, 198, 58, 14.6, 15.43, 14.48, -0.063, 130, 144],
    [1064, 124, 70, 120, 145, 193, 95, 15.09, 15.88, 15.0, -0.043, 137, 131],
    [1067, 118, 84, 125, 151, 173, 141, 15.56, 16.34, 15.55, -0.071, 151, 129],
    [1069, 113, 86, 128, 154, 146, 162, 15.95, 16.59, 15.75, -0.055, 154, 114],
    [1071, 108, 83, 129, 155, 113, 175, 16.21, 16.8, 15.94, -0.032, 147, 106],
    [1073, 108, 79, 129, 152, 90, 177, 16.46, 17.14, 16.1, 0.014, 123, 106],
    [1075, 111, 70, 129, 145, 73, 166, 16.81, 17.36, 16.45, 0.011, 118, 105],
    [1077, 115, 66, 130, 141, 58, 147, 17.07, 17.46, 16.71, -0.017, 115, 105],
    [1078, 117, 62, 128, 136, 55, 106, 17.29, 17.78, 16.92, -0.049, 112, 104],
    [1079, 118, 60, 125, 130, 50, 76, 17.47, 17.93, 17.1, -0.093, 109, 103],
    [1080, 119, 59, 122, 127, 59, 46, 17.66, 18.08, 17.23, -0.134, 106, 102],
    [1081, 119, 58, 121, 126, 64, 40, 17.73, 18.13, 17.32, -0.174, 104, 101],
    [1082, 120, 57, 118, 123, 85, 20, 17.83, 18.24, 17.44, -0.211, 103, 100],
    [1083, 121, 56, 115, 121, 124, -1, 17.91, 18.36, 17.53, -0.248, 103, 100],
    [1085, 122, 56, 114, 120, 143, -6, 17.94, 18.44, 17.62, -0.237, 102, 101],
    [1088, 121, 53, 113, 118, 164, -6, 17.93, 18.38, 17.67, -0.246, 102, 102],
    [1091, 118, 53, 109, 117, 177, -2, 17.89, 18.24, 17.63, -0.242, 103, 103],
    [1094, 115, 54, 106, 118, 193, 29, 17.85, 18.16, 17.6, -0.222, 103, 103],
    [1097, 113, 57, 105, 124, 201, 42, 17.81, 18.22, 17.56, -0.19, 104, 104],
    [1100, 113, 61, 105, 127, 201, 56, 17.88, 18.39, 17.57, -0.155, 106, 104],
    [1103, 114, 66, 106, 131, 200, 63, 18.04, 18.48, 17.64, -0.113, 109, 100],
    [1106, 116, 68, 107, 136, 200, 69, 18.22, 18.52, 17.87, -0.105, 113, 96],
    [1109, 118, 71, 108, 138, 199, 74, 18.47, 18.49, 18.14, -0.115, 119, 91],
    [1111, 119, 72, 107, 140, 197, 76, 18.59, 18.43, 18.42, -0.102, 124, 93],
]
# Camera-space direction of the prop at the palms. Azimuth, tilt and
# rotation are continuous over the complete path, including occlusions.
arc = [
    [943, 0.717, 0.424, -0.558],
    [947, 0.796, 0.331, -0.48],
    [951, 0.523, 0.038, -0.848],
    [954, -0.423, -0.377, -0.87],
    [958, -0.54, -0.76, 0.15],
    [972, -0.12, 0.96, 0.037],
    [975, 0.13, 0.984, 0.01],
    [978, 0.327, 0.904, -0.18],
    [981, 0.429, 0.798, -0.523],
    [984, 0.509, 0.403, -0.796],
    [987, 0.57, 0.227, -0.783],
    [990, 0.07, -0.151, -0.926],
    [992, -0.362, -0.639, -0.567],
    [995, -0.494, -0.863, -0.227],
    [997, -0.614, -0.766, 0.29],
    [1000, -0.845, -0.104, 0.44],
    [1002, -0.902, -0.07, 0.466],
    [1004, -0.615, 0.608, 0.294],
    [1006, -0.285, 0.867, 0.184],
    [1008, 0.012, 0.976, 0.03],
    [1010, 0.131, 0.943, 0.014],
    [1058, 0.31, 0.93, -0.123],
    [1061, 0.493, 0.813, -0.341],
    [1064, 0.539, 0.488, -0.57],
    [1067, 0.535, 0.09, -0.78],
    [1069, 0.267, -0.07, -0.955],
    [1071, -0.095, -0.273, -0.845],
    [1073, -0.375, -0.611, -0.768],
    [1075, -0.513, -0.814, -0.344],
    [1077, -0.645, -0.733, 0.297],
    [1078, -0.744, -0.36, 0.582],
    [1079, -0.846, 0.012, 0.564],
    [1080, -0.77, 0.331, 0.343],
    [1081, -0.76, 0.49, 0.272],
    [1082, -0.659, 0.664, 0.284],
    [1083, -0.108, 0.937, 0.251],
    [1085, 0.423, 0.838, 0.157],
    [1111, 0.78, 0.39, 0.217],
]
# Palm and elbow marks after the hands separate
open_marks = [
    [1082, 75, 13, 92, 23, 80, 61, 123, 47],
    [1083, 113, 1, 132, -3, 96, 44, 144, 39],
    [1085, 130, -1, 151, -8, 102, 39, 145, 32],
    [1087, 139, 0, 166, -11, 105, 34, 146, 33],
    [1089, 144, 5, 182, -5, 105, 29, 153, 35],
    [1091, 145, 16, 196, 6, 106, 41, 158, 38],
    [1094, 144, 26, 199, 25, 107, 57, 164, 48],
    [1097, 135, 35, 204, 42, 107, 59, 166, 57],
    [1100, 126, 44, 204, 56, 103, 63, 166, 66],
    [1103, 114, 55, 202, 63, 98, 65, 168, 74],
    [1106, 109, 58, 199, 69, 94, 60, 167, 79],
    [1109, 104, 54, 198, 74, 91, 62, 164, 83],
    [1111, 107, 55, 197, 80, 89, 64, 167, 88],
]


@lru_cache(None)
def spline(block, key):
    m = a((beat_sheet, arc, open_marks)[key])
    m = m[
        (m[:, 0] < 959)
        if block == 0
        else ((m[:, 0] >= 972) & (m[:, 0] < 1011))
        if block == 1
        else (m[:, 0] >= 1058)
    ]
    return PchipInterpolator(m[:, 0], m[:, 1:], axis=0)


def measure(n, key=0):
    c = spline(0 if n < 959 else 1 if n < 1011 else 2, key)
    # A narrow symmetric filter keeps changes of direction free of numerical corners.
    return a([0.125, 0.75, 0.125]) @ c(np.clip(n + a([-0.52, 0, 0.52]), c.x[0], c.x[-1]))


def rotation(n, ray, R):
    from kinematics import align, sample

    ex, ey, wx, wy, mx, my, yaw, hy, hipYaw, pitch, _, _ = measure(n)
    follow = float(smooth(1076.0, 1086.0, n) * smooth(1109.0, 1099.0, n))
    hipYaw -= 0.474 * follow
    yaw -= 0.183 * follow
    hy += 0.197 * follow
    # Recover depth about the axis of rotation. The wide foreground shoulder
    # moves toward the lens as the pelvis transfers onto the supporting leg.
    focus = float(smooth(1058.0, 1075.0, n))
    Z0 = 0.039 + 0.021 * cos(n * 0.24) + focus * 0.036
    if n >= 1058:
        Z0 = (
            0.01
            + 0.112 * float(smooth(1062.0, 1071.0, n))
            - 0.088 * float(smooth(1073.0, 1088.0, n))
        )
    ref = v(0.03, 0.927, Z0)
    # The throw is seen from below. Length comes from leaning back into
    # depth while the low lens foreshortens the projected trunk.
    extension = float(smooth(1074.0, 1083.0, n) * smooth(1111.0, 1100.0, n))
    pelvis = ray(wx, wy + 0.47, ref + 0.116 * extension * R[:, 2])
    lean = 0.066 + 0.183 * sin(yaw - 3.24) + pitch * 0.617
    ori = Y(yaw) @ X(lean)
    glance = 0.043 * cos((n - 1007.0) * 0.24) + 0.021 * sin(n * 0.13)
    roll = sample(3 if n < 959 else 4 if n < 1011 else 5, n)[8] * 0.712 + glance
    loc = pelvis + ori[:3, :3] @ v(0.0, 0.574, 0.02) + Y(hy)[:3, 2] * 0.061
    eyes = ray(ex, ey - 4.06 * extension, loc - 0.318 * extension * R[:, 2])
    # The sockets remain attached to the spine. Axial extension is bounded.
    aim = eyes - Y(hy)[:3, 2] * 0.066 + ori[:3, 2] * 0.035
    torso = align(ref, ref + ori[:3, :3] @ v(0, 0.584, 0.035), ori, pelvis, aim)
    # Lengthen the airborne side of the neck and drop the elevated shoulder
    # before the hand opens. Continue rotating through the sternum.
    # Shear the clavicle axis around its centre. A full root rotation here
    # would detach the shirt hem and waistband from the planted pelvis.
    torso = torso @ T(0, 0.931, 0) @ S(1.0, 1.0 - 0.079 * follow, 1.0) @ T(0, -0.931, 0)
    torso[:3, 0] = unit(torso[:3, 0] - 0.448 * follow * torso[:3, 1])
    # Hip abduction and shoulder girdle rotation are out of phase.
    pelvisTilt = -0.053 * sin(hipYaw * 1.7) + 0.057 * float(bell((n - 1075.0) / 4.8))
    hips = T(*pelvis) @ Y(hipYaw) @ Z(pelvisTilt) @ X(0.021) @ T(0, -0.087, 0)
    root = T(*(pelvis - v(0, 0.931, 0))) @ Y(hipYaw)
    tilt = (
        -0.041
        + 0.08 * sin(hy - 0.92)
        - 0.019 * cos(0.412 * n)
        - 0.128 * float(bell((n - 1088.0) / 7.6))
    )
    tilt += 0.195 * follow
    eyes += v(0, 0.016, 0.064) * extension
    M = T(*eyes) @ Y(hy) @ X(tilt) @ Z(roll) @ S(1.117, 1.138, 1.12) @ S(1.0 + 0.064 * follow)
    center = xf(torso, [0, 1.315, 0])
    line = unit(R @ measure(n, 1))
    # Choose the ray point at which both wrists can be reached. The signed
    # depth follows body orientation rather than switching between solutions.
    orientation = torso[:3, 2]
    hint = (orientation @ R[:, 2]) * 0.465
    hint *= 0.434 + 0.566 * float(smooth(26.0, 71.0, my))
    z = hint + 0.14 * line @ R[:, 2] - 0.176 * extension
    if n >= 1078:
        z *= 1.0 - 0.77 * float(smooth(1078.0, 1083.0, n))
    mid = ray(mx, my, center + R[:, 2] * z)
    # A smooth reach constraint at the centre of the bar.
    diff = mid - center
    d = np.linalg.norm(diff)
    mid = center + unit(diff) * (0.578 - 0.019 * np.logaddexp(0.0, (0.578 - d) / 0.019))
    normal = unit(np.cross(torso[:3, 0], line))
    if np.linalg.norm(normal) < 0.9:
        normal = R[:, 2]
    transverse = unit(np.cross(line, normal))
    bar = frame(-line, -normal, transverse, mid) @ T(-0.301, 0.0, 0.0)
    hands = [mid - line * (s * 0.043) for s in [-1, 1]]
    controls = []
    marks = measure(n, 2).reshape(4, 2) if n >= 1082 else None
    for i, s in enumerate([-1, 1]):
        sh = xf(torso, [0.167 * s, 1.315, 0.002])
        target = hands[i]
        if marks is not None:
            t = float(smooth(1082.57, 1084.29, n))
            back = float(smooth(1084.5, 1092.0, n))
            u = 0.016 - 0.288 * back if s < 0 else 0.125 + 0.079 * back
            target = (1.0 - t) * target + t * ray(*marks[i], sh + R[:, 2] * u)
        seg = target - sh
        L = np.linalg.norm(seg)
        if n > 1083.74:
            target = sh + unit(seg) * (0.645 - 0.014 * np.logaddexp(0.0, (0.645 - L) / 0.014))
        hands[i] = target
        direct = unit(target - sh)
        out = torso[:3, :3] @ v(0.71 * s, -0.71, -0.428)
        goal = sh + 0.478 * (target - sh) + unit(out - direct * (direct @ out)) * 0.137
        strength = 0.0
        if marks is not None:
            anchor = ray(*marks[i + 2], sh + R[:, 2] * (-0.093 if s < 0 else 0.057))
            goal = anchor
            strength = float(smooth(1082.0, 1084.5, n)) * (0.863 if s < 0 else 0.617)
        controls.append((goal, strength))
    return root, torso, hips, bar, M, hands, controls, n * 0.062 * 2 * pi


def step(n, s, hip, root):
    from kinematics import aperture

    ray, R = aperture(n)
    r = measure(n)
    camera_axis = root[:3, 0] @ R[:, 0]
    near, far = sorted(r[10:12])
    where = 0.5 * (near + far) + s * (
        0.5 * (far - near) * np.tanh(3.3 * camera_axis) + 0.9 * camera_axis
    )
    # Use the observed knee coordinate as an anatomical bend pole. The ankle
    # rolls behind the rising heel and pivots towards the next planted stance.
    ang = atan2(root[0, 2], root[2, 2])
    turned = float(smooth(1078.0, 1087.0, n))
    forward = root[:3, 2]
    right = root[:3, 0]
    contact = float(smooth(-0.67, 0.66, s * cos(ang + 0.46)))
    phase = 1.0 - contact
    crouch = 0.018 + 0.055 * max(0, sin(ang - 2.19))
    depth = 0.113 * (1.0 - 0.35 * turned) * forward + 0.012 * s * right
    hint = hip + depth + v(0, -0.39 + crouch, 0)
    knee0 = ray(where, 225.0, hint)
    base = ray(150.0, 112.5, hint)
    ux = unit(ray(151, 112.5, hint) - base)
    aim = hint + ux * ((knee0 - hint) @ ux)
    # Keep the femur length fixed while registering lateral motion.
    medial = (aim - hip) @ (s * right)
    aim += s * right * 0.009 * np.logaddexp(0, (-0.018 - medial) / 0.009)
    d = unit(aim - hip)
    knee = hip + d * 0.409
    bent = unit(d - ((0.51 - 0.29 * turned) * forward + 0.13 * s * right) * (1.0 - 0.57 * contact))
    medial = (knee - hip + bent * 0.403) @ (s * right)
    bent = unit(bent + s * right * 0.008 * np.logaddexp(0, (-0.038 - medial) / 0.008) / 0.403)
    foot = knee + bent * 0.403
    return knee, foot, Y(ang + 0.143 * s) @ X(0.049 + phase * 0.319)
