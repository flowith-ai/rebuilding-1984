"""Sweeps for the moving calf, wrist, palm and curled digits of the lead.
Sections are taken normal to an interpolated metacarpal centreline."""

from mesh import *


def loft(m, keys, color, mode, steps=37, ns=20, finger=False):
    r = a(keys)
    ax = np.arange(len(r))
    u = np.linspace(0, ax[-1], steps)
    vals = CubicSpline(ax, r[:, :3])(u)
    w, h = PchipInterpolator(ax, r[:, 3:], axis=0)(u).T
    N = unit(np.gradient(vals, axis=0))
    U = unit(np.cross(v(1, 0, 0), N))
    V = unit(np.cross(N, U))
    ang = np.arange(ns) * 2 * pi / ns
    p = (
        vals[:, None]
        + (w[:, None] * np.cos(ang))[:, :, None] * V[:, None]
        + (h[:, None] * np.sin(ang))[:, :, None] * U[:, None]
    )
    C = a(color) * np.ones_like(p)
    if finger:
        t = u / ax[-1]
        # Soft creases at the knuckles, narrower on the flexor side.
        fold = (
            bell((t - 0.352) / 0.014) + bell((t - 0.623) / 0.019) + 0.43 * bell((t - 0.739) / 0.019)
        )
        scl = 1.0 - fold[:, None] * (0.033 + 0.056 * np.abs(np.sin(ang)))
        p = vals[:, None] + (p - vals[:, None]) * scl[:, :, None]
        C *= 1.0 - 0.155 * fold[:, None, None]
        C *= (
            1.0 + 0.094 * np.cos(2.0 * ang)[None, :, None] * bell((t - 0.45) / 0.188)[:, None, None]
        )
    m.add(p, grid(steps, ns), C.reshape(-1, 3), mode)


def grasp(s, bar, handpos, wrist, elbow, spin, n):
    # Work in the moving handle basis. Terminate the palm on the forearm to
    # prevent a gap when the wrist twists. Thumb side and finger curl are handed.
    m = Mesh()
    m.slot = ("grasp", s)
    rot = frame(*bar[:3, :3].T)
    rot[:3, 0] = unit(rot[:3, 0])
    if spin is None:
        rot = (
            rot
            @ X((0.24 if s < 0 else -0.273) + 0.14 * sin(0.24 * n + s))
            @ Z(0.264 if s > 0 else -0.258)
        )
    else:
        rot = rot @ X((1.162 if s < 0 else -1.735) + 0.094 * cos(n * 0.31))
    A = rot[:3, :3]
    D = A.T @ (wrist - handpos)
    U = A.T @ unit(elbow - wrist)
    al = (0.756, 0.474, 0.369)
    q = s if spin is None else -s
    loft(
        m,
        [
            [*(D + 0.019 * U), 0.014, 0.012],
            [*(D + 0.006 * U), 0.0235, 0.0198],
            [*(D * 0.68 + v(-q * 0.001, 0.007, -0.01)), 0.026, 0.021],
            [*(D * 0.27 + v(0.0, 0.016, -0.019)), 0.033, 0.021],
            [0.001 * q, 0.021, -0.01, 0.036, 0.016],
            [-q * 0.002, 0.025, 0.006, 0.034, 0.013],
            [-q * 0.001, 0.026, 0.016, 0.028, 0.007],
        ],
        al,
        SKIN,
        33,
        26,
    )
    # Index to little finger. The distal joints hinge progressively, giving
    # the line of proximal knuckles its oblique arch across the back of the hand.
    for j in range(4):
        x = q * (j - 1.5) * 0.017
        length = [0.962, 1.0, 0.971, 0.835][j]
        r = [1.009, 1.034, 0.957, 0.863][j]
        lift = [0.0007, 0.0016, -0.0004, -0.0036][j]
        gap = abs(j - 1.24)
        squeeze = 0.0012 * sin(n * 0.216 + j * 0.86)
        drift = 0.005 * q
        if s < 0 and spin is None:
            drift = -0.0046
        pts = [
            [x * 0.76, 0.019, -0.018, 0.0109, 0.0112],
            [x * 0.921, 0.024 + lift, -0.001, 0.0112, 0.0106],
            [x, 0.028 + lift, 0.012, 0.01026, 0.0109],
            [x + drift * 0.01, 0.024 + lift, 0.0214, 0.00947, 0.0099],
            [x + drift * 0.16, 0.012 + lift, 0.0256 + squeeze, 0.00873, 0.00831],
            [x + drift * 0.44, -0.001, 0.0263 + squeeze, 0.00823, 0.0087],
            [x + drift * 0.67, -0.013 * length, 0.0219, 0.00854, 0.00819],
            [x + drift * 0.84, -0.0216 * length, 0.0135, 0.00763, 0.00758],
            [x + drift * 0.89, -0.0231 * length, 0.002 + gap * 0.0023, 0.00705, 0.00764],
            [x + drift * 0.89, -0.0209 * length, -0.007 + 0.004 * gap, 0.0064, 0.006],
            [x + drift * 0.89, -0.019 * length, -0.011 + 0.005 * gap, 0.001, 0.002],
        ]
        R = a(pts)
        R[:, 3:] *= r
        loft(m, R, al, SKIN, 49, 16, True)
        # Raised extensor tendon towards each metacarpal.
        tendon = [
            [x * 0.446 + D[0] * 0.5, 0.024 + lift * 0.4, -0.018],
            [x * 0.74, 0.031, -0.007],
            [x, 0.036 + lift, 0.009],
            [x, 0.034 + lift, 0.014],
        ]
        m.cord(tendon, 0.00187, (0.762, 0.477, 0.363), SKIN, 7, 13)
    x = -q
    loft(
        m,
        [
            [0.012 * x, 0.009, -0.028, 0.014, 0.014],
            [0.024 * x, 0.005, -0.022, 0.016, 0.014],
            [0.035 * x, -0.008, -0.014, 0.0127, 0.0133],
            [0.037 * x, -0.017, -0.004, 0.0113, 0.0116],
            [0.03 * x, -0.021, 0.009, 0.011, 0.0106],
            [0.018 * x, -0.021, 0.015, 0.0096, 0.0097],
            [0.011 * x, -0.019, 0.014, 0.004, 0.004],
        ],
        (0.79, 0.459, 0.346),
        SKIN,
        38,
        18,
        True,
    )
    return m, T(*handpos) @ rot @ S(1.139, 1.138, 1.146)


def continuous_leg(s, hip, knee, foot, hips):
    # A shared tibial surface with a patella, split gastrocnemius, Achilles,
    # quadriceps heads, sock and a narrow compressed cuff.
    mesh = Mesh()
    mesh.slot = ("stride", s)
    up = unit(knee - hip)
    down = unit(foot - knee)
    lat = hips[:3, 0]
    d = unit(up + down)
    lat = unit(lat - (lat @ d) * d)
    a0 = a(
        [
            [0.034, 0.032, 0.034],
            [0.125, 0.063, 0.059],
            [0.181, 0.071, 0.074],
            [0.24, 0.078, 0.086],
            [0.31, 0.079, 0.095],
            [0.406, 0.077, 0.093],
            [0.541, 0.069, 0.081],
            [0.715, 0.058, 0.071],
            [0.861, 0.052, 0.062],
            [0.957, 0.048, 0.054],
            [1.011, 0.045, 0.052],
            [1.118, 0.041, 0.049],
            [1.28, 0.051, 0.06],
            [1.395, 0.047, 0.056],
            [1.594, 0.036, 0.043],
            [1.804, 0.026, 0.032],
            [1.946, 0.027, 0.031],
            [2.049, 0.026, 0.029],
            [2.113, 0.013, 0.01],
        ]
    )
    prof = PchipInterpolator(a0[:, 0], a0[:, 1:], axis=0)

    def path(t, more=0):
        q = t[:, None]
        w = smooth(0.731, 1.268, q)
        P = hip + (knee - hip) * q
        P = (1.0 - w) * P + w * (knee + (foot - knee) * (q - 1.0))
        T = unit(up * (1 - w) + down * w)
        F = unit(np.cross(T, lat))
        L = unit(np.cross(F, T))
        P -= 0.012 * bell((q - 1.0) / 0.19) * max(0, 1 - up @ down) * unit(up - down)
        P -= 0.009 * bell((q - 1.33) / 0.189) * F
        U = prof(t)
        r = U[:, 0, None] + more
        h = U[:, 1, None] + more
        theta = np.arange(32) * 2 * pi / 32.0
        x = np.sin(theta)
        z = np.cos(theta)
        flesh = 0.0038 * bell((q - 0.472) / 0.318) * np.cos(theta * 3 + 0.61 * s)
        flesh += 0.0067 * bell((q - 0.72) / 0.174) * np.maximum(0.0, z * 0.7 - s * x * 0.64) ** 3
        flesh += 0.0108 * bell((q - 1.0) / 0.073) * np.maximum(0.0, z) ** 5
        flesh -= 0.0043 * bell((q - 1.066) / 0.026) * np.maximum(0.0, z) ** 2
        flesh += 0.0046 * bell((q - 1.08) / 0.069) * np.maximum(0.0, z * 0.328 - s * x * 0.83) ** 3
        flesh += 0.0054 * bell((q - 1.362) / 0.189) * np.maximum(0.0, -z) * np.cos(theta * 3.2)
        flesh += 0.0028 * bell((q - 1.57) / 0.29) * np.maximum(0.0, z) ** 8
        flesh += 0.0021 * bell((q - 1.753) / 0.18) * np.cos(theta * 3 + 0.27)
        return (
            P[:, None]
            + ((r + flesh) * x)[:, :, None] * L[:, None]
            + ((h + flesh) * z)[:, :, None] * F[:, None]
        )

    t = np.linspace(0.034, 2.113, 88)
    mesh.add(path(t), grid(88, 32), (0.761, 0.456, 0.314), SKIN)
    for y0, y1, c, material in [
        (1.61, 2.06, (0.89, 0.881, 0.847), WHITE),
        (1.642, 1.653, (0.899, 0.752, 0.633), RED),
        (1.673, 1.684, (0.838, 0.694, 0.621), RED),
    ]:
        t = np.linspace(y0, y1, 24 if y1 - y0 > 0.1 else 5)
        k = 0.0056 + 0.00061 * np.sin(t * 196.0)
        k += 0.00192 * bell((t - 1.628) / 0.014)
        if material == RED:
            k += 0.0013
        else:
            k[[0, -1]] = -0.001
        mesh.add(path(t, k[:, None]), grid(len(t), 32), c, material)
    return mesh
