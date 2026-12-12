"""Continuous arm sweep with blended elbow and forearm twist."""

from mesh import *


def arm_skin(root, s, shoulder, elbow, wrist):
    m = Mesh()
    m.slot = ("arm", s)
    u = unit(elbow - shoulder)
    w = unit(wrist - elbow)
    normal = unit(u + w)
    outward = root[:3, 0] * s
    origin = shoulder - 0.024 * outward + (0.008 if u[1] < 0.15 else 0.002) * u
    # The deltoid grows out of the shoulder girdle. Smoothly rotate the sections into the elbow.
    key = [
        [-0.25, 0.006, 0.009],
        [-0.179, 0.034, 0.034],
        [-0.084, 0.047, 0.052],
        [0.034, 0.051, 0.058],
        [0.168, 0.047, 0.052],
        [0.345, 0.041, 0.048],
        [0.452, 0.04, 0.047],
        [0.695, 0.036, 0.04],
        [0.862, 0.031, 0.033],
        [0.958, 0.031, 0.032],
        [1.02, 0.033, 0.033],
        [1.18, 0.038, 0.039],
        [1.27, 0.038, 0.039],
        [1.43, 0.034, 0.036],
        [1.71, 0.026, 0.027],
        [1.867, 0.024, 0.023],
        [1.97, 0.024, 0.021],
        [2.04, 0.021, 0.018],
        [2.111, 0.005, 0.005],
    ]
    key = a(key)
    spl = PchipInterpolator(key[:, 0], key[:, 1:], axis=0)
    axis = unit(np.cross(u, w))
    if np.linalg.norm(axis) < 0.01:
        axis = unit(np.cross(u, root[:3, 2]))
    ang = np.arange(42)[None, :, None] * pi * 2 / 42

    def sections(t, dr=0):
        T = t[:, None]
        t1 = np.clip((T - 0.741) / 0.552, 0.0, 1.0)
        mid = smooth(0.69, 1.26, T)
        centers = origin + (elbow - origin) * T
        centers += 0.012 * outward * bell((T - 0.162) / 0.34)
        centers -= 0.018 * outward * smooth(0.171, -0.17, T)
        centers += 0.006 * root[:3, 1] * bell((T - 0.069) / 0.164)
        centers = centers * (1 - mid) + (elbow + (wrist - elbow) * (T - 1.0)) * mid
        centers -= 0.021 * max(0, 1.0 - w @ u) * bell((T - 0.997) / 0.202) * unit(u - w)
        centers += 0.025 * smooth(-0.025, -0.25, T) * u
        # Gradual transition from the moving shoulder into the upper arm
        normals = unit(u * (1.0 - mid) + w * mid)
        b = unit(np.cross(axis, normals))
        d = unit(np.cross(normals, b))
        r = spl(t) * (
            0.942 + 0.034 * bell((T - 0.112) / 0.129) + 0.046 * bell((T - 0.65) / 0.46)
        ) + np.asarray(dr).reshape(-1, 1)
        p = (
            centers[:, None]
            + r[:, 0, None, None] * np.sin(ang) * d[:, None]
            + r[:, 1, None, None] * np.cos(ang) * b[:, None]
        )
        # Brachiordialis, two heads of the biceps, the elbow groove and wrist tendons.
        # Cross sections rotate with forearm pronation. Curvature depends on flexion.
        phi = ang + 0.504 * s * smooth(1.03, 1.97, T)[:, :, None]
        U = T[:, :, None]
        flex = np.clip(0.744 - 0.61 * u @ w, 0.18, 1.0)
        bulge = 0.0044 * bell((U - 0.122) / 0.184) * np.cos(3 * phi - 0.671)
        bulge += 0.0026 * bell((U - 0.105) / 0.179) - 0.0052 * bell(
            (U - 0.31) / 0.069
        ) * np.maximum(np.cos(2 * phi), 0.0)
        bulge += flex * 0.0092 * bell((U - 0.542) / 0.218) * np.maximum(np.cos(phi), 0.0) ** 2
        bulge += 0.0038 * bell((U - 0.625) / 0.254) * np.maximum(-np.cos(phi), 0.0) ** 2
        bulge += 0.0026 * np.cos(3 * phi + 0.72) * bell((U - 0.717) / 0.418)
        bulge -= 0.0035 * bell((U - 0.906) / 0.044) * np.maximum(np.cos(phi), 0.0)
        bulge += 0.0041 * np.cos(2 * phi + 1.2) * bell((U - 1.25) / 0.211)
        bulge += 0.0017 * np.sin(6 * phi - 3 * U) * bell((U - 1.633) / 0.25)
        bulge += 0.0026 * np.cos(2 * phi) * bell((U - 1.929) / 0.045)
        bulge += 0.00231 * np.sin(4 * phi + 1.28 * U) * bell((U - 0.47) / 0.32)
        bulge -= 0.00261 * np.cos(2 * phi + 0.7) * bell((U - 0.81) / 0.223)
        bulge += 0.00237 * np.cos(5 * phi - 0.622 * U) * bell((U - 1.337) / 0.231)
        bulge *= smooth(-0.24, -0.112, U) * smooth(2.09, 1.99, U)
        return p + bulge * unit(p - centers[:, None])

    t = np.linspace(-0.25, 2.111, 74)
    p = sections(t)
    m.add(p, grid(len(t), 42), (0.789, 0.476, 0.358), SKIN)
    if s > 0:
        for start, end, c, code in [
            (1.513, 1.823, (0.941, 0.901, 0.879), WHITE),
            (1.82, 1.845, (0.75, 0.121, 0.042), RED),
            (1.864, 1.889, (0.735, 0.127, 0.066), RED),
        ]:
            tt = np.linspace(start, end, 13)
            dt = 0.0076 + 0.0015 * np.sin(tt * 147)
            dt[[0, -1]] = -0.0006
            m.add(sections(tt, dt), grid(13, 42), c, code)
    return m


def fingers(s, root, elbow, wrist, t, n):
    m = Mesh()
    m.slot = ("fingers", s)
    along = unit(wrist - elbow)
    across = unit(np.cross(along, root[:3, 2]))
    side = unit(np.cross(across, along))
    relaxed = float(smooth(1089, 1099, n))
    fold = relaxed * (0.932 if s > 0 else -0.363)
    if s > 0:
        along = unit(along * (1.0 - relaxed) + v(0.876, -0.342, -0.121) * relaxed)
        side = unit(np.cross(across, along))
        across = unit(np.cross(along, side))
    f = frame(across, along, side, wrist) @ Y(0.39 * s)
    m.orb((0, 0.019, 0), (0.035, 0.046, 0.022), (0.761, 0.469, 0.323), SKIN, 18, 11, m=f)
    for i in range(4):
        x = (i - 1.5) * 0.0165
        l = [0.056, 0.068, 0.071, 0.062][i]
        k = 0.196 + 0.64 * (1 - t) + 0.31 * relaxed
        c = [
            (x, 0.043, 0.007),
            (x * 1.05, 0.061, 0.009),
            (x * (1.0 + 0.29 * t), 0.048 + l * 0.65, 0.007 + k * 0.024),
            (x * (1.0 + 0.21 * t), 0.044 + l * (1 - 0.39 * k), k * 0.052),
        ]
        m.cord(c, np.linspace(0.01, 0.006, 12), (0.746, 0.452, 0.312), SKIN, 8, 12, m=f)
    m.cord(
        [
            (-0.016 * s, 0.004, 0.006),
            (-0.034 * s, 0.019, 0.012),
            (-0.042 * s, 0.038, 0.026),
            (-0.043 * s, 0.052, 0.031),
        ],
        0.012,
        (0.78, 0.47, 0.31),
        SKIN,
        8,
        10,
        m=f,
    )
    return m
