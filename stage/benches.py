"""Measured seat blocks and individually phased performance in the assembly hall."""

from twill import *
from faces import head


@lru_cache(None)
def lower(cut, lod):
    m = Mesh()
    for s in [-1, 1]:
        knee = v(
            s * (0.102 + 0.024 * sin(cut * 7.38)),
            0.451 + 0.008 * sin(cut * 3.56),
            0.40 + 0.016 * s * cos(cut),
        )
        foot = v(s * (0.113 + 0.038 * sin(cut * 5.4)), 0.082, 0.403 + 0.051 * sin(s + cut))
        m.merge(limb(v(0.086 * s, 0.473, 0.0), knee, foot, True, lod, cut, True))
        m.merge(shoe(lod), T(*foot) @ Y(s * 0.108))
    # Trouser seat and the compressed roll at the front of the belt.
    m.orb((0, 0.484, 0.023), (0.179, 0.083, 0.147), slate * 0.8, CLOTH, 24, 10)
    if lod < 2:
        m.lathe(
            [
                (0.471, 0.19, 0.165, 0.0),
                (0.482, 0.199, 0.174, 0.014),
                (0.49, 0.198, 0.171, 0.018),
                (0.506, 0.179, 0.156, 0.019),
            ],
            slate * 0.833,
            CLOTH,
            38,
            f=0.031,
            steps=9,
        )
    return m


@lru_cache(None)
def upper(cut, lod):
    m = Mesh()
    m.merge(smock(cut, False, lod))
    m.merge(throat_m(cut, lod))
    for s in [-1, 1]:
        # Sleeves are one surface from shoulder to wrist. Most of the front row lets
        # the hands hang between knees, while some rest a forearm across the thigh.
        a0 = v(0.193 * s, 0.419 + 0.008 * sin(cut * 3 + s), 0.006)
        e = v(s * (0.203 + 0.009 * cos(s + cut)), 0.158, 0.067 + 0.04 * sin(cut + s))
        wrist = v(s * 0.222, -0.103, 0.142 + 0.061 * sin(cut + s))
        twist = -0.06
        if cut in (2, 3, 6) or (cut in (4, 7) and s == 1):
            e = v(0.213 * s, 0.163, 0.101 + 0.016 * sin(3 * cut + s))
            wrist = v(
                s * (0.047 + 0.044 * cos(cut)), 0.049 + 0.016 * s, 0.312 + 0.021 * sin(s + cut)
            )
            twist = -0.78
        if cut in (0, 1):
            e = v(0.208 * s, 0.151, 0.063 + 0.016 * s)
            wrist = v(0.209 * s, -0.074, 0.212 - 0.025 * s)
        m.merge(limb(a0, e, wrist, False, lod, cut, True))
        if lod < 2:
            m.merge(
                palm(s, 3 if cut % 2 else 2, 1),
                T(*(wrist + [0, 0.017, -0.01])) @ X(twist) @ Y(0.24 * s) @ S(0.95, 0.845, 0.896),
            )
    if cut == 6:
        for side in (-1, 1):
            m.cord(
                a(
                    [
                        (0.067, 0.55, 0.012),
                        (0.087, 0.493, 0.091),
                        (0.071, 0.405, 0.138),
                        (0.036, 0.354, 0.148),
                    ]
                )
                * [side, 1, 1],
                0.005,
                (0.16, 0.18, 0.21),
                RUBBER,
                6,
                14,
            )
        m.orb((0, 0.347, 0.151), (0.047, 0.043, 0.033), a(iron) * 0.64, RUBBER, 18, 8)
        m.lathe(
            [(-0.017, 0.033), (0.012, 0.029), (0.016, 0.018)],
            a(iron) * 0.6,
            RUBBER,
            18,
            T(0, 0.346, 0.172) @ X(1.44),
        )
    b, tr = m.done()
    b[:, 7] *= np.where(b[:, 3] == CLOTH, 1, 0)
    return m


@lru_cache(None)
def cap(lod):
    m = Mesh()
    m.lathe(
        [
            (0.01, 0.078, 0.091, -0.07),
            (0.017, 0.084, 0.095, -0.07),
            (0.031, 0.083, 0.093, -0.07),
            (0.039, 0.08, 0.094, -0.072),
            (0.066, 0.074, 0.086, -0.08),
            (0.092, 0.057, 0.064, -0.094),
            (0.119, 0.023, 0.047, -0.117),
            (0.124, 0.003, 0.007, -0.124),
        ],
        (0.21, 0.237, 0.284),
        CLOTH,
        24 if lod else 52,
        f=0.031,
        steps=12,
    )
    return m


@lru_cache(None)
def bench():
    m = Mesh()
    m.box((0, 0.363, 0.014), (0.529, 0.041, 0.341), (0.167, 0.128, 0.109), STEEL)
    for s in [-1, 1]:
        m.box((0.208 * s, 0.173, 0.055), (0.028, 0.366, 0.307), ink, STEEL)

    return m


def persona(n, seed, row, place, post):
    r = sin(seed * 26.413)
    q = cos(seed * 14.16)
    p = sin(seed * 33.53)
    cut = (seed * 43 + 1) % 8
    face = 1 + abs((seed * 13 + 8) % 11)
    height = 1.0 + 0.05 * r + 0.014 * p
    width = 0.92 + 0.057 * q
    angle = 0.009 + 0.121 * p
    pitch = 0.034 + 0.04 * q
    tilt = -0.012 + 0.045 * r
    yaw = 0.04 + 0.184 * p
    nod = -0.23 + 0.078 * q
    sz = 0.97 + 0.07 * p
    if row >= 0:
        # The heads look toward the projection, not toward the travelling camera.
        yaw = 0.149 + 0.161 * p
        nod = -0.214 + 0.076 * q
        angle = 0.083 + 0.081 * p
        if row == 0 and place in range(5):
            cut = [0, 1, 2, 4, 6][place]
            face = [8, 6, 2, 4, 7][place]
            height = [0.999, 1.078, 1.029, 1.007, 1.044][place]
            width = [0.963, 0.951, 0.917, 0.923, 0.964][place]
            angle = [-0.196, -0.062, 0.004, -0.071, -0.033][place]
            yaw = [0.436, 0.122, 0.015, 0.047, 0.013][place]
            nod = [-0.218, -0.241, -0.218, -0.133, -0.187][place]
            sz = [1.051, 1.019, 1.044, 0.978, 0.991][place]
            pitch = [0.124, 0.086, 0.071, 0.042, 0.043][place]
        if row == 1 and place in range(4):
            cut = [3, 6, 1, 7][place]
            angle = 0.028
            height = [0.965, 1.072, 0.981, 0.983][place]
            yaw = [0.239, 0.226, 0.19, 0.041][place]
    shock = n - 1196.6 - 1.17 * q - 0.694 * max(0, row) - 0.652 * place
    response = float(smooth(-1.0, 7.0, shock)) if post else 0.0
    vibr = np.exp(-max(0.0, shock - 5) * 0.043) * sin(shock * 0.408 + p) if post else 0.0
    # A sharp onset followed by a held expression. Subdued after-motion, staggered
    # blinks and individual breaths preserve the stillness of the source.
    breath = sin(n * (0.051 + 0.011 * r) + seed * 8.7)
    if post:
        pitch -= 0.029 * response + 0.011 * vibr
        nod -= 0.045 * response + 0.024 * vibr
        nod += 0.011 * float(smooth(1215.0, 1241.0, n))
        yaw += 0.027 * response + 0.012 * vibr
        if row == 0 and place in range(4):
            yaw += [0.015, 0.028, 0.009, 0.035][place]
        if row > 0:
            yaw += 0.052
        if row == 0:
            yaw -= 0.071 * float(smooth(1243.0, 1264.0, n))
            if place == 1:
                height -= 0.011
            if place == 2:
                height += 0.034
    else:
        nod += 0.008 * sin(n * 0.098 + seed * 4.1)
        if n < 653 and row == 0:
            width *= 0.913
            height *= 0.979
            angle += 0.084
            yaw += [-0.008, -0.053, 0.018, -0.041, 0.008][place] if place < 5 else 0.0
            nod += [-0.045, -0.034, -0.026, -0.012, 0.00][place] if place < 5 else 0.0
            if place == 0:
                pitch -= 0.047
                angle += 0.114
                sz *= 1.056
            elif place == 1:
                pitch -= 0.011
                sz *= 1.036
        elif row == 0 and place == 0:
            yaw += 0.083
    if post:
        # Individual forward drift as the initial reaction settles down.
        width *= 0.905
        pitch += 0.012 + 0.007 * breath
        yaw += 0.019 * sin(0.076 * n + seed)
        if row == 0 and place in range(5):
            yaw += [0.197, 0.064, 0.049, 0.058, 0.005][place]
            nod += [0.129, 0.043, 0.037, 0.045, 0.0][place]
            angle += [-0.089, -0.061, -0.039, -0.021, 0.013][place]
            if place == 0:
                sz *= 1.042
    elif row == 0 and place < 5:
        pitch += 0.012 * breath
        yaw += 0.014 * sin(0.087 * n + seed) + [0.057, 0.029, -0.035, -0.082, -0.018][place]
    wind = response * (0.45 + 0.27 * p + 0.251 * vibr)
    shut = 0.96 * float(bell((((n + seed * 18.837) % 118) - 16.3) / 1.169))
    if post:
        shut = max(
            shut, 0.22 + 0.152 * q + 0.119 * breath + 0.607 * float(bell((shock - 7.4) / 2.63))
        )
        if row == 0 and place == 0:
            shut = max(shut, 0.67 + 0.093 * breath)
        if row == 0 and place == 1:
            shut = max(shut, 0.526 + 0.068 * breath)
    jaw = response * (0.014 + 0.005 * r + 0.0024 * sin(seed * 4.4 + n * 0.143) + 0.0027 * vibr)
    if row == 0 and 0 <= place <= 4 and post:
        jaw = response * (
            [0.0189, 0.0193, 0.0067, 0.0134, 0.008][place]
            + 0.0015 * sin(n * 0.151 + p)
            + 0.0016 * vibr
        )
    chest = (
        T(0.003 * q + 0.002 * cos(seed + n * 0.051), 0.476, 0.005)
        @ Y(angle)
        @ X(pitch - 0.0056 * breath)
        @ Z(tilt * 0.541)
        @ S(width, height + 0.0034 * breath, (0.949 if post else 1.011) + 0.039 * p)
    )
    neck = (
        T(
            0.005 * p,
            0.707 + (0.006 if post else 0) + 0.0019 * sin(0.076 * n + seed),
            (0.027 if cut == 0 else 0.012) + (0.037 if post else 0),
        )
        @ Y(yaw + 0.008 * sin(0.066 * n + seed))
        @ X(nod - pitch - 0.007 * breath)
        @ Z(0.022 * q + 0.004 * sin(0.083 * n + seed))
        @ T(0, 0, 0.075)
        @ S(sz / width * 0.974, sz / height, sz / ((0.949 if post else 1.011) + 0.039 * p))
    )
    return cut, face, chest, neck, wind, jaw, shut


def sit(f, n, z, x, lod, seed, post=False, back=False, row=-1, place=0, base=0.0):
    cut, face, chest, neck, wind, jaw, shut = persona(n, seed, row, place, post)
    # In the extreme wide only change two cuts per side; share topology in the far benches.
    if lod == 2:
        cut = cut % 3
        face = 1 + face % 4
    world = T(x, base, z) @ Y(pi if back else 0.0)
    key = 0.99 + 0.08 * sin(7.31 * seed)
    f.add(bench(), world, cast=False)
    f.add(lower(cut, lod), world, key * 0.971, cast=lod < 2)
    f.add(
        upper(cut, lod),
        world @ chest,
        key * (0.982 if place == 0 else 1.134 if row == 0 and place == 1 else 1.0),
        wind=wind,
        cast=lod < 2,
    )
    M = world @ chest @ neck
    detail = lod if row >= 0 else min(2, lod + 1)
    f.add(
        head("m", detail, face),
        M,
        (0.93 + 0.087 * cos(seed * 4.613)) * (0.73 if row == 0 and place == 1 else 1.0),
        jaw=jaw,
        gaze=0.079 + 0.044 * sin(seed * 0.81 + 0.028 * n),
        wind=shut,
        cast=lod < 2,
    )
    if row >= 1 and (
        place == 1 and row % 3 == 1 or (post and row == 2 and place == 0) or seed % 13 == 1
    ):
        f.add(cap(lod), M @ S(1.11, 1.079, 1.057), key, cast=lod < 2)
