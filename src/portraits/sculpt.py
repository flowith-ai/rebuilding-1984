from .geom import *
from scipy.sparse import csr_matrix

# x y of landmark on the cast -> measured landmark on the 864 gate.
# One fit per performer. Stiffness varies with depth across the skull.
cage = {
    2: [
        (187, 0, 173, 0),
        (143, 100, 146, 100),
        (139, 175, 151, 178),
        (547, 0, 538, 0),
        (586, 100, 584, 104),
        (600, 175, 586, 179),
        (122, 198, 136, 214),
        (86, 245, 110, 251),
        (96, 300, 132, 318),
        (139, 344, 179, 374),
        (179, 350, 213, 375),
        (153, 221, 175, 234),
        (156, 279, 188, 303),
        (181, 360, 215, 380),
        (194, 400, 221, 424),
        (202, 450, 222, 481),
        (228, 524, 246, 531),
        (303, 205, 300, 216),
        (349, 194, 347, 194),
        (349, 220, 351, 225),
        (393, 216, 394, 215),
        (495, 214, 470, 223),
        (537, 194, 517, 192),
        (537, 220, 522, 226),
        (573, 208, 559, 212),
        (355, 173, 353, 166),
        (446, 177, 439, 178),
        (530, 172, 513, 166),
        (446, 218, 437, 219),
        (404, 278, 399, 277),
        (476, 280, 469, 283),
        (401, 327, 399, 328),
        (421, 336, 418, 330),
        (460, 351, 445, 349),
        (482, 337, 469, 330),
        (500, 324, 486, 325),
        (466, 313, 462, 308),
        (373, 427, 368, 422),
        (400, 420, 399, 416),
        (449, 419, 435, 414),
        (482, 416, 469, 414),
        (527, 427, 502, 422),
        (439, 443, 431, 443),
        (448, 476, 430, 474),
        (333, 482, 326, 492),
        (542, 490, 528, 482),
        (495, 534, 481, 520),
        (443, 552, 430, 533),
        (379, 543, 378, 528),
        (323, 523, 326, 506),
        (605, 200, 589, 211),
        (623, 227, 614, 219),
        (620, 272, 610, 270),
        (597, 343, 589, 361),
        (585, 352, 577, 367),
        (575, 409, 563, 407),
        (558, 465, 541, 454),
        (324, 290, 319, 291),
        (532, 268, 536, 266),
        (298, 398, 313, 400),
        (542, 377, 539, 375),
    ],
    3: [
        (164, 0, 216, 0),
        (135, 100, 169, 102),
        (143, 181, 162, 168),
        (544, 0, 510, 0),
        (566, 100, 558, 111),
        (566, 175, 558, 168),
        (118, 241, 151, 194),
        (96, 290, 130, 245),
        (109, 340, 143, 303),
        (158, 385, 187, 337),
        (178, 385, 204, 340),
        (144, 247, 176, 201),
        (152, 315, 184, 267),
        (183, 399, 207, 357),
        (195, 449, 215, 425),
        (215, 490, 219, 470),
        (241, 524, 235, 488),
        (263, 219, 270, 213),
        (302, 199, 307, 200),
        (302, 226, 306, 224),
        (350, 219, 349, 218),
        (450, 216, 446, 208),
        (489, 197, 480, 194),
        (489, 223, 481, 218),
        (529, 214, 516, 207),
        (311, 177, 307, 172),
        (401, 173, 397, 170),
        (500, 166, 492, 157),
        (406, 219, 397, 218),
        (354, 320, 355, 298),
        (376, 326, 381, 300),
        (407, 339, 403, 322),
        (435, 324, 430, 300),
        (456, 316, 453, 298),
        (412, 298, 414, 275),
        (329, 421, 329, 381),
        (368, 408, 364, 373),
        (407, 408, 398, 373),
        (452, 409, 437, 376),
        (494, 419, 469, 384),
        (411, 437, 397, 404),
        (402, 475, 397, 447),
        (306, 471, 309, 452),
        (536, 493, 512, 442),
        (496, 530, 477, 479),
        (400, 552, 389, 510),
        (349, 548, 352, 505),
        (292, 517, 294, 475),
        (588, 232, 573, 204),
        (611, 264, 588, 236),
        (600, 332, 579, 301),
        (575, 372, 550, 343),
        (567, 419, 538, 378),
        (556, 459, 524, 414),
        (270, 273, 273, 274),
        (505, 258, 504, 257),
        (283, 388, 283, 352),
        (521, 376, 498, 351),
    ],
}


def broad(k, p, t):
    # Mesh fairing, strongest in the submalar area where the starting jaw is boxy.
    x, y, z = p[:, :3].T
    front = ramp(-57, -6, z)
    close = lambda a, b, d, e: np.exp(-(((abs(x) - a) / d) ** 2) - ((y - b) / e) ** 2)
    retain = np.maximum.reduce([close(7, -31, 18, 32), close(31, 1, 21, 11), close(6, -65, 31, 13)])
    amt = (
        (0.53 if k == 3 else 0.44)
        * front
        * ramp(5, 35, abs(x))
        * (1 - retain)
        * ramp(5, -21, y)
        * ramp(-122, -95, y)
    )
    tri = t[:, :3]
    edge = tri.ravel(), np.roll(tri, 1, 1).ravel()
    c = csr_matrix((np.ones(len(edge[0])), edge), shape=[len(p)] * 2)
    c = c + c.T
    m = np.maximum(1.0, np.ravel(c.sum(1)))
    for _ in range(10):
        p[:, :3] += amt[:, None] * (c @ p[:, :3] / m[:, None] - p[:, :3])
    # Reduce the downturned lip protrusion, support the lower lid and soften brow ridge.
    z += front * (
        1.6 * close(34, -18, 21, 11)
        - 2.1 * close(27, 12, 32, 12)
        - 1.85 * close(13, -68, 28, 11)
        + 1.35 * close(31, -49, 19, 24)
    )
    if k == 3:
        z += front * (
            1.8 * close(35, -30, 22, 27) - 2.5 * close(20, -80, 30, 22) - 2 * close(54, -65, 13, 18)
        )
        x *= 1.0 - 0.034 * front * close(47, -69, 19, 18)
    if k == 2:
        z += front * (
            1.9 * close(13, -84, 21, 12)
            - 1.4 * close(33, -36, 24, 20)
            - 2.4 * close(3, -35, 12, 12)
        )


def deform(k):
    p, t = load("actor" + str(k))
    p = p.copy()
    base = pose(k)
    s = base[2]
    b = one(k)
    broad(k, p, t)
    v, R = project(p[:, :3], base)
    a = np.array(cage[k], float)
    # Radial basis displacement field in 3D, damp the displacement through the occiput.
    z0 = np.array(
        [
            np.max(b[max(0, int(y) - 4) : int(y) + 5, int(x) - 4 : int(x) + 5, 0])
            for x, y in a[:, :2]
        ]
    )
    z0 = np.where(z0 < -200, -67, z0)
    world = np.c_[a[:, :2], z0 * s * 0.59]
    dis = a[:, 2:] - a[:, :2]
    lock = np.array(
        [[x, y, -160 * s * 0.59] for x in [240, 390, 515] for y in [20, 200, 385, 550]]
        + [[300, 691, -80], [431, 691, -80]]
    )
    anchors = np.vstack([world, lock])
    val = np.vstack([dis, np.zeros((len(lock), 2))])
    f = RBFInterpolator(anchors / 105, val, kernel="thin_plate_spline", smoothing=0.022)
    v[:, :2] += f(v * [1 / 105.0, 1 / 105.0, s * 0.59 / 105.0])
    # Ease the underside of the chin into the throat and soften bilateral tension.
    xx, yy, zz = v.T

    def target(x, y, a, b):
        return np.exp(-(((xx - x) / a) ** 2) - ((yy - y) / b) ** 2)

    frontal = ramp(-39, 4, zz)
    if k == 3:
        zz += frontal * (
            2.85 * target(327, 464, 56, 42)
            + 2.35 * target(452, 465, 48, 43)
            - 3.0 * target(398, 452, 46, 32)
        )
        yy += (
            ramp(425, 504, yy)
            * ramp(601, 524, yy)
            * (
                -15 * target(389, 518, 48, 70)
                + 5 * target(309, 483, 50, 53)
                + 5 * target(466, 479, 42, 64)
            )
        )
        yy -= frontal * (4.6 * target(332, 380, 22, 22) + 3.1 * target(470, 383, 29, 22))
        zz += 1.5 * target(292, 376, 60, 64) * frontal
    else:
        zz += frontal * (
            2.25 * target(336, 438, 38, 70)
            + 0.9 * target(505, 402, 46, 44)
            - 2.6 * target(445, 422, 54, 25)
        )
        yy -= frontal * (3 * target(371, 423, 19, 22) + 1.6 * target(502, 421, 23, 17))
        yy -= 4.25 * target(387, 520, 57, 33)
    # Work as a real 3D asset, in mm, eyes around the origin.
    out = (v - [base[0], base[1], 0]) / [s, -s, 1]
    # Taper the neck stump into the fitted throat. The back of the skull
    # meets the cervical spine behind the mastoid, below each ear.
    x, y, z = out.T
    back = ramp(-31.0, -92.0, z)
    m = ramp(-50.0, -111.0, y) * back
    rear = -129.0 + ramp(-54.0, -112.0, y) * 21.5
    z += m * np.maximum(0.0, rear - z) * 0.96
    centre = -21 if k == 2 else -10
    x += 0.29 * m * (centre - x)
    if k == 3:
        y -= ramp(23.0, 123.0, y) * 11.2
        z += ramp(-4.0, 85.0, y) * ramp(-81.0, -156.0, z) * 5.0
    return out, t, p[:, 3]


def spec():
    m = Mesh()

    def coord(x, y, z):
        return np.array([(x - 391) / 2.95, (213 - y) / 2.95, z])

    def tube(points, r):
        m.cord(points, r, (0.85, 0.82, 0.73), METAL, 10)

    for i, (cx, cy, rx, ry) in enumerate([(309.7, 209.8, 65.8, 63.1), (486.4, 201.1, 64.7, 62.8)]):
        s = 1 if i else -1
        ring = np.array(
            [
                coord(
                    cx + rx * np.cos(u),
                    cy + ry * np.sin(u),
                    35.1 - 2.5 * s - 4.05 * s * np.cos(u) + 3.6 * np.sin(u),
                )
                for u in np.linspace(0, np.pi * 2, 97)
            ]
        )
        tube(ring, 0.72)
        tube(ring - [0, 0, 1.22], 0.44)
        # Convex lens joined to its own bezel
        shell = []
        for e in np.linspace(0.001, 0.986, 10):
            shell.append(
                coord(cx, cy, 35.1 - 2.5 * s)
                + (ring[:-1] - coord(cx, cy, 35.1 - 2.5 * s)) * e
                + [0, 0, 1.3 - 1.82 * e * e]
            )
        from .mesh import grid

        m.add(np.array(shell), grid(10, 96), (0.21, 0.23, 0.28), GLASS)
        start = ring[0 if i else 48]
        end = coord(569 if i else 172, 181 if i else 201, -64)
        tube(
            [
                start,
                (start + end) * 0.5 + np.array([s * 2.0, 0.5, 5.0]),
                end,
                end + [1, -3, -12],
                end + [0.0, -11.0, -18.0],
            ],
            0.72,
        )
        # Narrow, transparent pads and short metal arms to the sides of the nose.
        foot = coord(395 + 22 * s, 225, 21.7)
        tube(
            [ring[4 if i == 0 else 44], foot + [s * 1.0, 0.4, 6.5], foot + [s * 1.0, 0.0, 1.0]],
            0.64,
        )
        m.orb(foot, [1.35, 4.8, 3.6], (0.31, 0.33, 0.36), METAL, 16, 10)
        # Temple hinge, inset screw and the small step on the inner bezel.
        hinge = start + [1.95 * s, 0.15, -0.75]
        m.cord([hinge - [0, 1.49, 0], hinge + [0, 1.49, 0]], 0.78, (0.61, 0.62, 0.64), METAL, 12)
        m.orb(hinge + [0, 1.47, 0], [0.78, 0.25, 0.73], (0.8, 0.78, 0.71), METAL, 12, 6)
        m.orb(start + [1.4 * s, 0, 0], [2.3, 1.46, 1.5], (0.71, 0.78, 0.84), METAL, 12, 6)
    tube(
        [
            coord(370, 189, 40),
            coord(387, 185, 41),
            coord(403, 182, 40),
            coord(416, 183, 38),
            coord(424, 186, 35),
        ],
        1.04,
    )
    p, t = m.done()
    return p[:, :3], t, p[:, 3]


def throat(k):
    # Neck section measured separately from the lower jaw. Place it behind the jaw.
    cx, cy, s, *_ = pose(k)
    if k == 2:
        prof = [
            [280, 360, 104, -75, 25],
            [357, 364, 148, -69, 39],
            [412, 373, 152, -64, 43],
            [482, 375, 151, -60, 48],
            [533, 372, 151, -60, 41],
            [585, 369, 153, -57, 41],
            [615, 373, 169, -57, 44],
            [687, 373, 242, -68, 56],
            [772, 378, 340, -73, 75],
        ]
    else:
        prof = [
            [274, 351, 103, -75, 25],
            [336, 355, 147, -68, 38],
            [384, 362, 155, -63, 42],
            [432, 366, 152, -61, 46],
            [507, 365, 149, -59, 48],
            [533, 363, 153, -59, 47],
            [584, 364, 208, -60, 58],
            [660, 372, 289, -66, 69],
            [770, 381, 376, -70, 86],
        ]
    prof = np.array(prof)
    f = PchipInterpolator(prof[:, 0], prof[:, 1:], axis=0)
    y, theta = np.meshgrid(
        np.linspace(prof[0, 0], prof[-1, 0], 56), np.arange(96) * 2 * np.pi / 96, indexing="ij"
    )
    x0, width, cen, thick = f(y).transpose(2, 0, 1)
    x = np.sin(theta)
    z = cen + thick * np.cos(theta)
    # Nape and sternocleidomastoid volume. Preserve the narrow frontal outline.
    z -= ramp(0.05, -0.8, np.cos(theta)) * (18.0 + 5.0 * np.exp(-(((y - 414) / 82.0) ** 2)))
    z -= ramp(0.28, 0.86, np.cos(theta)) * 7.0 * np.exp(-(((y - 466) / 72.0) ** 2))
    z -= ramp(0.9, 0.18, abs(np.cos(theta))) * 14.0 * np.exp(-(((y - 414) / 104.0) ** 2))
    slant = 0.85 - 0.0019 * (y - 370)
    z += np.maximum(np.cos(theta), 0.0) * (
        2.85 * np.exp(-(((np.abs(x) - slant) / 0.13) ** 2))
        + 3.8 * np.exp(-(((x - 0.17) / 0.19) ** 2) - ((y - 566.0) / 39.0) ** 2)
    )
    v = np.stack([(x * width + x0 - cx) / s, (cy - y) / s, z], axis=2)
    from .mesh import grid

    m = Mesh()
    m.add(v, grid(56, 96)[:, ::-1], (0.8, 0.75, 0.65), 23)
    p, t = m.done()
    return p[:, :3], t, p[:, 3]


def make(k):
    from .anatomy import refine

    xyz, t, j = refine(k, *deform(k))
    # Remove the base of the neck, pair the deforming jaw with a new throat.
    y = pose(k)[1] - xyz[:, 1] * pose(k)[2]
    ok = y[t[:, :3]].min(1) < (555 if k == 2 else 530)
    t = t[ok]
    parts = [(xyz, t, j), throat(k)]
    if k == 3:
        parts.append(spec())
    return parts
