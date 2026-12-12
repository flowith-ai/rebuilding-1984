from mesh import *
from human import human
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


# The origin of each head is midway between the eyes. Set the jaw control in metres.
@lru_cache(None)
def head(kind="m", lod=1, variant=0):
    if lod == 2:
        return head(kind, 1, variant).cheap(0.013)
    if lod == 3:
        return head(kind, 1, variant).cheap(0.027)
    mesh = Mesh()
    v0, g, j = human(kind)
    p = v0 - j["l-eye"] * [0, 1, 1]
    q = g["body"]
    # Form a neckline hidden inside the costume
    q = q[(p[q, 1].min(1) > -0.185) & (abs(p[q, 0]).max(1) < 0.132)]
    lip = p[520, 1]
    e = np.stack([q, np.roll(q, 1, axis=1)], axis=2).reshape(-1, 2)
    st = csr_matrix(
        (np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1), (e[:, 0], e[:, 1])),
        shape=(len(p), len(p)),
    )
    d = dijkstra(st, directed=False, indices=[509, 493], limit=0.06)
    idx, inv = np.unique(q, return_inverse=True)
    q = inv.reshape(q.shape)
    p = p[idx]
    rest = p.copy()
    x, y, z = p.T
    sep = np.minimum(d[0, idx], 1) - np.minimum(d[1, idx], 1)
    wt = smooth(lip + 0.012, lip - 0.028, y)
    wt = wt + (smooth(-0.002, 0.002, sep) - wt) * smooth(0.03, 0.012, abs(y - lip)) * smooth(
        0.028, 0.015, abs(x)
    )
    wt *= smooth(-0.072, 0.018, z) * smooth(-0.165, -0.119, y)
    w = abs(x)
    f = kind == "f"
    if variant:
        # Individual brow ridge, chin, cheeks and skull
        z += 0.004 * sin(variant * 1.57) * bell((y + 0.03) / 0.036) * bell((w - 0.04) / 0.027)
        z += 0.009 * cos(variant * 1.46) * bell((y + 0.101) / 0.021) * smooth(-0.03, 0.01, z)
        x *= (
            1
            + 0.13 * cos(4.3 * variant) * bell((y + 0.075) / 0.045)
            + 0.045 * sin(variant * 2.0) * smooth(0.024, 0.07, y)
        )
        y += 0.011 * cos(variant * 3.7) * smooth(0.03, 0.11, y)
    if kind == "b":
        x *= 1 + 0.111 * bell((y + 0.084) / 0.041)
        z += 0.0045 * bell((y - 0.013) / 0.014) * bell((w - 0.038) / 0.021)
    if kind == "b":
        # Cheek planes, brow folds and a tighter open mouth silhouette.
        z += 0.006 * bell((y + 0.016) / 0.011) * bell((w - 0.034) / 0.019) * smooth(-0.01, 0.019, z)
        z -= (
            0.0027
            * bell((w - 0.027 - 0.33 * (-0.046 - y)) / 0.00165)
            * bell((y + 0.064) / 0.024)
            * smooth(-0.006, 0.012, z)
        )
        z += 0.004 * bell((y + 0.04) / 0.02) * bell((w - 0.014) / 0.015) * smooth(0.01, 0.022, z)
        x *= 1 - 0.137 * bell((y + 0.074) / 0.035) * bell(w / 0.049)
    if f:
        x *= 0.967 - 0.049 * bell((y + 0.083) / 0.025)
        y *= 1.04
        z += 0.003 * bell((y + 0.029) / 0.019) * bell((w - 0.044) / 0.015)
    # raise bridge, define lips and recessed eye corners
    z += 0.0017 * bell((y - 0.016) / 0.009) * bell((w - 0.03) / 0.018) * smooth(0, 0.014, z)
    # Carve the facial planes on the base cage before subdivision. Surface
    # controls are in millimetres and fall off with distance to the landmarks.
    fr = smooth(-0.016, 0.016, z)

    def spot(X, Y, rx, ry):
        return fr * bell((w - X / 1000) / (rx / 1000)) * bell((y - Y / 1000) / (ry / 1000))

    if f:
        # Fuller temples, rounder chin, high malar ridge, shorter, more open mouth.
        x *= (
            1.0
            + 0.078 * spot(52, -41, 38, 38)
            + 0.131 * spot(19, -90, 33, 22)
            - 0.064 * spot(22, -66, 14, 10)
        )
        z += (
            0.0026 * spot(43, -22, 16, 14)
            - 0.0022 * spot(48, -50, 16, 15)
            + 0.0023 * spot(5, -95, 18, 12)
        )
        z -= 0.0026 * spot(4, -38, 9, 14) + 0.0015 * spot(17, -9, 9, 6)
        z += 0.0017 * spot(12, -39, 5, 7) - 0.0011 * spot(0, -50, 3, 6)
        z -= 0.0016 * spot(29, 7, 17, 8) + 0.0022 * spot(33, -6, 17, 6)
        y += (
            0.0014 * spot(32, 4, 18, 3)
            - 0.002 * spot(20, -62, 6, 6)
            + 0.0014 * spot(0, -100, 30, 12)
        )
        z += 0.0015 * spot(9, -71, 14, 4) - 0.0014 * spot(20, -65, 4, 4)
        x += 0.00085 * spot(2, -39, 17, 21)
        y += 0.0016 * np.sign(x) * spot(30, 14, 19, 11)
        lip *= 1.04
    else:
        # Different crania, nose bridges, ears and jaws for the men in the front benches.
        c = cos(variant * 7.73)
        s = sin(variant * 5.13)
        x *= (
            1
            + (0.083 * c + 0.058) * smooth(0.014, 0.083, y)
            + 0.044 * s * bell((y + 0.044) / 0.033)
        )
        z += 0.0038 * spot(12, 11, 9, 14) + (0.001 + 0.002 * c) * spot(38, 17, 13, 10)
        z -= 0.0019 * spot(36, -9, 19, 6) + 0.0024 * spot(49, -46, 17, 18)
        z += 0.002 * spot(41, -24, 17, 15) + 0.004 * c * spot(6, -40, 10, 22)
        z += 0.0027 * spot(9, -97, 21, 13) - 0.0019 * spot(8, -87, 21, 5)
        x *= 1.0 + 0.092 * s * spot(14, -42, 12, 31) + 0.084 * c * spot(26, -69, 26, 16)
        # Brow pinch, infraorbital fold, nasolabial furrow.
        z -= 0.0019 * spot(6, 17, 2, 16) + 0.0012 * spot(26, -14, 14, 2.5)
        z -= (
            0.0016
            * fr
            * bell((w - 0.021 + 0.385 * (y + 0.048)) / 0.0027)
            * bell((y + 0.061) / 0.023)
        )
        y -= 0.0021 * spot(14, 8, 11, 9) + 0.0012 * s * spot(25, -63, 11, 10)
        if kind == "m" and variant == 6:
            x *= 1.032 - 0.116 * spot(24, -76, 29, 31)
            z += 0.0034 * spot(2, -13, 11, 14) + 0.0017 * spot(38, -19, 11, 10)
            z -= 0.0022 * spot(31, 12, 15, 7) + 0.0041 * spot(18, -48, 6, 5)
            y += 0.0021 * spot(30, 1, 16, 3)
        if kind == "b":
            z += 0.0023 * spot(32, -26, 19, 18) + 0.0031 * spot(13, -43, 9, 8)
            z -= 0.0021 * spot(28, 8, 16, 12)
            x *= 1 + 0.105 * spot(20, -65, 28, 17)
    if f:
        x *= 1.0 - 0.087 * spot(38, -81, 30, 27) - 0.063 * spot(53, 38, 19, 23)
        x *= 1.0 + 0.052 * spot(54, -23, 21, 14) - 0.051 * spot(49, -50, 16, 13)
        y -= 0.0031 * spot(8, -103, 31, 16)
        z += 0.0029 * spot(40, -20, 17, 12) - 0.0031 * spot(41, -45, 14, 20)
        z += 0.0021 * spot(0, -24, 6, 19) + 0.002 * spot(10, -46, 6, 5)
        z -= 0.0025 * spot(0, -47, 16, 4) + 0.0018 * spot(13, -28, 6, 12)
        z += (
            0.0016 * spot(16, 10, 12, 8)
            + 0.0036 * spot(34, 13, 17, 10)
            - 0.0022 * spot(22, 6, 13, 5)
        )
        z -= 0.0026 * spot(29, -10, 11, 5) + 0.0014 * spot(33, -15, 16, 3)
        z -= 0.0016 * spot(7, -82, 16, 5) + 0.0013 * spot(20, -64, 4, 5)
        z += 0.0024 * spot(7, -95, 12, 10) + 0.0015 * spot(13, -55, 6, 11)
        z -= (
            0.00175
            * fr
            * bell((w - 0.021 + 0.316 * (y + 0.049)) / 0.0032)
            * bell((y + 0.056) / 0.016)
        )
        x *= 1.0 - 0.087 * spot(18, -62, 16, 8) + 0.043 * spot(12, -37, 12, 9)
        # Lid pressure, slight lift in the outer canthus, unequal lip corners.
        y -= 0.00076 * spot(30, 3.2, 15, 3.2) + 0.00067 * np.sign(x) * spot(27, 9, 12, 6)
        y += 0.00088 * spot(34, -5, 16, 4) + 0.0014 * spot(42, 0, 6, 8)
        y += 0.0016 * spot(18, -64, 5, 4) + 0.0011 * np.sign(x) * spot(22, -63, 8, 9)
        y -= 0.0015 * spot(8, -58, 8, 6)
        x += 0.0013 * spot(4, -36, 12, 17) - 0.0014 * spot(13, -79, 26, 22)
        z += 0.0015 * spot(8, -69, 11, 3) + 0.0019 * spot(6, -59, 9, 4)
        # Local compression at the lip corners and a slightly longer chin.
        x *= 1.0 - 0.03 * spot(11, -64, 19, 10) + 0.019 * spot(31, -94, 15, 19)
        y -= 0.0022 * spot(6, -89, 42, 41) + 0.0002 * spot(16, -39, 28, 17)
        y += 0.0012 * spot(5, -59, 5, 5) + 0.0007 * spot(16, -63, 6, 6)
        z += 0.0021 * spot(11, -63, 11, 9) + 0.0022 * spot(6, -42, 12, 5)
        z += 0.0019 * spot(45, -45, 19, 21) - 0.0016 * spot(33, -20, 16, 11)
        z += 0.0013 * spot(33, 0, 17, 11)
        y += 0.00069 * spot(33, 4, 17, 5) - 0.00063 * spot(32, -5, 15, 3)
        # Open the palpebral fissure under the lash line. Pin eyeball
        # centres and shorten the upper lip relative to the philtrum.
        z += 0.0025 * spot(35, -24, 19, 13) - 0.0028 * spot(29, -40, 13, 12)
        z += 0.002 * spot(19, 12, 10, 8) - 0.0026 * spot(40, 4, 13, 7)
        y += 0.0013 * spot(30, 4, 16, 4) - 0.0011 * spot(30, -5, 14, 3)
        x *= 1.0 + 0.062 * spot(26, -53, 20, 18) - 0.047 * spot(31, -89, 22, 17)
        x += 0.00092 * spot(18, 22, 34, 27) - 0.0014 * spot(26, -64, 35, 33)
        y += 0.0028 * spot(13, -68, 29, 25)
        z += 0.0022 * spot(1, -39, 10, 12) + 0.0023 * spot(7, -65, 13, 8)
        # Upper lip bow and the rounded peak under the left cheekbone.
        z += 0.0018 * spot(6, -59, 8, 3) + 0.0016 * spot(10, -67, 8, 4)
        x *= 1.0 + 0.112 * spot(16, -62, 14, 9)
        y += 0.00098 * spot(13, -6, 25, 9) * np.sign(x)
        z += 0.0019 * spot(3, -31, 6, 14) - 0.0022 * spot(22, -32, 10, 13)
        # Keep the corners of the mouth tethered to the cheek when the jaw drops.
        side = spot(18, -64, 11, 11)
        a0 = spot(4, -62, 13, 9)
        wt += side * 0.807 * (0.484 - wt)
        wt += a0 * 0.095 * (0.434 - wt)
        y += 0.00115 * a0 - 0.0021 * side + 0.00052 * spot(7, -57, 7, 6)
        x *= 1.0 - 0.091 * spot(17, -63, 14, 8)
        z += 0.00093 * spot(4, -66, 12, 6) - 0.00163 * side
        z += 0.00188 * spot(29, -31, 13, 14) + 0.00078 * spot(19, -37, 14, 19)
        y += 0.00108 * spot(14, -99, 23, 20)
        x *= 1.0 + 0.063 * spot(44, -56, 17, 26) + 0.046 * spot(31, -78, 21, 20)
        z += 0.00108 * spot(30, 14, 14, 9) - 0.00072 * spot(29, -11, 11, 6)
        y += 0.00091 * spot(30, 4, 11, 6) - 0.00053 * spot(29, -6, 11, 5)
        # A shorter chin, soft lower lids and a taper toward the corners
        # of the lip opening. Maintain separate weights for the upper lip.
        y += 0.004 * spot(9, -104, 31, 16) - 0.00092 * spot(28, 0, 14, 10)
        y += 0.0018 * spot(1, -43, 9, 5)
        z += 0.00172 * spot(13, -39, 7, 6) - 0.0015 * spot(21, -32, 14, 18)
        z -= 0.0020 * spot(46, -59, 15, 14) + 0.0013 * spot(30, -12, 18, 7)
        z += 0.001 * spot(4, -64, 11, 9) + 0.00091 * spot(31, 13, 16, 5)
        x *= 1.0 - 0.078 * spot(13, -67, 12, 8) - 0.027 * spot(32, -81, 22, 19)
        y += 0.00124 * spot(4, -59, 7, 3) - 0.00063 * spot(16, -64, 9, 6)
        wt += 0.195 * spot(15, -67, 9, 8) * (0.54 - wt)
        wt += 0.139 * spot(5, -58, 6, 5) * (0.08 - wt)
        lip += 0.0007
    # Skin under the ear and the neck surface is narrower than the costume.
    x *= 1.0 - (0.206 if f else 0.065) * smooth(-0.10, -0.176, y)
    if f:
        # Tuck the cut edge under the sternomastoid rather than exposing a flat shelf.
        x *= 1.0 - 0.392 * smooth(-0.116, -0.164, y)
        z += (0.45 * (-0.061 - z)) * smooth(-0.123, -0.164, y)
    if kind == "m":
        # Lean zygoma, temporal hollows, undercut chin, narrow neck, and a pronounced
        # mandibular angle. Keep the eye centres registered to the ocular inserts.
        lean = 0.93 + 0.057 * sin(variant * 4.769)
        side = smooth(0.023, 0.062, w)
        temple = bell((y - 0.018) / 0.022)
        hollow = bell((y + 0.052) / 0.024)
        x *= 1.0 - side * (0.054 * temple + 0.097 * hollow + 0.124 * bell((y + 0.088) / 0.031))
        x *= 1.0 - (0.041 + 0.036 * sin(variant * 2.353)) * smooth(0.028, 0.067, y)
        x *= 1.0 - 0.115 * smooth(-0.067, -0.113, y)
        x *= 1.0 - 0.729 * smooth(-0.109, -0.154, y)
        z += (-0.076 - z) * 0.951 * smooth(-0.095, -0.149, y)
        z += 0.0063 * spot(44, -19, 16, 14) - 0.0064 * spot(37, -46, 15, 22)
        z += 0.0027 * spot(13, -96, 21, 14) + 0.0017 * spot(4, -34, 11, 23)
        if variant in (3, 8):
            x *= 1.0 - 0.086 * spot(23, -64, 22, 16)
            z += 0.002 * spot(44, -16, 16, 14) - 0.002 * spot(9, -92, 18, 9)
            z -= 0.0039 * spot(5, -42, 14, 12)
            y += 0.003 * spot(2, -105, 31, 15)
            z -= 0.005 * smooth(0.02, 0.067, y)
            z += 0.003 * smooth(0.064, 0.018, abs(y)) * smooth(0.12, 0.18, -z)
            z -= 0.0021 * spot(25, -9, 15, 7)
        z += 0.0033 * spot(18, 8, 24, 9) - 0.0022 * spot(36, -5, 16, 6)
        z -= 0.0018 * spot(23, -15, 13, 4) + 0.002 * spot(7, -80, 16, 5)
        y += 0.0015 * spot(0, -96, 17, 11) - 0.0013 * spot(26, -67, 8, 6)
        y += 0.0047 * side * bell((y + 0.096) / 0.025)
        # More exposed helix. Reduce cheek fullness behind the nose on the visible side.
        pinna = smooth(0.065, 0.08, w) * bell((y + 0.026) / 0.038)
        x *= 1 + 0.059 * pinna
        z -= 0.007 * pinna
        x += 0.0016 * spot(4, -26, 11, 29) + 0.001 * spot(20, -69, 21, 12)
        z += 0.0014 * np.sign(x) * spot(32, 14, 21, 9)
        if variant in (3, 6, 8):
            # Zygomatic arch, hollow below the lip and a lean jaw at the ear.
            z += 0.0024 * spot(16, -62, 11, 10) - 0.0031 * spot(20, -95, 30, 24)
            x *= 1.0 - 0.057 * spot(43, -57, 32, 24)
            x *= 1.0 + 0.044 * spot(7, -20, 24, 15)
            z += 0.0011 * spot(34, -10, 13, 7) - 0.0012 * spot(28, 6, 11, 5)
            y += 0.0031 * spot(8, -98, 35, 21)
            if variant == 8:
                z += 0.0024 * spot(19, -19, 12, 13) - 0.002 * spot(3, -91, 36, 23)
                y += 0.0021 * spot(11, -71, 19, 7)
                z += 0.004 * pinna
            if variant == 6:
                y -= 0.0011 * spot(30, -5, 12, 3)
                x *= 1.0 + 0.039 * spot(44, -35, 28, 34)
                z += 0.0044 * spot(42, -29, 23, 21) + 0.0031 * spot(19, -55, 15, 8)
                y += 0.00063 * spot(21, -13, 28, 10)
                z += 0.0022 * spot(21, 17, 16, 10)
    if kind == "m":
        # Carry the hollow behind the jaw in to the angle of the mandible.
        # Preserve the plane of the jaw itself and recess the neck stump.
        x *= 1.0 - 0.228 * smooth(-0.071, -0.113, y) * smooth(0.0, -0.067, z)
        if variant == 6:
            # Flatter brow, upper lid resting on the iris and a wider, soft lip seam.
            x *= 1.0 + 0.042 * spot(34, -66, 25, 21) + 0.051 * spot(49, -44, 17, 18)
            y += 0.0017 * spot(29, -10, 18, 13) - 0.0023 * spot(32, 6, 14, 6)
            z -= 0.0036 * spot(19, 14, 16, 15) + 0.0024 * spot(30, -11, 18, 9)
            y += 0.0011 * spot(41, -4, 12, 7)
            z += 0.0026 * spot(42, -27, 15, 11) + 0.0017 * spot(11, -47, 6, 8)
            x *= 1.0 + 0.158 * spot(18, -66, 19, 14) + 0.032 * spot(11, -42, 14, 17)
            z += 0.0023 * spot(10, -74, 22, 5) - 0.0019 * spot(17, -82, 19, 5)
            z -= 0.0026 * spot(24, -53, 5, 13)
            y += 0.0031 * spot(23, -91, 34, 22) - 0.0017 * spot(8, -74, 18, 8)
            y += 0.0017 * spot(12, -63, 12, 8) - 0.0018 * spot(22, -68, 9, 11)
            z += 0.0017 * spot(8, -64, 12, 7) + 0.0012 * spot(7, -94, 22, 7)
            z += 0.00094 * np.sign(x) * spot(33, -5, 17, 18)
    if kind != "b":
        # The eyeball sits behind the lid edge. Round the tarsus over the
        # globe, lift the upper fold slightly and taper the outer corner.
        lid = spot(30, 0, 16, 8)
        w0 = np.abs(x)
        rim = (
            (0.0139 if f else 0.0154)
            - 0.0023 * ((w0 - 0.029) / 0.011) ** 2
            - 0.002 * ((y + 0.001) / 0.006) ** 2
        )
        z += np.maximum(0, rim - z) * lid * smooth(0.004, 0.01, z) * 0.81
        if not f:
            y += 0.00105 * spot(30, 3, 13, 4) - 0.00046 * spot(30, -5, 14, 3)
            z += 0.00087 * spot(28, -7, 14, 4)
    if f:
        # Profile, malar eminence and chin seen from the low running camera.
        z -= 0.0107 * spot(0, -25, 11, 17) + 0.0032 * spot(1, -31, 8, 18)
        z -= 0.0049 * spot(7, -57, 14, 9) + 0.0031 * spot(1, -66, 16, 9)
        z += 0.0009 * spot(10, -43, 7, 4) + 0.0024 * spot(2, -37, 10, 6)
        y -= 0.00186 * spot(3, -36, 14, 12)
        z += 0.0031 * spot(22, -42, 12, 19) + 0.0041 * spot(36, -29, 13, 9)
        z -= 0.0021 * spot(42, -48, 13, 15) + 0.0017 * spot(18, -72, 7, 10)
        x *= 1.0 + 0.054 * spot(32, -65, 20, 23) + 0.031 * spot(59, 10, 14, 28)
        z += 0.0015 * spot(3, -87, 21, 9)
        y -= 0.0018 * spot(16, -96, 24, 12)
        x *= 1.0 + 0.099 * spot(17, -65, 17, 10)
        z += 0.00167 * spot(4, -74, 17, 4) - 0.002 * spot(4, -81, 19, 4)
        y -= 0.00142 * spot(14, -64, 23, 10)
        y += 0.00047 * spot(11, -65, 8, 6) * np.sign(x)
        y += 0.00153 * spot(30, 4, 16, 4) - 0.00124 * spot(30, -5, 15, 3)
        z += 0.00167 * spot(30, 11, 16, 5) + 0.0016 * spot(33, -8, 14, 5)
        z -= 0.00193 * spot(31, -14, 18, 6)
        wt += 0.111 * spot(16, -65, 7, 8) * (0.49 - wt)
        lip -= 0.0012
    if f:
        # Broad anatomical planes. Limit the accumulated local corrections
        # before subdivision with a separate reference cage for the soft tissue.
        rx, ry, rz = rest.T
        side = np.abs(rx)

        def soft(x0, y0, dx, dy):
            return bell((side - x0 * 0.001) / (dx * 0.001)) * bell((ry - y0 * 0.001) / (dy * 0.001))

        mask = smooth(-0.036, 0.007, rz) * smooth(-0.111, -0.087, ry) * smooth(0.086, 0.048, ry)
        orbit = soft(30, 0, 20, 11)
        mouth = soft(4, -62, 23, 12)
        nose = soft(5, -31, 12, 26)
        planar = soft(33, -21, 27, 27)
        anchor = smooth(0.013, 0.029, side) * smooth(-0.082, -0.058, ry) * smooth(0.032, 0.004, ry)
        tx = rx * (0.966 + 0.028 * soft(43, -44, 26, 32) - 0.039 * soft(42, -83, 22, 24))
        tx += 0.00091 * soft(20, -50, 32, 44)
        ty = ry * 1.037 + 0.0009 * soft(39, -5, 14, 7) - 0.00076 * soft(16, -30, 15, 13)
        tz = rz + 0.0032 * soft(37, -27, 24, 21) - 0.0015 * soft(38, -54, 18, 19)
        tz += 0.0014 * soft(27, -10, 15, 8) + 0.0012 * soft(27, 11, 17, 5)
        tz -= 0.0015 * soft(39, -6, 10, 7) + 0.00085 * soft(15, -30, 10, 11)
        tz += 0.0015 * soft(33, -58, 22, 18)
        tz -= 0.0057 * nose + 0.0029 * mouth
        tx += np.sign(rx) * 0.00071 * soft(39, -18, 16, 14)
        zblend = mask * np.clip(
            0.65 + 0.285 * planar + 0.193 * anchor - 0.362 * nose - 0.19 * mouth, 0.135, 0.959
        )
        x += (tx - x) * mask * (0.731 + 0.164 * anchor - 0.074 * mouth)
        y += (ty - y) * mask * (0.63 + 0.159 * anchor - 0.256 * orbit - 0.421 * mouth)
        z += (tz - z) * zblend
        # Lift the lash line over the globe and give the lower lid a
        # very small outward roll. Leave the tear ducts in place.
        y += (0.0017 * soft(30, 3, 13, 4) - 0.00124 * soft(29, -5, 12, 4)) * mask
        z += (0.00099 * soft(30, -6, 13, 3.7) - 0.00056 * soft(30, 7, 14, 4)) * mask
        y += 0.0005 * soft(35, 5, 10, 4) * np.sign(x) * mask
        x *= 1.0 + 0.016 * soft(33, -76, 25, 32) * mask
        z += 0.0008 * soft(30, -63, 24, 21) * mask
        y += 0.0011 * soft(2, -99, 15, 17) * mask
        # A soft convex transition from lower lid to cheek, independent
        # of the edges of the nose, lips and orbital opening.
        spread = (
            mask
            * smooth(0.013, 0.032, side)
            * smooth(-0.055, -0.034, ry)
            * smooth(-0.006, -0.015, ry)
            * smooth(0.061, 0.044, side)
        )
        adj = csr_matrix(
            (
                np.ones(len(e)),
                (
                    inv.reshape(-1, 4)[:, [0, 1, 2, 3]].ravel(),
                    inv.reshape(-1, 4)[:, [3, 0, 1, 2]].ravel(),
                ),
            ),
            shape=(len(p), len(p)),
        )
        adj = adj + adj.T
        weights = np.maximum(1.0, np.ravel(adj.sum(1)))
        for _ in range(3):
            p += 0.347 * spread[:, None] * ((adj @ p) / weights[:, None] - p)
    p = np.c_[p, wt]
    if lod == 0:
        p, q = subdiv(p, q)
    mesh.add(
        p[:, :3],
        q,
        (0.786, 0.486, 0.385)
        if f
        else a([0.603, 0.538, 0.509]) * (0.967 + 0.057 * cos(variant * 1.43)),
        WOMAN if f else FACE,
        wt=p[:, 3],
    )
    # Eye and mouth inserts
    for s in [-1, 1]:
        ex = j["l-eye"][0] * s
        mesh.orb(
            [ex, -0.001 if f else -0.002, 0.0004 if f else 0.0013],
            [0.0148, 0.0138, 0.0137],
            (0.736, 0.719, 0.688),
            EYE,
            32 if not lod else 12,
            18 if not lod else 8,
        )
    mesh.orb(
        [0, lip - 0.009, 0.002],
        [0.0201, 0.0163, 0.005] if kind == "m" else [0.029, 0.023, 0.007],
        (0.021, 0.009, 0.012),
        ORAL,
        20,
        12,
        wt=0.44,
    )
    if not lod or kind in ("b", "m"):
        for i in range(-3, 3):
            x = (i + 0.5) * 0.0064
            mesh.orb(
                (
                    x,
                    lip + (0.0001 if f else 0.001),
                    0.0201 - 17 * x * x if f else 0.0161 - 19 * x * x,
                ),
                (0.00336, 0.00345, 0.0021) if f else (0.00346, 0.00425, 0.0021),
                (0.373, 0.331, 0.291),
                ORAL,
                12,
                7,
            )
            mesh.orb(
                (x, lip + 0.001, 0.011 - 22 * x * x),
                (0.0039, 0.0048, 0.0021),
                (0.154, 0.126, 0.12),
                ORAL,
                12,
                7,
                wt=0.99,
            )
    if f:
        # A flexible dark vestibule behind the lip rims. Each ring is driven
        # by the same mandible weights as the skin. The upper incisors stay fixed.
        theta, r = np.meshgrid(np.arange(48) * 2 * pi / 48, np.linspace(0.02, 1.0, 9))
        opening = r * np.sin(theta)
        width = r * np.cos(theta)
        lining = np.stack(
            [0.018 * width, lip - 0.0004 + 0.0017 * opening, 0.0204 - 0.0096 * width**2], 2
        )
        mesh.add(
            lining, grid(9, 48), (0.013, 0.002, 0.003), ORAL, wt=(0.481 - 0.444 * opening).ravel()
        )
        for s in [-1, 1]:
            mesh.orb(
                (s * 0.074, -0.025, -0.054),
                (0.0054, 0.0071, 0.006),
                (0.378, 0.323, 0.27),
                WHITE,
                13,
                9,
            )
    if kind == "b" or variant == 5:
        for s in [-1, 1]:
            pts = [
                (
                    0.035 + 0.031 * np.sign(cos(t)) * abs(cos(t)) ** 0.82,
                    -0.003 + 0.023 * np.sign(sin(t)) * abs(sin(t)) ** 0.81,
                    0.039 - 0.003 * sin(t) - 0.007 * cos(t),
                )
                for t in np.linspace(0, 2 * pi, 58)
            ]
            pts = np.array(pts) * [s, 1, 1]
            if kind != "b":
                pts = pts * [0.99, 0.916, 1.0]
            mesh.cord(pts, 0.00119, iron, METAL, 8)
            mesh.cord(pts + [0, 0, -0.0019], 0.0007, silver, METAL, 6)
            mesh.cord(
                [
                    (s * 0.064, 0.003, 0.03),
                    (s * 0.071, 0.005, 0.006),
                    (s * 0.073, 0, -0.068),
                    (s * 0.074, -0.019, -0.094),
                ],
                0.0018,
                ink,
                METAL,
                8,
                24,
            )
            # Glare from the studio lamps
            if kind == "b":
                mesh.cord(
                    [
                        (s * 0.011, 0.004, 0.041),
                        (s * 0.025, 0.007, 0.041),
                        (s * 0.043, 0.007, 0.038),
                        (s * 0.058, 0.005, 0.036),
                    ],
                    0.00065,
                    silver,
                    GLINT,
                    6,
                    18,
                )
        mesh.cord(
            [(-0.012, 0.011, 0.039), (0, 0.016, 0.041), (0.012, 0.011, 0.039)],
            0.0016,
            iron,
            METAL,
            8,
            12,
        )
    return mesh
