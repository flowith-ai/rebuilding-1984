from .actors import *
import json


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s) if s > 0.04 else a


def lum(a):
    return cv.cvtColor(np.float32(a), cv.COLOR_RGB2GRAY)


def tile(a):
    return a[:, :, None]


def mix(a, b, k):
    if np.ndim(a) == 3 and np.ndim(k) == 2:
        k = tile(k)
    return a + (b - a) * k


def tint(a, lo=(0.83, 0.91, 1.0), hi=(1.0, 0.99, 0.96), pad=(1, 5, 10)):
    t = tile(a / 255)
    return t * (np.array(lo, "f") + (np.array(hi, "f") - np.array(lo, "f")) * t) * 255 + np.array(
        pad, "f"
    )


def cast(n):
    return 1.0 + ramp(206, 224, n) + ramp(241, 256, n)


# A short virtual track for the reconstruction and the study camera.
def swing(n):
    return 0.36 * np.interp(n, [196, 216, 236, 251, 273], [0.45, 0.85, 1.0, 0.81, 0.5])


def camera(n, s=1.0, w=1440, ks=(4, 3, 2, 1, 0)):
    h = w * 3 // 4
    buf = blank(w, h)
    focus = cast(n)
    kx = s * swing(n)
    for k in ks:
        if (k == 0 and n >= 222) or (k == 1 and n > 250):
            continue
        for v, t, j, no in moving(n, k):
            if v[:, 0].min() > 890 or v[:, 0].max() < -30:
                continue
            if k == 3 and np.max(j) == 16:
                t = t[j[t[:, 0]] != 16]
            px = v.copy()
            # Sheared orthographic camera at telephoto magnification, depth in mm
            # Avoid excess intraocular offset between adjacent actors.
            px[:, 0] -= kx * ((focus - k) * 8.1 + (v[:, 2] - 17) * 0.067)
            px[:, 1] += kx * ((focus - k) * 0.91 + v[:, 2] * 0.0062)
            px[:, 2] -= k * 380.0
            uv = v[:, :2] * [1440 / 864, 1080 / 648]
            draw(buf, px * [w / 864, h / 648, 1], t, no, j + k * 32.0, uv)
    return buf


def relief(n, b):
    # Derive a soft normal correction from the depth estimate. Preserve mesh normals
    # at thin surfaces where the monocular solve crosses the rim or ear.
    h, w = b.shape[:2]
    z = b[:, :, 0]
    j = b[:, :, 4]
    g = (j > 0).astype("f")
    d = cv.resize(depth(n), (w, h), interpolation=cv.INTER_CUBIC)
    dx = cv.Sobel(d, cv.CV_32F, 1, 0, ksize=3, scale=-0.125)
    dy = cv.Sobel(d, cv.CV_32F, 0, 1, ksize=3, scale=0.125)
    detail = ramp(0.004, 0.002, np.abs(dx) + np.abs(dy)) * 0.19
    nx, ny, nz = b[:, :, 1:4].transpose(2, 0, 1)
    x = nx + detail * dx * 168
    y = ny + detail * dy * 168
    z = nz
    return x, y, z, g, d


def wide(a, s):
    h, w = a.shape[:2]
    ds = max(1, round(s / 3.5))
    if ds < 2:
        return blur(a, s)
    return cv.resize(
        blur(cv.resize(a, (w // ds, h // ds), interpolation=cv.INTER_AREA), s / ds),
        (w, h),
        interpolation=cv.INTER_LINEAR,
    )


def sample(n, b, offset):
    h, w = b.shape[:2]
    u, v = b[:, :, 6:8].transpose(2, 0, 1)
    bg = b[:, :, 4] == 0
    # Integrate the film sample footprint across disocclusions. Directional
    # gradients are kept on the cheek, nose, iris and in the curved lenses.
    X = np.arange(w, dtype="f")[None, :] * (1440.0 / w)
    Y = np.arange(h, dtype="f")[:, None] * (1080.0 / h)
    du = np.where(bg, 0.0, u - X)
    dv = np.where(bg, 0.0, v - Y)
    ob = (b[:, :, 4] // 32 + 1) * (~bg)
    br = (cv.dilate(ob, np.ones((5, 5), "u1")) != cv.erode(ob, np.ones((5, 5), "u1"))).astype("f")
    dd = wide(br, 18)
    # Keep UV footprints compact where moving polygons uncover a strip of wall.
    soft = ramp(0.0002, 0.019, dd)
    mapx = X + mix(du, wide(du, 18.0), soft)
    mapy = Y + mix(dv, wide(dv, 16.0), soft)
    mapx = X + (mapx - X) * ramp(0, 90, np.minimum(X, 1440 - X))
    mapy = Y + (mapy - Y) * ramp(0, 50, np.minimum(Y, 1080 - Y))
    return cv.remap(
        img(n), np.float32(mapx), np.float32(mapy), cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101
    )


def render(n, w=1440):
    b = camera(n, 1.0, w=w)
    h = w * 3 // 4
    x, y, z, g, d = relief(n, b)
    j = b[:, :, 4]
    k = j // 32
    tag = j % 32
    # Round off the junction of neck and cranium by convolving
    # diffuse normals around the contact line, leaving eyes and mouth sharp.
    throat = (tag == 23).astype("f")
    exposed = wide(throat, 29)
    blend = ramp(0.003, 0.25, exposed) * ramp(0.997, 0.73, exposed)
    bend = np.maximum(ramp(0, 0.25, exposed), blend)
    x = mix(x, wide(x, 19.0), bend)
    y = mix(y, wide(y, 22.0), bend)
    z = mix(z, wide(z, 19.0), bend)
    occ = wide(blend, 18.0)
    # The UV map moves with the animated surface, including the two independent rims.
    a = sample(n, b, -12.0 * swing(n)).astype("f")
    from .transfer import stabilize

    a = np.clip(stabilize(n, a, b), 0.0, 255.0)
    L = lum(a)
    # Soft fill and a cool side light, plus a small warm reflection at grazing angles.
    key = sat(0.72 * x - 0.11 * y + 0.55 * z + 0.12)
    high = sat(0.68 * x + 0.49 * y + 0.31 * z + 0.08)
    rim = sat(0.94 * x + 0.18 * y - 0.38 * z + 0.15)
    V = ramp(0.21, 0.96, z)
    catch = sat(0.32 * x + 0.35 * y + 0.865 * z) ** 26
    mid = blur(L, 1.4)
    # Film grain is reduced in the tech image. Local contrast retains iris and pores.
    log = 277.0 * ((L + 5.0) / 254.0) ** 0.527 - 32.0
    base = blur(log, 1.53)
    detail = log - base
    lower = blur(base, 6.7)
    mapped = base + 0.38 * detail + 0.24 * (base - lower)
    # Screen-space approximation to broad diffuse bounce from the lower reflector
    clay = 23.0 + 109 * key + 42 * high + 26 * rim + 16 * V + 14 * catch
    clay = blur(clay, 1.76)
    # Reduce shadow transfer over the convex lens, deepen the recess behind the lids
    hair = tag == 9
    skin = 0.495 * clay + 0.784 * mapped - 14.0
    skin += np.minimum(8.0, 0.05 * (mapped - 85.0))
    skin = mix(skin, 16.0 + 0.80 * mapped + 0.17 * clay, ramp(84.0, 10.0, lower) * 0.66)
    skin -= occ * 13.0 + wide(throat, 27) * 19.0
    eye = (tag == 5) | (tag == 19)
    cornea = blur((tag == 5).astype("f"), 1.1)
    irisLight = ramp(11.0, 67.0, mid)
    glaze = cornea * catch * irisLight
    skin = mix(skin, mapped * 1.016 + 7.0 + glaze * 11.0, blur(eye.astype("f"), 4.8) * 0.76)
    light = blur(ramp(5.0, 47.0, mid), 2.85)
    skin = mix(
        skin,
        21.0 + 0.83 * mapped + (43 * high + 34 * rim) * light,
        blur(hair.astype("f"), 0.98) * 0.79,
    )
    skin = mix(skin, 13.0 + 1.01 * mapped, (1.0 - light) * 0.44)
    skin = mix(skin, 26.0 + 0.39 * mapped + 0.085 * clay, 1.0 - blur(g, 6.7))
    # Keep the model silhouette where it overlaps empty set, and cut bright film bleed.
    bleed = ramp(174, 238, lower) * g
    skin = mix(skin, 0.86 * clay + 33.0, bleed * 0.87)
    skin -= 22.0 * (1.0 - blur(g, 6.7))
    # A small key-to-fill shift moves diffuse shading across both faces together.
    skin = mix(skin, wide(skin, 4.4), ramp(0.0, 0.35, blend) * 0.15)
    skin = mix(skin, lower * 0.92 + 14.0, 0.17)
    skin = 231.0 * np.tanh(np.maximum(0.0, skin) / 247.0) + skin * 0.152
    skin = mix(skin, lower * 0.81 + 5.0, ramp(158.0, 230.0, lower) * g * 0.43)
    focus = cast(n)
    sharp = sat(1.11 - np.abs(focus - k) * 1.09) * g
    # Keep the light in the eye socket continuous across the sclera and lens.
    eyes = wide((tag == 5).astype("f"), 19.0)
    socket = ramp(0.008, 0.21, eyes)
    skin = mix(skin, 9.0 + 0.92 * mapped + glaze * 5.0, socket * (0.32 + 0.49 * (1.0 - light)))
    tech = tint(skin)
    tech = mix(blur(tech, 5.6), tech, blur(sharp, 7.6))
    # In this shot the original light travels from stage right. Lift its bounce
    # along the new cheek and let the backdrop retain the optical blue tint.
    tone = np.array([0.997, 1.0, 1.004], "f")
    newlight = 0.786 + 0.227 * key + 0.125 * high + 0.049 * V
    newlight = blur(newlight, 3.2)
    g0 = g
    g = wide(g, 9.2)
    tonal = (L / 255.0) ** 0.53
    shadow = (0.39 + 0.07 * tonal) * light
    film = a * tone * tile(1.0 + (newlight - 1.0) * g * shadow) + tile(
        g
        * (
            (5.45 * key + 3.7 * high + 4.4 * rim + 3.15 * catch - 3.3)
            * (0.29 + 0.40 * tonal)
            * light
        )
    )
    film += tile((L - mid) * 0.032 + 0.63 * high**3 * light + glaze * 3.8)
    film = mix(film, blur(film, 1.84), 0.21 * wide(1.0 - sharp, 8.7))
    g = g0
    film = mix(film, blur(film, 2.53), blur(1.0 - g, 3.7) * 0.39)
    film += tile(blur(sat((lum(film) - 145.0) / 70.0), 10.0) * 1.23)
    # Light is evaluated on the two independent convex surfaces.
    if n >= 214:
        from .lens import optics

        glint = optics(n, b) * (0.024 + 0.976 * light)
        tech += tile(glint) * np.array([0.82, 1.0, 1.16], "f")
        film += tile(glint) * np.array([0.135, 0.17, 0.215], "f")
    # Edge distances are barycentric and use the original quad topology.
    edge = b[:, :, 5]
    wire = (14.0 + 0.115 * clay + edge * (45 + 98 * sat(z))) * g
    wire = tint(wire, lo=(0.47, 0.75, 0.96), hi=(0.91, 0.98, 1.0), pad=(3, 9, 18))
    wire = mix(blur(wire, 1.9), wire, 0.42 + 0.58 * sharp)
    assert np.isfinite(film).all() and np.isfinite(tech).all(), n
    return rgb(film), rgb(tech), rgb(wire), b
