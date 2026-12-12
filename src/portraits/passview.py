from .studio import *
from time import perf_counter

H = np.load(CAST / "views.npy")[:, 0].astype(int)


def develop(n, keep=False):
    f, t, w, b = render(n)
    h, width = t.shape[:2]
    k = b[:, :, 4] // 32
    mat = b[:, :, 4] % 32
    # Trace the actual quad edges in the shadows of the moving heads.
    X, Y = np.meshgrid(np.arange(width, dtype="f") / width, np.arange(h, dtype="f") / h)
    edge = b[:, :, 5]
    no = b[:, :, 1:4]
    nz = no[:, :, 2]
    tech = t.astype("f")
    luma = lum(tech)
    # Keep the photographed iris and catchlights clear of mesh lines.
    oc = (mat > 0).astype("f")
    focus = cast(n)
    gaze = np.zeros_like(luma)
    sweep = 0
    for kk in [2, 3]:
        ax, ay = track(kk)[n - 196, :2] / [864.0, 648.0]
        yy = ay + (-0.174 if kk == 2 else 0.034)
        band = (X - ax) * 864
        center = np.exp(-((band / 183.0) ** 4) - ((Y - yy) / 0.138) ** 4)
        # Preserve the lip seam and highlight in each iris.
        mouth = ay + (0.129 if kk == 2 else 0.298)
        lips = np.exp(-((band / 83.0) ** 4) - ((Y - mouth) / 0.057) ** 2)
        gaze += np.maximum(center, lips * 0.83) * (k == kk)
        xx = ax - 0.32 + 0.47 * ramp(211 if kk == 2 else 239, 240 if kk == 2 else 270, n)
        sweep += np.exp(-(((X - xx - 0.081 * (Y - 0.5)) / 0.148) ** 2)) * (k == kk)
    # An edge-only pass from the same depth-tested geometry. Select the
    # forehead/temple and the jaw corner, clear the projecting pupils.
    fade = ramp(186, 61, luma)
    outer = sat(0.19 + 0.86 * fade)
    strong = (0.48 * outer + 0.89 * sweep) * ramp(0.21, 0.76, nz)
    strong *= ramp(1.3, 0.29, np.abs(k - focus)) * 0.97 + 0.12
    strong *= ramp(0.07, 0.81, 1.0 - gaze) * oc
    strong *= (1.0 - 0.74 * (mat == 5)) * (1.0 - 0.57 * (mat == 23))
    strong *= 1.0 - 0.43 * (mat == 19)
    strong *= 1.0 - 0.70 * ramp(0.006, 0.12, wide((mat == 5).astype("f"), 22.0))
    strong *= 1.0 - 0.85 * blur((mat == 9).astype("f"), 4.6)
    strong *= 1.0 - 0.33 * ramp(0.68, 0.88, Y)
    strong *= 1.0 - ramp(0.90, 1.0, Y)
    # Barycentric anti-aliasing in the large pass
    grid = blur(edge * strong, 0.51)
    tech += tile(grid) * np.array([25, 70, 96], "f")
    tech += tile(wide(grid, 3.1)) * np.array([6.0, 13.0, 16.0], "f")
    tech = mix(tech, np.array([7.0, 26.0, 47.0], "f"), (1.0 - edge) * strong * 0.135)
    tech += tile((luma - blur(luma, 2.05)) * 0.29)
    # Use the true moving mesh for the untextured pass at the head of the shot.
    wire = w.astype("f")
    wire = wire * 1.18 + tile(sat((luma - 10.0) / 157.0)) * np.array([3.0, 12.0, 18.0], "f") * tile(
        oc
    )
    if n <= 202:
        tech = wire
        meta = [["WIREFRAME"], [], True]
    elif n < 224:
        u = float(ramp(202, 224, n))
        tech = mix(wire, tech, ramp(u + 0.005, u - 0.005, X))
        meta = [["TEXTURED MESH", "WIREFRAME"], [u], False]
    else:
        meta = [["TEXTURED MESH"], [], False]
    tech = rgb(tech)
    plate = cv.resize(tech, (1080, 810), interpolation=cv.INTER_AREA)
    cut = (810 - H[n]) // 2
    plate = plate[cut : cut + H[n]]
    return f, plate, meta
