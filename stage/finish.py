from balance import balance
from stock import bath
from film import *
from pool import develop
from optics import relight, printfilm
import json, os, argparse

h, w = 1440, 1920


def logo_layer():
    # Cubic contours fitted to the original six-band end mark. Coordinates in an optically centred 360x410 field.
    fruit = [
        (315, 145),
        (286, 109, 253, 123, 228, 131),
        (211, 137, 200, 139, 181, 131),
        (143, 114, 124, 108, 93, 124),
        (60, 142, 39, 178, 40, 223),
        (40, 267, 61, 321, 87, 351),
        (102, 370, 113, 382, 139, 374),
        (156, 369, 167, 363, 183, 363),
        (205, 363, 231, 385, 257, 374),
        (282, 367, 311, 325, 324, 287),
        (272, 258, 275, 181, 315, 145),
    ]
    leaf = [(193, 122), (193, 86, 211, 54, 255, 37), (251, 70, 237, 102, 193, 122)]

    def trace(p):
        path = []
        a = np.float32(p[0])
        for seg in p[1:]:
            b, c, d = np.float32(seg).reshape(3, 2)
            for t in np.linspace(0, 1, 80, endpoint=False):
                path.append(
                    (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * d
                )
            a = d
        return np.float32(path)

    def svg_path(p):
        return "M%d %d " % p[0] + " ".join("C%d %d %d %d %d %d" % k for k in p[1:]) + "Z"

    shape = " ".join(svg_path(d) for d in (fruit, leaf))
    S = 4
    m = np.zeros((410 * S, 360 * S), np.uint8)
    cv.fillPoly(
        m, [np.int32(trace(seg) * S + 0.5) for seg in (fruit, leaf)], 255, lineType=cv.LINE_AA
    )
    colors = [
        (119, 147, 33),
        (229, 164, 26),
        (205, 84, 15),
        (158, 24, 16),
        (123, 35, 106),
        (24, 71, 139),
    ]
    levels = [0, 155, 201, 249, 297, 347, 410]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 410"><defs><clipPath id="contour"><path d="'
        + shape
        + '"/></clipPath></defs><g clip-path="url(#contour)">'
    )
    col = np.zeros((*m.shape, 3), np.float32)
    for i, color in enumerate(colors):
        a, b = levels[i], levels[i + 1]
        col[a * S : b * S] = color
        svg += '<rect y="%d" width="360" height="%d" fill="#%02x%02x%02x"/>' % (a, b - a, *color)
    # The highlight and shadow are derived from a bevel normal, independent of the six inks.
    blur = cv.GaussianBlur(m, (0, 0), 6.2 * S).astype(np.float32) / 255.0
    dx = cv.Sobel(blur, cv.CV_32F, 1, 0, ksize=3) * S
    dy = cv.Sobel(blur, cv.CV_32F, 0, 1, ksize=3) * S
    edge = (0.84 * dx + 0.6 * dy)[:, :, None]
    y, x = np.mgrid[: 410 * S, : 360 * S].astype(np.float32) / S
    gain = (
        0.97
        - 0.067 * (x / 360.0)
        + 0.038 * np.exp(-((x - 115) ** 2 + (y - 165) ** 2) / (172 * 172))
    )
    col = col * gain[:, :, None] * (0.99 + 0.61 * edge) + np.maximum(edge, 0) * 70
    col *= m[:, :, None] / 255.0
    col = cv.resize(col, (480, 547), interpolation=cv.INTER_AREA)
    glow = cv.GaussianBlur(col, (0, 0), 5.0)
    col = cv.GaussianBlur(col, (0, 0), 1.14) * 0.956 + glow * 0.07
    c = np.zeros((h, w, 3), np.uint8)
    y, x = round(278 * 4 / 3), round((772 - 240) * 4 / 3)
    c[y : y + col.shape[0], x : x + col.shape[1]] = np.uint8(np.clip(col, 0, 255))
    return c


roll = PchipInterpolator(
    [1227, 1239, 1257, 1300, 1345, 1355, 1361, 1368], [841, 763, 649.8, 375.7, 87.6, 27.6, 7.7, 0.0]
)


@lru_cache(None)
def textmask(W):
    mat = np.zeros((1080, 1440), np.uint8)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 372)
    for i, (label, L, H) in enumerate(
        [
            ("On January 24th,", 631, 100),
            ("Apple Computer will introduce", 1120, 104),
            ("Macintosh.", 402, 79),
            ("And you’ll see why 1984", 868, 103),
            ("won’t be like “1984.”", 696, 92),
        ]
    ):
        plate = Image.new("L", (5200, 600))
        dr = ImageDraw.Draw(plate)
        dr.text((1, 2), label, font=font, anchor="lt", fill=255, stroke_width=2)
        typ = cv.resize(
            np.asarray(plate.crop(plate.getbbox())), (L, H), interpolation=cv.INTER_AREA
        )
        x = [694, 701, 694, 701, 709][i] - L // 2
        y = [236, 364, 496, 622, 754][i]
        mat[y : y + H, x : x + L] = typ
    mat = cv.GaussianBlur(mat, (0, 0), 0.786)
    return cv.resize(mat, (W, W * 3 // 4), interpolation=cv.INTER_AREA)


@lru_cache(None)
def mark(W):
    return cv.cvtColor(
        cv.resize(logo_layer(), (W, W * 3 // 4), interpolation=cv.INTER_AREA), cv.COLOR_RGB2RGBA
    )


def title(im, n, clay=False):
    H, W, _ = im.shape
    ty = float(roll(min(1368, n))) * W / 1440.0
    mask = cv.warpAffine(
        textmask(W), np.float32([[1, 0, 0], [0, 1, ty]]), (W, H), flags=cv.INTER_LINEAR
    )
    if clay:
        return np.stack([mask, mask, mask, np.full_like(mask, 255)], axis=2)
    fg = cv.LUT(mask, np.arange(256, dtype="uint8")[:, None])
    im = cv.multiply(im, cv.cvtColor(255 - fg, cv.COLOR_GRAY2RGBA), scale=1.0 / 255.0)
    ink = np.array([14, 17, 19], np.float32)
    for j in range(3):
        im[:, :, j] = cv.add(im[:, :, j], cv.convertScaleAbs(fg, alpha=float(ink[j]) / 255))
    return im


@lru_cache(None)
def grade(shot):
    tab = json.loads(Path("timing.json").read_text())
    if str(shot) not in tab:
        return None
    lines = tab[str(shot)]
    x = np.arange(256)
    tracings = [
        cv.GaussianBlur(
            np.interp(x, k, y)[:, None], (1, 13), 0, 2.52, borderType=cv.BORDER_REPLICATE
        ).ravel()
        for k, y in lines
    ]
    return np.uint8(np.clip(np.stack([*tracings, x], axis=-1)[None, :, :] + 0.5, 0, 255))


# Position and width of the patch of blown-out glass, behind the passing figures.
def frosted(n, win, gloss, skin, x, y):
    k = (
        196,
        204,
        210,
        214,
        216,
        219,
        222,
        227,
        231,
        235,
        238,
        242,
        245,
        248,
        251,
        257,
        262,
        267,
        273,
    )
    left = (
        0.732,
        0.748,
        0.762,
        0.39,
        0.427,
        0.516,
        0.589,
        0.675,
        0.66,
        0.626,
        0.619,
        0.724,
        0.419,
        0.517,
        0.55,
        0.567,
        0.574,
        0.578,
        0.674,
    )
    right = (
        0.808,
        0.858,
        0.877,
        0.49,
        0.562,
        0.664,
        0.744,
        0.82,
        0.833,
        0.798,
        0.765,
        0.833,
        0.544,
        0.59,
        0.665,
        0.65,
        0.613,
        0.634,
        0.751,
    )
    L = float(PchipInterpolator(k, left)(n))
    R = float(PchipInterpolator(k, right)(n))
    passing = smooth(211.0, 216.0, n) * smooth(244.0, 240.0, n)
    late = smooth(241.0, 251.0, n)
    xx = x - (0.36 - y) * (0.032 + 0.046 * passing - 0.019 * late)
    A = smooth(L - 0.11, L + 0.03, xx) * smooth(R + 0.121, R - 0.015, xx)
    B = smooth(0.836, 0.895, xx) * smooth(209.0, 217.0, n) * smooth(199.0, 204.0, n)
    C = smooth(0.866, 0.926, xx) * smooth(250.0, 243.0, n) * smooth(241.0, 245.0, n)
    gate = np.maximum(A, np.maximum(B, C))
    bias = bell((x - 0.721) / 0.193)
    fall = smooth(0.278, 0.663, x)
    bounce = gloss * (0.294 + 0.706 * fall)
    lift = np.float32([0.885, 0.929, 1.0]) * bounce[:, :, None] * 84.0
    lift += win[:, :, None] * (np.float32([42, 53, 69]) * gate[:, :, None] + np.float32([3, 4, 6]))
    lift += np.float32([13, 4, 0]) * (late * smooth(0.53, 0.956, x) * (1 - win))[:, :, None]
    gain = (1.0 - win) * (1.0 - 0.063 * skin - 0.186 * bias - 0.024 * late) + win * (
        0.71 - 0.038 * fall + 0.26 * gate
    )
    return gain, lift


def beauty(f, n, samples=3):
    H, W = f.h, f.w
    if n < 18 or n >= 1519:
        im = np.zeros((H, W, 4), "uint8")
        im[:, :, 3] = 255
        return im
    if n >= 1445:
        return mark(W)
    if 1423 <= n < 1445:
        if not hasattr(f, "last"):
            f.last = beauty(f, 1422, samples)
        a1 = float(smooth(1423.0, 1444.0, n))
        return cv.addWeighted(f.last, 1 - a1, mark(W), a1, 0)
    i = tc(n)
    if n < 105:
        if not Path(f"atrium/shot_{n:04}.png").is_file():
            return crane(f, n, 0) if n < 91 else take(f, n, 0)
        img = cv.cvtColor(
            cv.resize(cv.imread(f"atrium/shot_{n:04}.png"), (W, H), interpolation=cv.INTER_CUBIC),
            cv.COLOR_BGR2RGBA,
        )
        halo = cv.GaussianBlur(cv.resize(img, (W // 6, H // 6)), (0, 0), 4.7)
        img = cv.addWeighted(img, 1.01, cv.resize(halo, (W, H)), 0.147, 0.5)
        if n < 36:
            img = cv.convertScaleAbs(
                img, alpha=0.67 * (n - 17) / 18 + 0.33 * float(smooth(17, 35, n))
            )
            img[:, :, 3] = 255
        img = printfilm(relight(img, 0, n), 0)
        if n < 78:
            return cv.GaussianBlur(img, (0, 0), 2.261 * W / 1440.0)
        i = 1
    k = samples if i in (2, 3, 4, 5, 6, 7, 9, 13, 14, 16, 17, 18, 20, 22) else 1
    if i in (16, 18, 20) and k > 1:
        k += 2
    if k == 1:
        out = take(f, n)
    else:
        sh = 0.46 if i in (4, 6, 16, 17, 18, 20, 22) else 0.343
        accum = np.zeros((H, W, 4), "uint16")
        for sub in ((np.arange(k) + 0.5) / k - 0.5) * sh:
            q = max(cuts[tc(n)], min(cuts[tc(n) + 1] - 0.001, n + sub))
            accum += take(f, q)
        out = cv.convertScaleAbs(accum, alpha=1.0 / k)
    lut = grade(i)
    if lut is not None:
        out = cv.LUT(out, lut)
    out = relight(out, i, n)
    # Optical diffusion softens high-frequency CG facets. The title is set after this pass.
    sigma = (1.941 if i in (3, 4, 6, 11, 14, 15, 16, 17, 18, 19, 20, 22) else 1.531) * W / 1440
    if i in (2, 7, 10, 12):
        sigma = 1.754 * W / 1440
    if i in (1, 5, 6):
        sigma = 1.415 * W / 1440
    if i == 25:
        sigma = 2.17 * W / 1440
    if i in (2, 3, 7, 9, 10, 12, 16, 18, 20, 25):
        sigma *= 0.819
    if i in (23, 24):
        sigma = 3.32 * W / 1440
    if i in (1, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22):
        sigma *= 1.158
    if i in (1, 5, 6, 10, 12, 25):
        sigma *= 1.067
    if i in (2, 7, 9, 16, 18, 20):
        sigma *= 0.974
    if i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25):
        haze = cv.GaussianBlur(
            cv.resize(out, (W // 6, H // 6), interpolation=cv.INTER_AREA), (0, 0), 3.67
        )
        a = (
            0.089
            if i in (2, 3, 7, 9, 10, 12, 13, 16, 18, 20)
            else 0.128
            if i in (1, 4, 5, 6, 8, 11, 14, 15, 19, 22, 23, 24, 25)
            else 0.063
        )
        out = cv.addWeighted(out, 1.0 - a, cv.resize(haze, (W, H)), a, 0.0)
    out = printfilm(cv.GaussianBlur(out, (0, 0), sigma), i)
    if i in (2, 3, 7, 9, 10, 12, 16, 18, 20, 25):
        # Scan grain and a short-radius negative unsharp mask. Apply after lens diffusion.
        amount = {
            2: 0.421,
            3: 0.318,
            7: 0.448,
            9: 0.281,
            10: 0.237,
            12: 0.233,
            16: 0.228,
            18: 0.232,
            20: 0.243,
            25: 0.163,
        }[i]
        soft = cv.GaussianBlur(out, (0, 0), 3.06 * W / 1440.0)
        out = cv.addWeighted(out, 1.0 + amount, soft, -amount, 0.0)
        # The original film gate already adds seeded grain in the Metal resolve pass.
    if i in (2, 3, 7, 9, 10, 12, 16, 18, 19, 20, 25):
        from printer import finishlight

        out = finishlight(out, i, n)
    if n < 105:
        u = 0.476 * (n - 77) / 28 + 0.524 * float(smooth(77, 105, n))
        out = cv.addWeighted(img, 1 - u, out, u, 0)
    if i in (1, 5, 6, 10, 12, 25):
        if i == 25:
            out = cv.convertScaleAbs(out, alpha=1.207, beta=-26)
        strength = 0.32 if i == 25 else 0.276
        glow = cv.GaussianBlur(out, (0, 0), 0.0087 * W)
        out = cv.addWeighted(out, 1.0 + strength, glow, -strength, 0.0)
    if i in (1, 3, 5, 6, 10, 12, 25, 2, 7, 9, 16, 18, 20):
        out = develop(out, i, n)
    if i in (2, 7, 9, 16, 18, 20):
        # Very fine density fluctuations and lens halation near the window light.
        gain = 0.043 if i == 9 else 0.048 if i in (2, 7) else 0.031
        halo = cv.resize(
            cv.GaussianBlur(
                cv.resize(out, (W // 8, H // 8), interpolation=cv.INTER_AREA), (0, 0), 2.66
            ),
            (W, H),
        )
        out = cv.addWeighted(out, 1.0 - gain, halo, gain, 0.0)
        tiny = np.empty((H * 3 // 5, W * 3 // 5), "uint8")
        cv.setRNGSeed(129073 + n)
        cv.randn(tiny, 128.0, 1.32 if i in (2, 7) else 1.23)
        grain = cv.cvtColor(cv.resize(tiny, (W, H)), cv.COLOR_GRAY2RGBA)
        out = cv.addWeighted(out, 1.0, grain, 0.862, -110.34)
        out[:, :, 3] = 255
    if i in (1, 2, 3, 5, 6, 7, 9, 10, 12, 16, 18, 20, 25):
        out = balance(bath(out, i), i, n)
    if i == 3:
        # Resolve three light groups from the depth-tested geometric matte.
        # A frosted window stays behind the crossing heads even under bloom.
        groups = take(f, n, 7)
        w0, h0 = W // 4, H // 4
        small = cv.resize(groups[:, :, :3], (w0, h0), interpolation=cv.INTER_AREA)
        win, gloss, skin = cv.split(cv.GaussianBlur(small, (0, 0), 1.32).astype("f") / 255.0)
        y, x = np.mgrid[:h0, :w0].astype("f")
        x /= w0
        y /= h0
        gain, lift = frosted(n, win, gloss, skin, x, y)
        gain = cv.resize(gain, (W, H))[:, :, None]
        rgb = cv.resize(np.float32(lift), (W, H))
        # A small amount of dye-cloud grain in the negative.
        micro = np.empty((H // 2, W // 2), "f")
        cv.setRNGSeed(4309 + n)
        cv.randn(micro, 0.0, 1.28)
        rgb += cv.resize(micro, (W, H))[:, :, None]
        out[:, :, :3] = np.clip(out[:, :, :3] * gain + rgb + 0.5, 0, 255).astype("uint8")
    if n >= 1230:
        out = title(out, n)
    if n == 1422:
        f.last = out
    return out


def encode(dest, W, H, audio=None, crf=15):
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        "25",
        "-i",
        "-",
    ]
    if audio:
        args += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    args += [
        "-vf",
        "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "9",
        "-crf",
        str(crf),
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-x264-params",
        "keyint=75:min-keyint=1:aq-mode=3:aq-strength=0.78:deblock=-1,-1",
        "-movflags",
        "+faststart",
        "-map_metadata",
        "-1",
        "-y",
        str(dest),
    ]
    return sp.Popen(args, stdin=sp.PIPE)


def rollfilm(args):
    f = Film(args.width, args.ss)
    st = time.monotonic()
    if not args.frames:
        pipe = encode(args.dest, f.w, f.h, args.audio)
    for n in args.frames or range(1527):
        im = beauty(f, n, args.samples)
        if args.frames:
            Path("ref").mkdir(exist_ok=True)
            cv.imwrite(f"ref/grade_{n}.jpg", cv.cvtColor(im, cv.COLOR_RGBA2BGR), [1, 96])
        else:
            pipe.stdin.write(im)
        if n % 40 == 0 or args.frames or n in cuts:
            print(n, round(time.monotonic() - st, 3), flush=True)
    if not args.frames:
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Encoding failed")
    print("Complete", round(time.monotonic() - st, 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--frames", type=int, nargs="+")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--audio", type=Path)
    ap.add_argument("--dest", type=Path, default=Path("1984-CG.mp4"))
    rollfilm(ap.parse_args())
