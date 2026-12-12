"""A 9:16 comparison with a moving 4:3 window and shot-specific callouts."""

import json
from functools import lru_cache
from .look import rgb, look
from itertools import pairwise
import numpy as np
import cv2 as cv
from PIL import Image, ImageDraw, ImageFont
from .paths import ROOT, CAST

HEIGHT = np.load(CAST / "views.npy")[:, 0]
BOX = np.load(CAST / "inset.npy")
ANCHORS = json.loads((ROOT / "examples/anchors.json").read_text())
ACCENT = rgb("accent")
INK = (239, 243, 246)
MUTED = (173, 186, 200)
PAPER = rgb("paper")


@lru_cache(maxsize=24)
def font(size, mono=False):
    face = "SFNSMono" if mono else "SFNS"
    fallback = "DejaVuSansMono" if mono else "DejaVuSans"
    for name in [f"/System/Library/Fonts/{face}.ttf", f"{fallback}.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=1)
def logo():
    with Image.open(ROOT / "docs/media/flowith.png") as im:
        return im.convert("RGBA").resize((56, 40), Image.Resampling.LANCZOS)


def note(canvas, n, top):
    if str(n) not in ANCHORS:
        return
    a, b, side, (u, v), title, detail = ANCHORS[str(n)]
    opacity = int(255 * min(1, (n - a + 1) / 4, (b - n + 1) / 4))
    p = Image.new("RGBA", canvas.size)
    d = ImageDraw.Draw(p)
    x, y = round(u), top + round(v)
    left = 36 if side == -1 else 774
    by = max(top + 92, min(1808, y + (-110 if v > 300 else 115)))
    elbow = left + (270 if side < 0 else 0)
    d.line(
        [(x, y), (round((x + elbow) / 2), by + 38), (elbow, by + 38)],
        fill=(*ACCENT, opacity),
        width=2,
    )
    d.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(*ACCENT, opacity), width=2)
    d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(*INK, opacity))
    d.rounded_rectangle(
        [left, by, left + 270, by + 82], radius=6, fill=(5, 10, 16, int(opacity * 0.89))
    )
    d.text((left + 16, by + 25), detail, anchor="lm", font=font(17, True), fill=(*ACCENT, opacity))
    d.text((left + 16, by + 55), title, anchor="lm", font=font(28), fill=(*INK, opacity))
    canvas.paste(p, mask=p)


def vertical(n, original, film, tech, meta, shots):
    index, s = next((i, s) for i, s in enumerate(shots, 1) if s["start"] <= n < s["end"])
    height = int(HEIGHT[n])
    top = 1920 - height
    canvas = Image.new("RGB", (1080, 1920), PAPER)

    def insert(im, w, h, x, y):
        canvas.paste(Image.fromarray(cv.resize(im, (w, h), interpolation=cv.INTER_AREA)), (x, y))

    insert(original, 1080, 810, 0, 108)
    if tech.shape[1] != 1080:
        tech = cv.resize(tech, (1080, 810), interpolation=cv.INTER_AREA)
    start = (len(tech) - height) // 2
    canvas.paste(Image.fromarray(tech[start : start + height]), (0, top))
    d = ImageDraw.Draw(canvas, "RGBA")

    def text(x, y, t, size, c=INK, mono=False, anchor="lm"):
        d.text((x, y), t, font=font(size, mono), fill=c, anchor=anchor)

    brand = logo()
    canvas.paste(brand, (39, 34), mask=brand)
    text(114, 54, "flowith.io", 33)
    text(540, 54, "REBUILDING 1984", 26, MUTED, True, "mm")
    text(1040, 54, look["credit"], 29, INK, False, "rm")
    d.rounded_rectangle((32, 138, 385, 184), radius=5, fill=(5, 9, 15, 188))
    text(48, 161, f"ORIGINAL    {n // 1500:02}:{n // 25 % 60:02}:{n % 25:02}", 22, INK, True)
    cy = (top + 918) // 2
    text(43, cy - 80, f"{index:02}  /  {s['topic'].upper()}", 23, ACCENT, True)
    text(41, cy - 27, s["title"], 57)
    for j, line in enumerate(s["caption"]):
        text(43, cy + 32 + 38 * j, line, 30, MUTED)
    x, y, w, h = map(round, BOX[n].tolist())
    for offset in range(20, 1, -2):
        d.rounded_rectangle(
            (x - offset, y - 47 - offset, x + w + offset, y + h + offset),
            radius=offset + 5,
            fill=(0, 0, 0, 15),
        )
    d.rounded_rectangle((x - 2, y - 49, x + w + 1, y + h + 1), radius=5, fill=(222, 226, 228))
    text(x + w // 2, y - 24, "Reconstruction", 25, (21, 27, 33), False, "mm")
    for side in [-1, 1]:
        for j in range(5):
            a = x + w // 2 + (w // 2 - 13) * side
            d.line(
                (a, y - 35 + j * 5, x + w // 2 + 108 * side, y - 35 + j * 5),
                fill=(100, 109, 115),
                width=1,
            )
    insert(film, w, h, x, y)
    labels, cuts, _ = meta
    rail = [0, *cuts, 1.0]
    for title, (lo, hi) in zip(labels, pairwise(rail)):
        tw = round(font(22, True).getlength(title)) + 34
        if (hi - lo) * 1080 < tw + 50:
            continue
        xx = 32 if not lo else 1048 - tw
        d.rounded_rectangle((xx, top + 26, xx + tw, top + 72), radius=4, fill=(5, 10, 17, 211))
        text(xx + 17, top + 48, title, 22, ACCENT, True)
    for cut in cuts:
        xx = round(cut * 1080)
        d.line((xx, top, xx, 1920), fill=(207, 245, 255, 210), width=2)
    note(canvas, n, top)
    d.rectangle((0, 1916, round((n + 1) * 1080 / 1527), 1919), fill=ACCENT)
    return np.asarray(canvas)
