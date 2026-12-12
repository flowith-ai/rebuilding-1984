"""Build a looping cover from three native render passes. Run from the repository root on a Mac."""

from pathlib import Path
import argparse
import sys
import os
from functools import lru_cache
import math
from PIL import Image, ImageFont, ImageDraw
import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/media"
FONT = Path("/System/Library/Fonts")
STAGE = ROOT / "stage"
SEQUENCES = [
    ("The runner", range(415, 428)),
    ("The tunnel", range(125, 165, 2)),
    ("The aisle", range(529, 575, 2)),
    ("The assembly", range(589, 627, 2)),
    ("The turn", range(972, 1010, 2)),
    ("The release", range(1060, 1112, 2)),
]
W, H = 1088, 504
SPLIT = W - H * 4 // 3
INK = (239, 242, 245)
DUST = (160, 176, 191)
ICE = (163, 218, 236)
BG = (10, 14, 20)


@lru_cache(None)
def face(size, name="SFNSMono.ttf"):
    f = ImageFont.truetype(str(FONT / name), size)
    if name == "SFNS.ttf":
        f.set_variation_by_axes([102, 25, 500, 530 if size > 30 else 410])
    if name == "NewYork.ttf":
        f.set_variation_by_axes([96, 515, 0])
    return f


def render(cache):
    sys.path.insert(0, str(STAGE))
    os.chdir(STAGE)
    from live import Film, preview
    from finish import beauty

    f = Film(1200, 1)
    cache.mkdir(exist_ok=True, parents=True)
    for _, frames in SEQUENCES:
        for n in frames:
            for mode in range(3):
                im = preview(f, n, mode, 0.0) if mode else beauty(f, n, 1)
                cv.imwrite(str(cache / f"{n}-{mode}.jpg"), im[:, :, 2::-1], [1, 96])


def label(d, x, y, t, font, fill=INK, spacing=0):
    for ch in t:
        d.text((round(x), y), ch, font=font, anchor="ls", fill=fill)
        x += font.getlength(ch) + spacing


def cover(cache, i, j, n):
    im = Image.new("RGB", (W, H), BG)
    title, frames = SEQUENCES[i]
    t = j / (len(frames) - 1)
    slides = [[0, 2, 1], [2, 1, 0], [0, 1, 2], [1, 0, 2], [2, 0, 1], [1, 2, 0]]
    modes = slides[i]
    pos = (
        (0.425 + 0.95 * (0.5 - 0.5 * math.cos(t * math.pi)))
        if i == 0
        else -0.17 + 1.55 * (0.5 - 0.5 * math.cos(t * math.pi))
    )

    def frame(mode):
        with Image.open(cache / f"{n}-{mode}.jpg") as a:
            return a.resize((W - SPLIT, H), Image.Resampling.LANCZOS)

    im.paste(frame(modes[0]), (SPLIT, 0))
    d = ImageDraw.Draw(im)
    for k in [1, 2]:
        x = round((W - SPLIT) * (pos - (k - 1) * (0.425 if i == 0 else 0.36)))
        if x <= 0:
            continue
        im.paste(frame(modes[k]).crop((0, 0, min(x, W - SPLIT), H)), (SPLIT, 0))
        if x < W - SPLIT:
            d.line((x + SPLIT, 0, x + SPLIT, H), fill=ICE, width=1)
    d.line((SPLIT - 1, 0, SPLIT - 1, H), fill=(44, 53, 67))
    mark = Image.open(MEDIA / "flowith.png").resize((35, 25), Image.Resampling.LANCZOS)
    im.paste(mark, (38, 38), mask=mark)
    label(d, 85, 59, "Flowith", face(25, "SFNS.ttf"), spacing=-0.75)
    label(d, 261, 56, "OPEN SOURCE", face(12), DUST, 2.15)
    label(d, 36, 183, "Rebuilding", face(70, "SFNS.ttf"), spacing=-2.1)
    label(d, 34, 321, "1984", face(155, "NewYork.ttf"), spacing=-6.9)
    label(d, 41, 375, "A 3D film reconstruction", face(24, "SFNS.ttf"), DUST, -0.41)
    label(d, 41, 457, f"{i + 1:02d}   /   {title.upper()}", face(14), INK, 1.4)
    label(d, 306, 457, f"F  {n:04}", face(14), ICE, 1.42)
    for z in range(61):
        x = 41 + round(z * 5.57)
        active = z <= i * 10 + t * 10
        d.line(
            (x, 433, x, 433 - (11 if not z % 10 else 6 if not z % 5 else 3)),
            fill=ICE if active else (68, 80, 91),
        )
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "build" / "banner")
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    cache = args.cache.resolve()
    if not args.reuse:
        render(cache)
    seq = [
        cover(cache, i, j, n)
        for i, (_, frames) in enumerate(SEQUENCES)
        for j, n in enumerate(frames)
    ]
    out = MEDIA / "hero.webp"
    seq[0].save(
        out, save_all=True, append_images=seq[1:], duration=85, loop=0, quality=80, method=3
    )
    print(out)


if __name__ == "__main__":
    main()
