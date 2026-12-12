from pathlib import Path
from functools import lru_cache
from PIL import ImageFont

F = Path("/System/Library/Fonts")
inks = [
    (112, 169, 62),
    (248, 181, 41),
    (244, 123, 33),
    (224, 57, 47),
    (157, 71, 144),
    (46, 135, 189),
]


@lru_cache(120)
def ft(f, sz):
    name, i, ax = {
        "head": ("NewYork.ttf", 0, [68, 515, 0]),
        "italic": ("NewYorkItalic.ttf", 0, [68, 515, 0]),
        "title": ("NewYork.ttf", 0, [96, 565, 0]),
        "mono": ("SFNSMono.ttf", 0, [460, 460]),
        "body": ("HelveticaNeue.ttc", 0, None),
        "med": ("HelveticaNeue.ttc", 10, None),
        "bold": ("HelveticaNeue.ttc", 1, None),
        "book": ("Supplemental/Baskerville.ttc", 4, None),
        "label": ("SFNS.ttf", 0, [101, 22, 545, 570]),
    }[f]
    a = ImageFont.truetype(str(F / name), int(sz), index=i)
    if ax:
        a.set_variation_by_axes(ax)
    return a
