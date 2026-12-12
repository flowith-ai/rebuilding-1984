"""A small, shared palette and camera controls for the viewer and breakdown."""

import json
import math
import re
from .paths import ROOT

look = json.loads((ROOT / "examples/look.json").read_text())


def rgb(name):
    value = look[name]
    if not re.fullmatch(r"#[a-fA-F0-9]{6}", value):
        raise ValueError(f"{name} must be a six-digit hex color")
    return tuple(bytes.fromhex(value[1:]))


def vector(name):
    vals = look[name] if name == "key_light" else [v / 255 for v in rgb(name)]
    if (
        len(vals) != 3
        or not all(math.isfinite(x) for x in vals)
        or (name == "key_light" and sum(x * x for x in vals) < 0.0001)
    ):
        raise ValueError(f"Invalid vector for {name}")
    return "vec3(" + ", ".join(f"{x:.6f}" for x in vals) + ")"


def factor(name):
    value = float(look[name])
    if not 0 <= value <= 2:
        raise ValueError(f"{name} must be between 0 and 2")
    return value
