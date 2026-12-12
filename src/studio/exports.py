"""Create portable PLY point sets and a self-contained WebGL portrait viewer."""

import base64, json
from pathlib import Path
import cv2 as cv
import numpy as np
from .paths import ROOT, OUT, CACHE
from .media import run_module


def ply(path, xyz, color):
    xyz = np.asarray(xyz).reshape(-1, 3)
    color = np.asarray(color).reshape(-1, 3)
    if len(xyz) != len(color) or not np.isfinite(xyz).all():
        raise ValueError("Invalid point data")
    rec = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    rec["xyz"] = xyz
    rec["rgb"] = color
    with path.open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\ncomment Camera coordinates, Y up, looking along -Z\n"
                f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
        )
        rec.tofile(f)


def runner_points(n, data):
    z, a, c, xy, K, M = data
    mask = (z > 0) & (a > 94)
    y, x = np.nonzero(mask)
    f, cx, cy = K
    depth = z[mask] * 0.0004
    xyz = np.c_[(x + xy[0] + 0.5 - cx) * depth / f, (cy - y - xy[1] - 0.5) * depth / f, -depth]
    ply(OUT / f"{n:04}.ply", xyz, c[mask])


def viewer(neutral):
    name = "geometry" if neutral else "portraits"
    folder = ROOT / "src/portraits"
    model = OUT / (name + ".glb")
    run_module("portraits.archive", model, *(["--clay"] if neutral else []))
    page = (folder / "inspect.html").read_text()
    logic = (folder / "inspect.js").read_text()
    photos = []

    def encode(b):
        return base64.b64encode(b).decode("ascii")

    if neutral:
        from portraits import actors

        actors.make_atlas = True
    for n in range(218, 274):
        if neutral:
            b = actors.scene(n, (3, 2), w=576, h=432)
            x, y, z = b[:, :, 1:4].transpose(2, 0, 1)
            k = np.clip(x * 0.69 + y * 0.27 + z * 0.67, 0, 1)
            value = (b[:, :, 4] > 0) * (18 + 50 * k + 136 * b[:, :, 5])
            im = np.uint8(np.clip(value[:, :, None] * [1.0, 0.84, 0.65] + [21, 12, 7], 0, 255))
        else:
            im = np.fromfile(CACHE / "ref" / f"{n}.rgb", "u1").reshape(1080, 1440, 3)
            im = cv.resize(im, (720, 540), interpolation=cv.INTER_AREA)[:, :, ::-1]
        photos.append(encode(cv.imencode(".jpg", im, [1, 90])[1]))
    from .look import vector, look
    from html import escape

    footer = (
        "Geometry only. Run the faces command with your local film to project texture."
        if neutral
        else "Film texture covers the visible surfaces. Areas hidden in the source fade to clay. Only the two featured heads are animated here."
    )
    page = (
        page.replace("CAMERA_TOKEN", "Tracking camera" if neutral else "Original film")
        .replace(
            "CAMERA_ALT",
            "Wireframe view of both meshes" if neutral else "Matching frame of the original film",
        )
        .replace("FOOTER_TOKEN", footer)
        .replace("STYLE_TOKEN", "Normals" if neutral else "Projection")
    )
    for key in ("vertex", "fragment"):
        shader = (folder / (key + ".glsl")).read_text()
        logic = logic.replace("GLSL_" + key.upper() + "_SOURCE", json.dumps(shader))
    logic = (
        logic.replace("GEOMETRY_ONLY", json.dumps(neutral))
        .replace("WIRE_COLOR", vector("wire"))
        .replace("OVERLAY_COLOR", vector("overlay_wire"))
        .replace("LIGHT_DIR", vector("key_light"))
    )
    page = (
        page.replace("MODEL_NAME", model.name)
        .replace("REF_TOKEN", json.dumps(photos))
        .replace("JS_TOKEN", logic)
        .replace("GLB_TOKEN", encode(model.read_bytes()))
        .replace("CREDIT_TOKEN", escape(look["credit"]))
    )
    path = OUT / (name + ".html")
    path.write_text(page)
    print(model, path, sep="\n")
