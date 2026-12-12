"""Command line for the portable shots and the full Metal stage."""

import argparse
from pathlib import Path
import json
import subprocess
import sys
import cv2 as cv
import numpy as np
from . import media, exports
from .native import compile_native
from .paths import ROOT, OUT, PORTRAITS, group

SHOTS = json.loads((ROOT / "examples/shots.json").read_text())
END = SHOTS[-1]["end"]


def render(n, image, args):
    key = group(n)
    points = getattr(args, "ply", False)
    if key == "portraits":
        from portraits import passview

        return passview.develop(n)
    if key.startswith("row"):
        from portraits import rows

        scene = rows.Stage(n, image)
        if points:
            xy = np.s_[4:-4, 16:-16]
            xyz = np.dstack([scene.X, scene.Y, -scene.Z])[xy]
            color = cv.remap(
                image, scene.U, scene.V, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            exports.ply(OUT / f"{n:04}.ply", xyz, color[xy])
        return rows.develop(n, scene)
    from . import metal

    if key.startswith("run"):
        from runner import project, solve

        if args.metal:
            bg, env, prior = metal.layers(n, args.ss)
        else:
            bg = np.full((1080, 1440, 3), [9, 14, 21], dtype="u1")
            env = np.zeros(bg.shape[:2], "f")
            prior = None
        data = solve.solve(n, image, prior)
        if points:
            exports.runner_points(n, data)
        film, count = project.remaster(n, data, bg, env)
        if not count:
            raise ValueError(f"Empty point set on frame {n}. Check the source edit.")
        tech = project.inspection(n, data)[0]
        return film, tech, [["DYNAMIC POINT CLOUD"], [], False]
    film = metal.scene(n, args.ss, samples=args.samples)
    if getattr(args, "view", None) == "film":
        return film, None, None
    mode = (
        3 if 862 <= n < 943 else 1 if 295 <= n < 415 or 1112 <= n < 1142 or 1205 <= n < 1423 else 2
    )
    tech = metal.scene(n, args.ss, mode)
    if n >= 1423:
        # Show the six color boundaries and outer contour separately from the print.
        luma = cv.cvtColor(tech, cv.COLOR_RGB2GRAY)
        edges = cv.dilate(cv.Canny(luma, 14, 34), np.ones((3, 3), "u1"))
        tech = cv.addWeighted(tech, 0.36, cv.cvtColor(edges, cv.COLOR_GRAY2RGB), 0.83, 8)
    elif 1230 <= n < 1423:
        from finish import title

        letters = title(tech, n, clay=True)
        tech = cv.addWeighted(tech, 0.67, letters[:, :, :3], 0.6, 0)
    tag = "VECTOR ART" if n >= 1423 else {1: "CLAY", 2: "WIREFRAME", 3: "NORMALS"}[mode]
    return film, tech, [[tag], [], False]


def plates(args, numbers):
    from .layout import vertical

    if any(n in PORTRAITS for n in numbers):
        media.faces(args.source, getattr(args, "retrack", False))

    def inputs():
        if isinstance(numbers, range):
            yield from media.frames(args.source, numbers.start, numbers.stop)
        else:
            for n in numbers:
                yield from media.frames(args.source, n, n + 1)

    for i, (n, im) in enumerate(inputs()):
        if i % 25 == 0:
            print(f"Frame {n:04d} · {group(n)}", flush=True)
        film, tech, meta = render(n, im, args)
        if args.command == "frame":
            media.save(OUT / f"{n:04}-film.png", film)
            media.save(OUT / f"{n:04}-tech.png", tech)
            if args.vertical:
                media.save(OUT / f"{n:04}-vertical.png", vertical(n, im, film, tech, meta, SHOTS))
        elif args.view == "film":
            yield film
        elif args.view == "tech":
            # The same shot can change height as the vertical inset moves.
            view = np.zeros((810, 1080, 3), "u1")
            if tech.shape[1] != 1080:
                tech = cv.resize(tech, (1080, 810), interpolation=cv.INTER_AREA)
            y = (810 - tech.shape[0]) // 2
            view[y : y + len(tech)] = tech
            yield view
        else:
            yield vertical(n, im, film, tech, meta, SHOTS)


def run(args):
    if args.command == "shots":
        for s in SHOTS:
            print(f"{s['start']:04}  {s['end']:04}   {s['title']:<20} {s['topic']}")
        return
    if args.command == "demo":
        compile_native()
        exports.viewer(True)
        return
    args.source = args.source.expanduser().resolve()
    if args.command == "faces":
        media.probe(args.source, 274)
        compile_native()
        media.faces(args.source, args.retrack)
        exports.viewer(False)
        return
    nums = args.frames if args.command == "frame" else range(args.start, args.end)
    if not nums or min(nums) < 0 or max(nums) >= END:
        raise ValueError(f"Choose frames 0 to {END - 1}. The end is exclusive.")
    media.probe(args.source, max(nums) + 1)
    if any(group(n) == "stage" for n in nums):
        if sys.platform != "darwin":
            raise ValueError("This range needs the macOS stage. Try --start 196 --end 274 on CPU.")
        args.metal = True
    compile_native()
    if args.command == "frame":
        for _ in plates(args, nums):
            pass
        print(OUT)
    else:
        dest = OUT / f"{args.view}-{args.start:04}-{args.end:04}.mp4"
        if args.source == dest.resolve():
            raise ValueError("Choose a source separate from the output.")
        media.video(
            dest, plates(args, nums), len(nums), args.source if args.audio else None, args.start
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Build a WebGL viewer and GLB without footage.")
    sub.add_parser("shots", help="List chapters with exclusive end frames.")
    for command, helptext in [
        ("faces", "Project and export two animated heads."),
        ("frame", "Render selected frames."),
        ("movie", "Encode a shot or the complete timeline."),
    ]:
        p = sub.add_parser(command, help=helptext)
        p.add_argument("--source", type=Path, required=True, help="Local 25 fps reference.")
        p.add_argument("--retrack", action="store_true", help="Recompute the two portrait tracks.")
        if command == "faces":
            continue
        p.add_argument(
            "--metal",
            action="store_true",
            help="Rebuild runner backgrounds on the Mac stage. Implied for full timelines.",
        )
        p.add_argument(
            "--ss", type=int, choices=[1, 2], default=1, help="Metal supersampling factor."
        )
        p.add_argument(
            "--samples",
            type=int,
            default=1,
            choices=[1, 2, 3, 4, 5],
            help="Temporal samples for moving stage shots.",
        )
        if command == "movie":
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--end", type=int, default=END, help="First frame to exclude.")
            p.add_argument("--view", choices=["vertical", "film", "tech"], default="vertical")
            p.add_argument(
                "--audio", action="store_true", help="Include audio from your source if present."
            )
        else:
            p.add_argument("frames", type=int, nargs="+")
            p.add_argument(
                "--ply", action="store_true", help="Also export runner and audience points."
            )
            p.add_argument("--vertical", action="store_true", help="Include a 9:16 breakdown.")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"rebuild: {exc}\n")
