from pathlib import Path
import bpy, sys, time

base = Path(__file__).resolve().parent
sc = bpy.context.scene
(base / "atrium").mkdir(exist_ok=True)
sc.render.use_persistent_data = True
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.36
sc.cycles.samples = 8
sc.render.resolution_percentage = 84
sc.cycles.adaptive_threshold = 0.1
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_depth = "8"
sc.cycles.device = "CPU"
import argparse

parser = argparse.ArgumentParser(description="Render a range of opening plates.")
parser.add_argument("--gpu", action="store_true")
parser.add_argument("--start", type=int, default=18)
parser.add_argument("--end", type=int, default=105)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
if not 18 <= args.start < args.end <= 105:
    parser.error("Use a subset of [18, 105).")
gpu = args.gpu
if gpu:
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "METAL"
    pref.refresh_devices()
    for d in pref.devices:
        d.use = d.type == "METAL"
    sc.cycles.device = "GPU"
sc.render.use_overwrite = False
sc.render.use_placeholder = False
fids = list(range(args.start, args.end))
if gpu:
    fids = fids[::-1]
st = time.monotonic()
for n in fids:
    dest = base / "atrium" / ("shot_%04d.png" % n)
    if dest.exists():
        continue
    sc.frame_set(n)
    sc.render.filepath = str(dest.with_suffix(".gpu.png" if gpu else ".cpu.png"))
    bpy.ops.render.render(write_still=True)
    tmp = Path(sc.render.filepath)
    if not dest.exists():
        tmp.replace(dest)
    print("DONE", n, round(time.monotonic() - st, 2), flush=True)
