# Rendering guide

[Home](../README.md) · [Renderer internals](architecture.md) · [Remix recipes](remix.md)

## Choose a path

| Goal | Tools | Inputs |
| --- | --- | --- |
| Inspect two animated portraits | Python 3.12, C++17, WebGL 2 | Repository only |
| Reproject faces, audience or runner | Python, C++17, FFmpeg and ffprobe | Matching local film |
| Explore the live set | macOS, Xcode Command Line Tools, Metal | Repository only |
| Render the complete hybrid timeline | All of the above except WebGL | Matching local film |
| Edit the opening or 11 stage snapshots | Blender 5 and Python for snapshots | Repository only |
| Infer replacement depth | PyTorch, Transformers and local weights | Matching local film |

Use a normal checkout with the numeric assets present. There are no Git LFS pointers or submodules. All example commands start in the repository root with the virtual environment active.

On macOS, install the Xcode Command Line Tools if `xcrun --find clang++` fails. For the CPU path on Debian or Ubuntu, install a C++ compiler such as `g++`. Use an FFmpeg build with `libx264` and AAC support for movie output. The browser demo needs neither FFmpeg nor a local server.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rebuild.py demo
python -m unittest discover -s tests -v
```

The [tested package versions](../requirements-tested.txt) are an optional macOS arm64 baseline. The first invocation compiles two C++ kernels into `build/.local/`. Set `CXX` to choose a compiler. The native preview has a separate build step.

## Source alignment

Choose a matching copy with a constant 25 fps cadence. Use 1440 × 1080 square pixels or 1920 × 1080 with a centered 4:3 picture. In the latter case the decoder removes 240 pixels from each side. Preserve the opening black frames. A differently trimmed, stretched or time-converted transfer will misalign the masks even if FFmpeg accepts its dimensions.

```sh
export FILM="/absolute/path/to/your-copy.mp4"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,nb_frames "$FILM"
python rebuild.py shots
python rebuild.py frame 235 250 419 --source "$FILM" --vertical
```

Inspect the three `*-vertical.png` files. Frame 235 centers the leading face. At 250, the round glasses are visible behind the passing head. Frame 419 shows the runner from the front. A few frames of offset are enough to move an ear across a lens.

The commands use zero-based frame numbers and exclusive ends. Frame 250 starts at exactly 10 seconds. The full range is [0, 1527), or 61.08 seconds. Keep the original time origin for partial renders.

## CPU shots

| Subject | Start inclusive → end exclusive | Available outputs |
| --- | --- | --- |
| Passing faces | 196 → 274 | Projected surfaces, diagnostic passes, two-head GLB and HTML |
| Audience | 576 → 653 and 693 → 765 | Depth mesh, shaded surface, point view and PLY |
| Runner | 183 → 196, 415 → 428, 521 → 576, 765 → 837, 943 → 959, 972 → 1011, 1058 → 1112 | Isolated figure, point view and PLY |

```sh
python rebuild.py faces --source "$FILM"
python rebuild.py frame 419 605 742 --source "$FILM" --ply --vertical
python rebuild.py movie --source "$FILM" --start 196 --end 274 --view vertical
python rebuild.py movie --source "$FILM" --start 521 --end 576 --view tech
```

- The `faces` command creates `build/portraits.html` and `build/portraits.glb`. Add `--retrack` to fit both tracks again. Use the same flag on a render to request a fresh fit there.
- The viewer embeds 56 time samples from frames 218 through 273. Its GLSL path reads coverage and edge flags from the GLB. Standard importers can use the meshes, camera, transforms and vertex colors. The custom viewer adds the projected shading.
- The `frame` command writes the film pass and diagnostic PNG separately. Add `--ply` for runner or audience point sets. They use a camera at the origin looking down negative Z, with positive Y up. The scale reflects the fitted scene.
- A CPU-only runner render uses a dark background. Use `--metal` to restore the reconstructed set and depth occlusion. Ranges that contain native stage shots select Metal automatically.

## Full timeline

```sh
python rebuild.py movie --source "$FILM" --view film --audio
python rebuild.py movie --source "$FILM" --view tech
python rebuild.py movie --source "$FILM" --view vertical --audio
```

| View | Resolution | Content |
| --- | --- | --- |
| `film` | 1440 × 1080 | The hybrid reconstruction |
| `tech` | 1080 × 810 | Diagnostic passes on a fixed canvas, with padding where the study camera changes height |
| `vertical` | 1080 × 1920 | Original above, labeled reconstruction inset and technical study below |

The native bridge compiles on first use. For a higher sampling budget, add `--ss 2 --samples 3`. The first option doubles both spatial dimensions inside Metal. The second requests additional shutter samples on selected moving shots. Try a short range first. The export follows the film through its end mark and omits any promotional post-roll.

The source sound is off by default. With `--audio`, FFmpeg trims the first available audio stream to the requested window and encodes it as AAC. A silent source stays silent. Movies are written to a partial file and renamed after the encoder succeeds.

## Live stage

Run the native viewer from the stage directory on macOS. It needs no reference file.

```sh
sh stage/build.sh
(cd stage && python live.py)
```

| Action | Control |
| --- | --- |
| Orbit or reset | Drag or press R |
| Lit, clay, wire, normals, depth | 1 through 5 |
| Play, step, loop | Space, arrow keys, L |
| Previous or next shot | [ or ] |
| Solo or detail camera on supported shots | F |
| Tunnel, portrait, runner, gait, release, audience | T, N, H, G, S, A |
| Quit | Escape |

To render the geometry-only cut with native materials, run

```sh
mkdir -p build
(cd stage && python finish.py --dest ../build/stage.mp4 --ss 1 --samples 1)
```

The native preview and film share draw lists. The preview uses a faster material path and omits the hybrid projections. Playback speed depends on the GPU. The viewer can also run a headless set of checks with `python live.py --benchmark` from the same directory.

## Blender

Use Blender 5 in background mode. Substitute the full application executable if `blender` is missing from your shell path.

```sh
(cd stage && python freeze.py)
blender --background --factory-startup --python-exit-code 1 --python stage/scenes.py
```

Open `stage/Scenes.blend`. Choose one of 11 still scenes in the scene selector. Each has a matched camera, mesh instances and vertex pigments. Edit these snapshots directly in Blender or change the source and rebake them. The two animated heads are a separate GLB export.

To build the opening as a Cycles scene and render it, use

```sh
blender --background --factory-startup --python-exit-code 1 --python stage/block14.py
blender --background stage/Block14.blend --python-exit-code 1 --python stage/atrium_render.py
```

The second command skips completed PNGs. Append `-- --start 51 --end 52` to render a single test frame. Append `-- --gpu` for Metal Cycles on a supported Mac. The renderer looks for `stage/atrium/shot_0018.png` through `shot_0104.png` and uses native geometry for missing images. Move older PNGs out of that folder before rendering a changed opening. To rebuild the native tower cache after editing Block14, run `blender --background stage/Block14.blend --python stage/export_tower.py`. This replaces the tracked `stage/tower.npz`.

## Depth overrides

Export one calibrated relative-depth field and its false-color preview without installing a model.

```sh
python examples/depth.py 605
```

Edit the float32 array in `build/depth/0605.npy`. Values near one indicate the foreground. The PNG is just a preview. Rerender frame 605 to see the effect. Move the NPY away to use the bundled calibration again. A custom field for a portrait also invalidates its texture cache.

Optional inference uses a local [Depth Anything V2 Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) in Transformers format, with `config.json` and `model.safetensors`. Supply a directory you already have. No model is fetched at runtime.

```sh
python -m pip install torch transformers safetensors
export WEIGHTS="/absolute/path/to/local-checkpoint"
REBUILD_OUT=build/inferred python examples/depth.py 235 419 605 --source "$FILM" --weights "$WEIGHTS"
REBUILD_OUT=build/inferred python rebuild.py frame 235 419 605 --source "$FILM" --vertical
```

This is a per-frame alternative for experiments. The bundled fields include shot-specific calibration and temporal processing. A fresh estimate can differ around hair, motion blur and occlusion boundaries. The example protects local edits unless you pass `--replace`.

## Outputs and recovery

- `REBUILD_OUT` selects a separate output tree for the Python CLI and depth example. Use different trees for concurrent runs. Native stage scripts write relative to `stage/`.
- `build/.local/` can contain decoded portrait frames, camera fits, texture atlases and compiled kernels. Keep it private. Move it aside to force a clean build.
- If the browser shows a blank canvas, check WebGL 2 and hardware acceleration, then open the generated HTML directly in a desktop browser. The source template in `src/portraits/` needs the build step.
- For a missing Metal device, run in a local macOS session with GPU access. The CPU examples can run independently.
- If a font differs on Linux, install DejaVu Sans and DejaVu Sans Mono. The vertical layout uses system fonts and can differ slightly across machines.
