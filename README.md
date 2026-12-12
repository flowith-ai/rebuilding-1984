# Rebuilding 1984

<a href="#inside-the-renderer"><img src="docs/media/hero.webp" width="1088" alt="The runner, tunnel and auditorium in motion. A moving divider reveals wireframe, clay and lit geometry from the same camera."></a>

<a href="https://flowith.io/?utm_source=github&amp;utm_medium=readme&amp;utm_campaign=rebuilding-1984&amp;utm_content=hero-button"><img src="docs/media/flowith.svg" height="48" alt="Open Flowith"></a>&nbsp;
<a href="#quick-start"><img src="docs/media/start.svg" height="48" alt="Run locally"></a>

**Take apart a minute of cinema, one frame at a time.** This is an editable 3D reconstruction of Apple's *1984* commercial. Orbit a face, move the light, inspect a running stride as a cloud of points, or rebuild the entire 1,527-frame sequence.

The animation above comes from the 3D stage. The hybrid renderer adds detail from your own copy of the film in three places. It projects textures onto fitted faces, reconstructs the runner as moving points, and turns the seated audience into depth surfaces.

[Rendering guide](docs/render.md) · [Technical notes](docs/architecture.md) · [Remix with Flowith](docs/remix.md) · [Asset credits](NOTICE.md)

## Quick start

Start with the two men passing the camera at the ten-second mark. You need Python 3.12, a C++17 compiler and a WebGL 2 browser. The demo runs locally without the movie, model weights or a Metal device.

From the repository root on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rebuild.py demo
```

Open **`build/geometry.html`** in your browser. Pick **Glasses**, rotate the head and switch between **Clay** and **Wire**. Select **Tracking shot** and press play to see the nearer ear cross the lens. The companion **`build/geometry.glb`** opens in Blender.

<img src="docs/media/viewer.webp" width="1088" alt="Offline WebGL portrait viewer with an orbit camera, synchronized wireframe, display modes and a frame scrubber.">

**Try an edit.** Change `key_light` to `[-0.82, 0.34, 0.55]` in [examples/look.json](examples/look.json). Run the demo again and reload the page. The light crosses the face while the camera, pose and mesh stay fixed.

## Inside the renderer

<img src="docs/media/passes.webp" width="1088" alt="Frame 146 of the tunnel rendered as wireframe, clay, surface normals and final light.">

| Layer | What to inspect | Open the code |
| --- | --- | --- |
| Stage | Instanced crowds, constrained limbs, a 125 Hz cord simulation and a deferred Metal renderer | [Motion](stage/dynamics.py) · [Shading](stage/stage.metal) |
| Faces | 322,808 triangles across two heads. Independent pose tracks and visibility tests keep the nearer ear out of the farther face's texture. | [Tracking](src/portraits/track.py) · [Atlas](src/portraits/atlas.py) |
| Runner | Seven shots fuse monocular depth with a body model. A C++ kernel projects the colored samples into a second camera. | [Depth solve](src/runner/solve.py) · [Splatting](src/runner/cloud.cpp) |
| Audience | A deformable sampling grid follows silhouettes. The same surface can render as a shaded mesh or as depth-tested discs. | [Surface](src/portraits/rows.py) · [Rasterizer](src/portraits/buffer.cpp) |
| Presentation | Frame-locked reference, moving reconstruction window, tracked annotations and diagnostic passes in 9:16 | [Compositor](src/studio/layout.py) · [Shot list](examples/shots.json) |

[Read how a frame gets built →](docs/architecture.md)

## Render a shot

For projection, supply your own matching 25 fps transfer and install FFmpeg with ffprobe. The repository contains no movie or soundtrack. [Check the framing and edit first.](docs/render.md#source-alignment)

```sh
export FILM="/absolute/path/to/your-copy.mp4"
python rebuild.py shots
python rebuild.py faces --source "$FILM"
python rebuild.py frame 235 250 419 605 742 --source "$FILM" --vertical --ply
python rebuild.py movie --source "$FILM" --start 196 --end 274 --view vertical
```

The CPU path covers 489 calibrated frames. It isolates the runner on a dark background. The complete set and full timeline use Metal on macOS, with an optional Cycles opening. Audio is opt-in.

```sh
# Full hybrid render with the local source soundtrack on a Metal-capable Mac
python rebuild.py movie --source "$FILM" --view film --audio

# Synchronized vertical breakdown
python rebuild.py movie --source "$FILM" --view vertical --audio
```

[Explore the live stage without footage](docs/render.md#live-stage) · [Export 11 Blender scenes](docs/render.md#blender) · [Replace a depth map](docs/render.md#depth-overrides)

## Make a different cut

Use [Flowith](https://flowith.io/?utm_source=github&utm_medium=readme&utm_campaign=rebuilding-1984&utm_content=remix) to design a new lighting setup from the eight controls in `examples/look.json`. The [remix guide](docs/remix.md) includes a ready-to-use prompt, two shot recipes and a way to compare the result locally. Your footage stays on your machine.

Explore more from Flowith AI in [Product Launch Film](https://github.com/flowith-ai/product-launch-film) and [Canvas Cowork](https://github.com/flowith-ai/canvas-cowork).

## License and credits

[MIT](LICENSE) covers the original code. See [NOTICE.md](NOTICE.md) for the MakeHuman base assets, calibration data, model attribution, artwork and film rights. This independent technical study is unaffiliated with Apple.

[Contributing](CONTRIBUTING.md) · [Flowith](https://flowith.io/?utm_source=github&utm_medium=readme&utm_campaign=rebuilding-1984&utm_content=footer) · @dereknee
