# Remix with Flowith

[Home](../README.md) · [Rendering guide](render.md) · [Technical notes](architecture.md)

Start with one visible change and a camera you can repeat. The eight controls in [look.json](../examples/look.json) cover the viewer, diagnostic cameras and vertical layout.

<a href="https://flowith.io/?utm_source=github&amp;utm_medium=remix-guide&amp;utm_campaign=rebuilding-1984&amp;utm_content=lighting"><img src="media/flowith.svg" height="48" alt="Open Flowith"></a>

Copy the brief below into Flowith and paste the contents of `examples/look.json` after it. The brief only needs these eight values. Keep footage, generated HTML and texture caches on your machine.

> Design a midnight-blue lighting preset for Rebuilding 1984. Move the portrait key to camera left, keep a fine silver-blue wire overlay and use a nearly black paper color. Let the running figure turn through a slightly wider arc. Keep audience movement subtle and preserve the credit. Return one valid JSON object using exactly the supplied keys. Colors are six-digit hex strings. The key is a nonzero three-number vector. Both camera multipliers must be between 0 and 2. Include no commentary.

## Portrait lighting without footage

Render the default settings into a separate folder. Replace the contents of `examples/look.json` with the returned JSON, then generate the second view.

```sh
REBUILD_OUT=build/baseline python rebuild.py demo
# Save the new look now.
REBUILD_OUT=build/midnight python rebuild.py demo
```

Open both `geometry.html` files at frame 235. Compare the lit cheek and the shadow under the lower eyelid. Switch to the second subject at frame 250 and check the rim of the glasses. Use **Clay** for the light direction and **Wire** for edge color.

| Control | Where it appears |
| --- | --- |
| `key_light` | Direction of the viewer light in camera space. Negative X lights from the left. |
| `wire`, `overlay_wire` | WebGL Wire mode and the finer Mesh overlay |
| `runner_orbit` | Rotation of the inspection camera around the point cloud |
| `audience_parallax` | Lateral camera travel on the seated depth surface |
| `accent`, `paper` | Callouts, labels, progress line and background of the vertical view |
| `credit` | Top right of the vertical layout and footer of the HTML viewer |

The two camera multipliers use 1 for the calibrated motion. Start around 0.6 for a restrained move or 1.2 for a stronger reveal. Recheck the callouts after changing the camera. Their positions are stored in [anchors.json](../examples/anchors.json).

## One stride, two cameras

With the [matching film](render.md#source-alignment) available locally, set `runner_orbit` to 0 and render the first clip. Change it to 1.2 for the second clip.

```sh
REBUILD_OUT=build/locked python rebuild.py movie --source "$FILM" --start 521 --end 576 --view tech
# Change runner_orbit before the next command.
REBUILD_OUT=build/orbit python rebuild.py movie --source "$FILM" --start 521 --end 576 --view tech
```

Both clips contain 55 frames. Watch the silhouette where the arm crosses the torso. If a gap opens, reduce the orbit or inspect the [depth field](render.md#depth-overrides) for that frame. The underlying foreground remains a single-view reconstruction.

## Recut the breakdown

Change the title and two short caption lines for a chapter in [shots.json](../examples/shots.json). Preserve the timing unless you are also changing the reference edit. Preview the typography with `python rebuild.py frame 235 --vertical --source "$FILM"`.

To rebuild the animated README cover from your own native stage edits on macOS, run `sh stage/build.sh` followed by `python examples/banner.py`. This regenerates the local preview passes and replaces `docs/media/hero.webp`. The cover uses the geometry stage and needs no reference transfer.

[Explore Flowith](https://flowith.io/?utm_source=github&utm_medium=remix-guide&utm_campaign=rebuilding-1984&utm_content=footer) · [More open-source projects](https://github.com/flowith-ai)
