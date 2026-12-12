# From a camera to a frame

[Home](../README.md) · [Rendering guide](render.md) · [Remix recipes](remix.md)

The useful question for each shot is how far the camera needs to travel. Architecture and crowds support an orbit. A face carries detail from several observations. A fast-moving silhouette has one reliable view at a time. Those constraints determine which representation the renderer uses.

```text
                           frame number at 25 fps
                                     │
                   ┌─────────────────┴─────────────────┐
                   │                                   │
           procedural stage                     local RGB frame
         geometry and cameras                    + calibrated data
                   │                                   │
              Metal passes ────── model depth ──► runner surfels
                   │                              portrait meshes
                   │                              audience surfaces
                   │                                   │
                   └───────────────┬───────────────────┘
                             shot compositor
                                   │
                   ┌───────────────┼────────────────┐
                4:3 film      diagnostic pass     9:16 breakdown
```

The [dispatcher](../src/studio/cli.py) uses one frame index for geometry, reference sampling, the moving inset and annotations. There are 24 editorial chapters in [shots.json](../examples/shots.json). Several chapters span multiple cameras. The [native stage](../stage/film.py) has 29 timing intervals, including transitions and the black tail.

## Frame 146 · The tunnel

[Scene assembly](../stage/film.py) · [Geometry](../stage/mesh.py) · [Objective-C++ bridge](../stage/Engine.mm) · [Metal](../stage/stage.metal)

![Four passes of frame 146](media/passes.webp)

The stage uses meters, Y up and a positive Z facing direction in bind pose. Python builds the set and batches instances by mesh and shadow participation. A vertex carries position, material ID, normal, deformation weight, color and a final control channel. Catmull–Clark subdivision retains the quad structure. Each triangle carries edge flags, so the wire pass can hide internal diagonals.

The bridge caches vertex and index buffers. Animated shapes can refresh a vertex buffer while keeping its topology. The GPU draws a shadow pass, writes surface attributes to multiple render targets and resolves lighting, fog and surface response. A separate film pass handles lens sampling, bloom and grain. The depth readback resolves the nearest positive camera-space sample from each supersampled pixel footprint.

The [walk cycle](../stage/procession.py), [foot contact](../stage/footwork.py), [garment folds](../stage/twill.py) and [runner kinematics](../stage/kinematics.py) live separately. [Dynamics](../stage/dynamics.py) integrates hair guides and a branched earphone cable at 125 Hz, five samples per film frame. The cached state supports deterministic scrubbing. After editing that simulation, run `(cd stage && python dynamics.py)` to replace `stage/motion.npz`.

## Frames 235 and 250 · A difficult occlusion

[Pose fit](../src/portraits/track.py) · [Geometry](../src/portraits/sculpt.py) · [Texture fusion](../src/portraits/atlas.py) · [Lens](../src/portraits/lens.py)

A moving ear briefly hides the second man's glasses. A texture averaged across the whole image would paint part of the first man onto the second. The portrait pass makes the visibility decision on the surface.

1. A shape-preserving cubic interpolator predicts translation, scale, yaw, pitch and roll. Forward and reverse Lucas–Kanade tracks estimate correspondence. Round-trip error and a robust least-squares fit limit the influence of inconsistent points.
2. A scaled orthographic camera projects the two fitted heads together with supporting faces. Skin, eyes, rims and lenses have separate surface IDs. The [C++ rasterizer](../src/portraits/buffer.cpp) writes eight floats per pixel.
3. For each texel, the atlas builder reconstructs a point in the fitted head's coordinates and projects it into 15 observations for the lead or 18 for the man with glasses. A foreground exclusion band rejects the soft edge of an occluder. Confidence controls the influence of the surviving samples.
4. [Surface refinement](../src/portraits/finalforms.py) combines broad depth variation with a narrow band of luminance detail. [Transfer](../src/portraits/transfer.py) stabilizes the reprojected image during the camera move. Current-frame color and background detail still come from the local film.

| Buffer channels | Meaning |
| --- | --- |
| 0 | Visibility depth in the fitted portrait coordinate system |
| 1–3 | Interpolated unit normal |
| 4 | Actor ID multiplied by 32 plus the surface tag |
| 5 | Edge coverage from barycentric distance and the triangle's edge flags |
| 6–7 | Projected sample coordinates |

The [GLB writer](../src/portraits/archive.py) stores separate meshes, transforms, a camera, vertex colors and coverage. The [WebGL viewer](../src/portraits/inspect.js) expands indexed triangles for per-corner barycentrics. Its [fragment shader](../src/portraits/fragment.glsl) uses screen derivatives to keep wire width stable while zooming. Geometry mode uses no source RGB. In projection mode, unseen areas fade toward a neutral material.

## Frame 419 · A camera inside a running stride

[Alpha matte](../src/runner/mask.py) · [Depth fit](../src/runner/solve.py) · [Camera](../src/runner/project.py) · [C++ kernel](../src/runner/cloud.cpp)

Relative inverse depth describes ordering. Compositing the runner into a metric set also needs scale and offset. The solver estimates both from the overlap between a foreground matte and the animated body depth. It centers the measurements on medians, reweights residuals and limits local corrections near boundaries. The CPU path reads a compact model-depth prior. Metal can render the body and set separately to obtain both depth buffers.

Depth samples are quantized in 0.4 mm steps. For a point at pixel `(u, v)`, focal length `f` and principal point `(cx, cy)`, the export uses

```text
d = stored_depth × 0.0004
X = (u + 0.5 − cx) × d / f
Y = (cy − v − 0.5) × d / f
Z = −d
```

The internal splatter uses positive forward depth and a downward screen Y. The PLY export flips those axes for a Y-up camera looking down negative Z. The kernel transforms each visible sample, rejects hidden layers and accumulates nearby samples into a footprint. Its inspection pass shows individual discs. The film pass applies a Gaussian footprint and tests set depth with a tolerance near the body.

Each frame produces a fresh front surface. Wide orbits reveal missing backs, particularly around the arms. The technical camera deliberately has a wider orbit than the film camera. A PLY export captures one instant with no persistent vertex identity.

## Frames 605 and 742 · The audience

[Surface and point cameras](../src/portraits/rows.py) · [Point rasterizer](../src/portraits/buffer.cpp)

The audience uses an inverse-depth grid sampled at half the film resolution. Guard samples extend the perimeter for a short lateral move. The grid relaxes along silhouettes and updates the texture coordinates with the same displacement. A local depth gradient supplies the normals. A shot-dependent curve compensates for changing depth range as the foreground figure leaves the gate.

One pass draws triangles. The other uses staggered samples on alternating rows and blends discs from the nearest depth layer. The PLY export removes the guard band and keeps the full 720 × 540 grid. A large virtual camera move can expose disocclusions along the cheeks and ears.

## Calibration and timing

| File | Representation |
| --- | --- |
| [assets/cast](../assets/cast) | Base surfaces, fitted poses, correspondences, inset rectangles and diagnostic heights |
| [assets/depth](../assets/depth) | Per-shot numeric fields and runner model priors. No decoded RGB frames. |
| [paths.py](../src/studio/paths.py) | Frame routing, held-exposure lookup, delta decoding and local overrides |
| [examples/anchors.json](../examples/anchors.json) | Per-frame callout positions in the lower panel's local pixel coordinates |
| [examples/look.json](../examples/look.json) | Viewer lights, wire colors, camera amplitudes, credits and overlay palette |

The NPZ archives use unsigned horizontal deltas. A cumulative sum with 16-bit wraparound restores each scanline. The portrait and audience fields are compacted to 336 × 252 and 360 × 270, then reconstructed at 672 × 504 and 720 × 540. Runner fields preserve half-float bit patterns. A held exposure can share a depth field across multiple frame numbers.

The [depth example](../examples/depth.py) can export an editable field or infer an alternative. It combines a normal exposure and a shadow-lifted mirror, reverses the mirror and maps the result to the shot's working range. Changes stay in the selected output tree.

## What can travel to another film?

The mesh primitives, native bridge, C++ rasterizers, point export, WebGL viewer and encoding utilities are reusable. The edit, camera curves, manually placed anchors, pose priors, matte rules and depth scales are specific to this transfer. Replacing the movie with a different cut requires realigning those measurements. The project makes no claim of a measured perceptual match.
