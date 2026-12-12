# Scope and attribution

The [MIT license](LICENSE) applies to original source code, documentation and the contributors' own rights in the numerical fits, scene descriptions and examples. Third-party material retains its own terms.

## Film and marks

*1984* is an Apple commercial directed by Ridley Scott. This is an independent graphics study. Apple and Macintosh are referenced to identify the work. The visual study includes reconstructed designs, end-card wording and a procedural drawing of the period mark. No ownership of the underlying film, performances, artwork, marks or soundtrack is claimed or licensed here. The Flowith name and symbol identify Flowith and remain with their owner.

Supply a copy you have permission to use. The original movie, recorded audio, decoded color frames, fitted film textures and network weights are omitted. The numerical data includes measurements derived from the reference edit, including relative depth fields, tracked poses, timing and camera calibration. The documentation previews show rendered geometry and the geometry-only viewer.

Projection mode samples the local film. The textured HTML viewer embeds reference images and a textured model. PLY files can carry sampled colors. The vertical view includes the original picture, and the audio option includes source audio when available. Consider these differences when deciding what to share. This repository grants no clearance for third-party material in a render.

## Human geometry

The [MakeHuman](http://www.makehumancommunity.org/) HM08 base mesh and four morph targets in [stage/base](stage/base) retain their original [CC0](https://creativecommons.org/publicdomain/zero/1.0/) headers. The headers credit the MakeHuman contributors, including Manuel Bastioni, Data Collection AB, Joel Palmius and Jonas Hauquier. The fitted cast adapts this geometry. See the [MakeHuman asset project](https://github.com/makehumancommunity/makehuman-assets).

## Depth estimation

The relative-depth data uses [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), by the Depth Anything authors. See their [project](https://github.com/DepthAnything/Depth-Anything-V2) for model documentation. Re-estimation is optional and reads separately supplied local weights through Transformers. No weights or remote model code are distributed.

## Runtime

Python packages, FFmpeg, the system fonts, platform SDKs and Blender are supplied separately. The viewer uses browser WebGL 2 and embeds its own JavaScript and shader source. No web font, tracking script or remote rendering service is required to open it. Outbound Flowith links contain campaign parameters.
