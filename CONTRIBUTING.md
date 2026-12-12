# Contributing

A useful graphics change has a repeatable camera. Pick a frame, describe what should change, and include the command that shows it. See the [rendering guide](docs/render.md) and [renderer notes](docs/architecture.md) for entry points.

## Local checks

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python rebuild.py demo
```

The offline suite checks frame routing, all bundled depth fields, the unsigned scanline codec, inset bounds, independent reference and reconstruction layers, triangle visibility, edge flags, point projection, PLY layout and the generated GLB and HTML. Node.js enables an extra syntax check when available.

For WebGL changes, open the generated viewer, try both subjects and play the tracking shot. Check the browser console and one narrow viewport. For Metal changes, run `sh stage/build.sh` and `(cd stage && python live.py --benchmark)` on a Mac.

Use Ruff for Python formatting and the included clang-format configuration for C++ and Objective-C++. Keep shader coordinate systems, units and expected buffer shapes explicit.

## Pull requests

- Describe the affected shot, frame interval, backend and expected result.
- Include one reproducible command and the environment you tested. For a performance claim, give the resolution and sampling settings.
- Prefer geometry-only images or synthetic inputs for examples. Review the [asset notice](NOTICE.md) before sharing a render.
- Keep local reference films, extracted frames, fitted textures, generated viewers, checkpoints and compiled libraries out of Git. For new numerical assets, document provenance, units and the decoder.
- Keep public documentation, identifiers, UI labels and comments in English.

Small changes to a single pass are welcome. A useful bug report can be as short as a frame number, an expected silhouette and a command that reproduces the issue.
