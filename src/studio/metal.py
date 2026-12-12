"""Use one native scene and one GPU queue per process."""

import sys, os, subprocess
import ctypes as ct
from functools import lru_cache
import numpy as np
import cv2 as cv
from .paths import ROOT


@lru_cache(1)
def open_stage(ss=1):
    if sys.platform != "darwin":
        raise ValueError(
            "The full stage needs Metal on macOS. Use demo, faces or a CPU shot on Linux."
        )
    path = ROOT / "stage"
    os.chdir(path)
    sys.path.insert(0, str(path))
    lib = path / "studio.dylib"
    if not lib.exists() or (path / "Engine.mm").stat().st_mtime_ns > lib.stat().st_mtime_ns:
        subprocess.run(["sh", "build.sh"], check=True)
    import engine, film, finish

    class Stage(engine.Film):
        def draw(self, frame, scene, eye, target, height, **kw):
            self.M = engine.look(eye, target, kw.get("roll", 0))
            dx, dy = kw.get("shift", (0, 0))
            self.K = np.array(
                [
                    self.h * np.linalg.norm(np.array(eye) - target) / height,
                    (0.5 + dx) * self.w,
                    (0.5 + dy) * self.h,
                ]
            )
            return super().draw(frame, scene, eye, target, height, **kw)

        def depth(self):
            z = np.empty((self.h, self.w), "f")
            self.lib.zpass(engine.ptr(z))
            return z

    return Stage(1440, ss), film, finish


def scene(n, ss, mode=0, samples=1):
    f, film, finish = open_stage(ss)
    if not mode:
        im = finish.beauty(f, n, samples)
    elif n < 91:
        im = film.crane(f, max(n, 18), mode)
    elif n >= 1423:
        im = finish.mark(f.w)
    elif 1011 <= n < 1058:
        im = film.broadcast(f, n, mode)
    else:
        im = film.take(f, n, mode)
    return np.ascontiguousarray(im[:, :, :3])


def layers(n, ss):
    """Render the set and runner separately to recover both depth buffers."""
    from contextlib import contextmanager

    @contextmanager
    def hide(*names):
        saved = {name: getattr(film, name) for name in names}
        try:
            for name in names:
                setattr(film, name, skip)
            yield
        finally:
            for name, fn in saved.items():
                setattr(film, name, fn)

    f, film, finish = open_stage(ss)

    def skip(*args, **kwargs):
        pass

    with hide("runner"):
        bg = finish.beauty(f, n, 1)
        env = f.depth()
    with hide("hall", "crowd", "guards"):
        film.take(f, n, 1)
        prior = (f.depth(), f.K, f.M)
    return np.ascontiguousarray(bg[:, :, :3]), env, prior
