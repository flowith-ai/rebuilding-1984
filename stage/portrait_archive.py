"""Isolate the centre figure from the procession using the film's exact draw list.
The portrait camera and framing are independent from the production shot."""

from film import take, head, jacket, I, look, v
from twill import throat_m, portrait_coat
import numpy as np


class Isolate:
    def __init__(self):
        self.keys = {
            id(portrait_coat()): "Coat",
            id(throat_m(2, 0, True)): "Neck",
            id(head("m", 0, 6)): "Face",
        }
        self.data = {"parts": ["Coat", "Neck", "Face"]}
        self.poses = {k: [] for k in self.keys.values()}
        self.cameras = []

    def add(self, obj, m=I, level=1, jaw=0, gaze=0, wind=0, cast=True):
        self.batch.append((self.keys.get(id(obj)), obj, m, jaw, gaze, wind))

    def draw(self, *a, **k):
        pass

    def frame(self, n):
        self.batch = []
        take(self, n, 1)
        idx = next(i for i, t in enumerate(self.batch) if t[0] == "Face")
        parts = self.batch[idx - 2 : idx + 1]
        assert [item[0] for item in parts] == self.data["parts"]
        M = parts[-1][2]
        for lab, obj, mat, j, g, w in parts:
            if lab not in self.data:
                self.data[lab], self.data[lab + "_tri"] = obj.done()
            self.poses[lab].append(np.r_[len(self.cameras) + 1, mat.ravel(), j, g, w])
        aim = M[:3, 3] + v(-0.015, -0.062, -0.056)
        angle = -0.845 + 1.43 * (n - 215) / 23.0
        eye = aim + v(np.sin(angle) * 0.98, 0.017, np.cos(angle) * 0.98)
        self.cameras.append(
            np.r_[look(eye, aim).ravel(), 27.0 * np.linalg.norm(eye - aim) / 0.412, 0.0, 0.0]
        )

    def save(self):
        for key, items in self.poses.items():
            self.data[key + "_poses"] = items
        np.savez("Portrait.npz", frames=np.arange(215, 239), camera=self.cameras, **self.data)
        print("Portrait", len(self.cameras), "poses", self.data["parts"])


if __name__ == "__main__":
    a = Isolate()
    for n in range(215, 239):
        a.frame(n)
    a.save()


def solo(renderer, n, mode=1, yaw=-0.4):
    # Reuse the draw list without opening an archive or a finished movie.
    a = Isolate()
    a.batch = []
    take(a, n, 1)
    j = next(i for i, row in enumerate(a.batch) if row[0] == "Face")
    for name, obj, m, jaw, gaze, wind in a.batch[j - 2 : j + 1]:
        renderer.add(obj, m, jaw=jaw, gaze=gaze, wind=wind)
    centre = a.batch[j][2][:3, 3] + v(-0.013, -0.055, -0.052)
    eye = centre + v(np.sin(yaw) * 1.21, 0.012, np.cos(yaw) * 1.21)
    return renderer.draw(
        n,
        2,
        eye,
        centre,
        0.424,
        mode=mode,
        key=(0.839, -0.273, 0.281),
        strength=1.37,
        extent=0.784,
        anchor=centre,
        focus=1.21,
        lens=0.0,
        bloom=0.231,
    )
