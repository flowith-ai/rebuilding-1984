import numpy as np
from pathlib import Path
from functools import lru_cache


@lru_cache(None)
def load_base():
    groups = {}
    v = []
    for line in Path("base/base.obj").read_text().splitlines():
        if line.startswith("v "):
            v.append(list(map(float, line.split()[1:])))
        if line.startswith("g "):
            g = line.split()[1]
            groups.setdefault(g, [])
        if line.startswith("f "):
            groups[g].append([int(i.split("/")[0]) - 1 for i in line.split()[1:]])
    return np.array(v) * 0.1, {k: np.array(t, dtype="i") for k, t in groups.items()}


@lru_cache(None)
def human(kind="m"):
    v, g = load_base()
    v = v.copy()
    for name, w in {
        "f": [
            ("caucasian-female-young", 1),
            ("universal-female-young-maxmuscle-averageweight", 0.61),
        ],
        "m": [("caucasian-male-young", 0.82), ("caucasian-male-old", 0.18)],
        "b": [("caucasian-male-young", 0.14), ("caucasian-male-old", 0.86)],
    }[kind]:
        a = np.loadtxt("base/" + name + ".target")
        v[a[:, 0].astype(int)] += a[:, 1:] * 0.1 * w
    v[:, 1] -= v[g["body"], 1].min()
    joints = {k[6:]: v[a].mean((0, 1)) for k, a in g.items() if k.startswith("joint-")}
    return v, g, joints


if __name__ == "__main__":
    for h in ["m", "f", "b"]:
        v, g, j = human(h)
        p = v[np.unique(g["body"])]
        print(h, p.shape, p.min(0), p.max(0), g["body"].shape)
        for k in [
            "l-eye",
            "l-eye-target",
            "l-lowerlid",
            "l-upperlid",
            "head",
            "l-shoulder",
            "l-elbow",
            "l-hand",
            "l-upper-leg",
            "l-knee",
            "l-ankle",
            "spine-1",
            "spine-4",
        ]:
            print(k, j[k].round(4))
        p -= j["l-eye"] * [0, 1, 1]
        for y in np.arange(-0.16, 0.14, 0.01):
            s = p[np.abs(p[:, 1] - y) < 0.005]
            if len(s):
                print(
                    round(y, 3),
                    len(s),
                    *[round(float(i), 4) for i in [s[:, 0].max(), s[:, 2].min(), s[:, 2].max()]],
                )
