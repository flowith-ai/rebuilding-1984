"""Write editable geometry for selected instants in the film."""

from film import *
from expression import facial_pose


class Snapshot(Film):
    def __init__(self):
        self.actors = {}
        self.out = Path("snapshots")
        self.out.mkdir(exist_ok=True)

    def draw(self, frame, scene, eye, target, height, **kw):
        cam = look(eye, target, kw.get("roll", 0))
        focal = 27.0 * np.linalg.norm(a(eye) - target) / height
        data = dict(cam=cam, focal=focal, offset=kw.get("shift", (0.0, 0.0)))
        objs = []
        k = 0
        for (m, _), instances in self.actors.items():
            rest, t = m.done()
            face = np.any(rest[:, 3] == 5)
            pieces = [[inst] for inst in instances] if face else [instances]
            for batch in pieces:
                b = rest.copy()
                _, _, jaw, gaze, wind = batch[0]
                if face:
                    b[:, :3] = facial_pose(b, frame, jaw, wind)
                    x, y, z = b[:, :3].T
                    r = np.hypot(abs(x) - 0.0295, y + 0.0012)
                    b[(b[:, 3] == 5) & (r < 0.006), 8:11] = [0.15, 0.21, 0.22]
                    b[(b[:, 3] == 5) & (r < 0.003), 8:11] = [0.049, 0.046, 0.042]
                mask = b[:, 3] == 6
                part = b[mask]
                b[mask, :3] += part[:, 7, None] * np.float32(batch[0][2:])
                b[mask, 0] += (
                    part[:, 7] * 0.0021 * np.sin(frame * 0.47 + 43 * part[:, 2] + 74 * part[:, 1])
                )
                b[mask, 1] += part[:, 7] * 0.00183 * np.sin(frame * 0.88 + 65 * part[:, 0])
                for mat, value in [(17, 0.0017 + 0.0023 * wind), (1, 0.013 * wind)]:
                    sel = b[:, 3] == mat
                    if not np.any(sel):
                        continue
                    X, Y = b[sel, 0], b[sel, 1]
                    if mat == 17:
                        b[sel, 2] += b[sel, 7] * value * np.sin(X * 21.0 + frame * 0.58 + Y * 27.0)
                    else:
                        b[sel, 2] += b[sel, 7] * value * np.sin(X * 42.0 + frame * 0.77 + Y * 31.0)
                data["v%d" % k] = b
                data["t%d" % k] = t
                for mat, l, j, g, w in batch:
                    objs.append(np.r_[k, mat.ravel()])
                k += 1
        data["objects"] = np.array(objs)
        np.savez(self.out / (str(frame) + ".npz"), **data)
        print(frame, k, len(objs))
        self.actors = {}


if __name__ == "__main__":
    f = Snapshot()
    for n in [419, 116, 232, 283, 493, 598, 822, 1031, 1083, 1107, 1242]:
        if n == 1031:
            broadcast(f, n, 1)
        else:
            take(f, n, 1)
