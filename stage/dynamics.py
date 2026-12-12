"""Fixed-step underdamped scalp guides and position-based headphone cord.
Coordinates are attached to the moving skull and costume so scrubbing is deterministic."""

from kinematics import *
from pathlib import Path

path = Path("motion.npz")
clips = [(183, 196), (415, 428), (521, 576), (943, 959), (972, 1011), (1058, 1112)]


def cable(b, m):
    # Two ear pieces, a Y-junction, then the run to the compact player.
    ears = xf(m, [[-0.075, -0.025, -0.054], [0.075, -0.025, -0.054]])
    end = xf(b, [0.098, 0.988, 0.124])
    front = xf(b, [0, 1.31, 0.103])
    guide = xf(b, [0.024, 1.185, 0.188])
    paths = [
        np.linspace(ears[0], front, 12),
        np.linspace(ears[1], front, 12),
        np.linspace(front, guide, 7),
        np.linspace(guide, end, 12),
    ]
    return np.vstack([paths[0][:-1], paths[1][:-1], paths[2][:-1], paths[3]])


edges = a([(i, i + 1 if i != 10 else 22) for i in range(39) if i != 10] + [(10, 22)])
p, q = edges.T


def bake():
    table = {}
    for begin, end in clips:
        frames = np.arange(begin, end + 0.001, 0.2)
        h = 1.0 / 125
        poses = [recorded(min(end - 0.003, n)) for n in frames]
        B = a([k[1] for k in poses])
        M = a([k[4] for k in poses])
        # Track hair in world space. Damped spring response to translation and angular acceleration.
        guides = a(
            [
                xf(
                    m,
                    [
                        [0, 0.124, -0.114],
                        [-0.09, 0.039, -0.137],
                        [0.09, 0.045, -0.136],
                        [0, -0.046, -0.167],
                    ],
                )
                for m in M
            ]
        )
        accel = np.gradient(np.gradient(guides, axis=0), axis=0) / h**2
        speed = np.gradient(guides, axis=0) / h
        lag = np.zeros_like(guides[0])
        vel = lag.copy()
        hair = []
        wires = []
        dt = 1.0 / 125.0
        pins = [0, 11, 39]
        r = cable(B[0], M[0])
        lengths = np.r_[np.ones(10) * 0.0235, np.ones(11) * 0.0237, np.ones(17) * 0.0225, 0.0235]
        lengths = lengths[:, None]
        mass = np.ones(40)
        mass[pins] = 0
        alpha = (mass[p] / (mass[p] + mass[q]))[:, None]
        old = r.copy()
        pr = B[0][:3, 3].copy()
        for i, (m, b) in enumerate(zip(M, B)):
            target = cable(b, m)
            inv = np.linalg.inv(b)
            # The short locks are held at their roots. Effective frequencies differ near ears and crown.
            wn = a([33, 38, 36, 29])[:, None]
            force = -np.clip(accel[i], -38.0, 38.0) - 0.77 * speed[i] + [0.14, 0.69, -1.9]
            vel += (force - wn * wn * lag - 1.04 * wn * vel) * h
            lag += vel * h
            local = lag @ m[:3, :3]
            hair.append(0.032 * np.tanh(local / 0.032))
            drift = b[:3, 3] - pr
            pr = b[:3, 3]
            for _ in range(12 if i == 0 else 1):
                momentum = (r - old) * 0.948 + 0.052 * drift
                r, old = r + momentum + dt**2 * v(0, -9.81, 0) + 0.012 * (target - r), r
                if begin == 1058:
                    # Air drag during recovery. The long free section continues past the torso.
                    u = np.linspace(0.0, 1.0, 17)
                    r[22:39] += (
                        dt**2
                        * np.sin(u * pi)[:, None]
                        * (
                            v(-36.0, 26.0, 23.0) * bell((frames[i] - 1086.0) / 6.7)
                            + v(46.0, 23.0, 13.0) * bell((frames[i] - 1106.0) / 5.7)
                        )
                    )
                    r[1:22] += dt**2 * bell((frames[i] - 1088.0) / 8.7) * v(-31.0, 16.0, 28.0)
                if i == 0:
                    old = r.copy()
                for it in range(14):
                    r[pins] = target[pins]
                    delta = r[q] - r[p]
                    correction = (
                        1.0
                        - lengths / np.maximum(1.0e-6, np.linalg.norm(delta, axis=1, keepdims=True))
                    ) * delta
                    np.add.at(r, p, 0.954 * correction * alpha)
                    np.add.at(r, q, -0.954 * correction * (1.0 - alpha))
                    if it in (5, 10, 13):
                        # Keep the leads off the front of the collarbone, chest and waist.
                        body = xf(inv, r)
                        x, y, z = body.T
                        front = np.interp(
                            y,
                            [0.955, 1.034, 1.101, 1.165, 1.204, 1.25, 1.31, 1.354, 1.408, 1.5],
                            [0.11, 0.094, 0.108, 0.163, 0.159, 0.124, 0.089, 0.071, 0.056, 0.053],
                        )
                        radius = np.interp(
                            y, [1.0, 1.204, 1.332, 1.403, 1.45], [0.128, 0.165, 0.164, 0.062, 0.046]
                        )
                        z[:] = np.maximum(
                            z, front * np.sqrt(np.clip(1.0 - (x / radius) ** 2, 0.0, 1.0)) + 0.008
                        )
                        r = xf(b, body)
            r[pins] = target[pins]
            rendered = r.copy()
            if begin == 1058:
                # The lead lifts under angular acceleration. Route its right branch
                # around the cheek, through free space above the chin, to the join.
                n = frames[i]
                lift = float(smooth(1079.0, 1085.0, n) * smooth(1110.0, 1101.0, n))
                right = xf(
                    m,
                    a(
                        [
                            [0.075, -0.025, -0.054],
                            [0.076, -0.046, 0.002],
                            [0.056, -0.068, 0.035],
                            [0.021, -0.062, 0.062],
                            [-0.018, -0.054, 0.069],
                            [-0.062, -0.073, 0.071],
                            [-0.113, -0.111, 0.078],
                        ]
                    ),
                )
                right[3:6, 1] += 0.009 * sin((n - 1081.0) * 0.334)
                right[6, 0] -= 0.009 * sin((n - 1082.0) * 0.283)
                ids = [*range(11, 23)]
                rendered[ids] = (1.0 - lift) * rendered[ids] + lift * CubicSpline(
                    [0, 0.179, 0.364, 0.487, 0.612, 0.799, 1.0], right
                )(np.linspace(0, 1, 12))
                delta = rendered[22] - r[22]
                rendered[:11] += delta * smooth(0.0, 11.0, np.arange(11))[:, None]
                rendered[23:39] += delta * smooth(12.0, 0.0, np.arange(1, 17))[:, None]
            wires.append(xf(inv, rendered))
        table["clip%d" % begin] = np.float32(np.concatenate([a(wires), a(hair)], 1))
        print(
            begin,
            end,
            "max guide lag mm",
            np.round(np.max(np.abs(hair), axis=(0, 1)) * 1000, 1),
            flush=True,
        )
    np.savez_compressed(path, **table)


@lru_cache(None)
def baked():
    if not path.exists():
        bake()
    return dict(np.load(path))


def dynamics(n, b, m):
    for begin, end in clips:
        if begin <= n < end:
            a1 = baked()["clip%d" % begin]
            t = (n - begin) * 5
            i = min(int(t), len(a1) - 2)
            sm = a1[i] + (t - i) * (a1[i + 1] - a1[i])
            return sm[:40], sm[40:]
    return cable(I, np.linalg.inv(b) @ m), np.zeros((4, 3))


def headset(wire):
    mesh = Mesh()
    mesh.slot = "headset"
    for a0 in (0, 11):
        mesh.cord(wire[list(range(a0, a0 + 11)) + [22]], 0.00139, (1.0, 0.956, 0.895), WHITE, 7, 29)
    mesh.cord(wire[22:], 0.00114, (1.0, 0.962, 0.904), WHITE, 7, 45)
    mesh.orb(wire[22], (0.0032, 0.0064, 0.0032), (0.85, 0.85, 0.83), WHITE, 10, 7)
    return mesh


if __name__ == "__main__":
    bake()
