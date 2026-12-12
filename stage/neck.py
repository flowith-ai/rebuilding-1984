"""Blend the base of the throat into the moving head, in the shirt's coordinate system."""

from mesh import *


def throat(kit, torso, head):
    body, _ = kit.done()
    verts = body[: 128 * 87, :3].copy().reshape(87, 128, 3)
    a0 = np.linalg.inv(torso) @ head
    center = xf(a0, [0.0, -0.089, -0.073])
    y = verts[:, :, 1]
    w = smooth(1.342, 1.419, y)
    taper = 1.0 - 0.108 * w - 0.37 * smooth(1.421, 1.498, y)
    verts[:, :, 0] = verts[:, :, 0] * taper + w * center[0] * 0.871
    verts[:, :, 2] = (verts[:, :, 2] - 0.009) * taper + 0.009 + w * (center[2] - 0.011)
    # A low, soft fold at the base of the throat under extension.
    depth = max(0.0, min(0.85, (-center[2] - 0.012) * 19))
    verts[:, :, 2] -= (
        0.014 * depth * bell((y - 1.384) / 0.03) * smooth(-0.025, 0.034, verts[:, :, 2])
    )
    y -= 0.042 * smooth(1.418, 1.501, y)
    m = Mesh()
    m.slot = "Throat"
    m.add(verts, grid(87, 128), (0.746, 0.438, 0.331), SKIN)
    return m


@lru_cache(None)
def shirt(kit):
    v, t = kit.done()
    K = 128 * 87
    mesh = Mesh()
    mesh.v = [v[K:].copy()]
    mesh.t = [t[t[:, 0] >= K].copy()]
    mesh.t[0][:, :3] -= K
    mesh.n = len(mesh.v[0])
    assert mesh.t[0][:, :3].min() == 0
    return mesh
