import bpy, numpy as np, time
from pathlib import Path

root = Path(__file__).parent
s = bpy.context.scene
s.frame_set(51)
deps = bpy.context.evaluated_depsgraph_get()
objects = [o for o in s.objects if o.type == "MESH" and not o.hide_render and o.name != "Glazing"]
verts = []
tri = []
offset = 0


def get(arr, k, dims, dt):
    a = np.empty((len(arr), dims), dtype=dt)
    arr.foreach_get(k, a.ravel())
    return a


for i, o in enumerate(objects):
    m = o.evaluated_get(deps).data
    m.calc_loop_triangles()
    xyz = get(m.vertices, "co", 3, "f")
    normals = get(m.vertices, "normal", 3, "f")
    tag = int(o.users_collection[0].name[:2])
    p = np.zeros((len(xyz), 8), "f")
    p[:, :3] = xyz
    p[:, 3] = i
    p[:, 4:7] = normals
    p[:, 7] = tag
    verts.append(p)
    t = get(m.loop_triangles, "vertices", 3, "i")
    poly = get(m.loop_triangles, "polygon_index", 1, "i")[:, 0]
    smooth = get(m.polygons, "use_smooth", 1, "?")[:, 0][poly]

    def key(e):
        return np.min(e, axis=1) * 100000 + np.max(e, axis=1)

    edges = key(get(m.edges, "vertices", 2, "i"))
    mask = (
        sum((1 << k) * np.isin(key(t[:, [(k + 1) % 3, (k + 2) % 3]]), edges) for k in range(3))
        + 8 * smooth
    )
    tri.append(np.c_[t + offset, mask].astype("i"))
    offset += len(xyz)
print("geometry", len(objects), offset, sum(map(len, tri)))


def data():
    for j in range(175):
        s.frame_set(18 + j // 2, subframe=0.5 * (j % 2))
        yield [o.matrix_world.copy() for o in objects] + [s.camera.matrix_world.copy()]


a = np.array(list(data()), dtype="f")
print("transforms", a.shape, a[66, -1])
np.savez(root / "tower.npz", v=np.concatenate(verts), t=np.concatenate(tri), x=a)
