from .actors import *
from .track import anchor
from .studio import tint, tile, mix, lum, blur
import base64, struct, json
from . import actors

neutral = "--clay" in sys.argv
actors.make_atlas = neutral
data = bytearray()
doc = dict(
    asset=dict(version="2.0", generator="Rebuilding 1984"),
    buffers=[],
    bufferViews=[],
    accessors=[],
    nodes=[],
    meshes=[],
    scenes=[dict(name="Tracking camera", nodes=[])],
    scene=0,
    materials=[],
    cameras=[],
)


def block(raw, target=None):
    while len(data) % 4:
        data.append(0)
    v = dict(buffer=0, byteOffset=len(data), byteLength=len(raw))
    if target:
        v["target"] = target
    doc["bufferViews"].append(v)
    data.extend(raw)
    return len(doc["bufferViews"]) - 1


def acc(arr, dtype="<f4", target=None):
    a = np.ascontiguousarray(arr, dtype=dtype)
    count = len(a)
    a = a.reshape((count, -1))
    t = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[a.shape[1]]
    v = dict(
        bufferView=block(a.tobytes(), target),
        componentType={"<f4": 5126, "<u2": 5123, "<u4": 5125}[dtype],
        count=count,
        type=t,
        min=a.min(0).tolist(),
        max=a.max(0).tolist(),
    )
    doc["accessors"].append(v)
    return len(doc["accessors"]) - 1


def material(name, color, metal=0, rough=0.58):
    m = dict(
        name=name,
        pbrMetallicRoughness=dict(
            baseColorFactor=color, roughnessFactor=rough, metallicFactor=metal
        ),
        doubleSided=True,
    )
    if color[-1] < 1:
        m["alphaMode"] = "BLEND"
    doc["materials"].append(m)


material("Fitted graphite", [0.82, 0.87, 0.93, 1.0])
material("Pewter frames", [0.24, 0.31, 0.39, 1.0], 0.83, 0.26)
material("Optical glass", [0.47, 0.65, 0.83, 0.10], 0.02, 0.17)


def actor(k):
    mesh = dict(name=("Lead portrait" if k == 2 else "Round spectacles"), primitives=[])
    node_id = len(doc["nodes"])
    tx, ty, s = pose(k)[:3]
    a = (
        np.load(r / f"tex{k}.npz")
        if not neutral
        else dict(image=np.full((810, 1080, 3), 136, "u1"), weight=np.zeros((810, 1080), "f"))
    )
    image = a["image"].astype("f")
    w = a["weight"]
    L = lum(image)
    g = (np.sqrt((L + 5) / 255.0) - 0.13) * 1.15
    tex = rgb(np.dstack([np.maximum(g, 0) * 255.0, w * 255.0, L]))
    # Occlusion/face visibility is separate from texture coordinates. Back-facing
    # triangles and unobserved areas can be inspected with a neutral material.
    b = blank()
    for v, t, j, no in fixed(k)[:2]:
        draw(b, v * [s, -s, 1] + [tx, ty, 0], t, no, j)
    mesh["extras"] = dict(
        textureView=block(cv.imencode(".png", tex[:, :, ::-1])[1].tobytes()),
        frame=(235 if k == 2 else 250),
        actor=k,
    )
    count = 0
    for part, (v, t, j, no) in enumerate(fixed(k)):
        for mat in sorted(np.unique(j[t[:, 0]])):
            faces = t[j[t[:, 0]] == mat]
            ind, remap = np.unique(faces[:, :3], return_inverse=True)
            tri = remap.reshape(-1, 3)
            count += len(tri)
            pts = v[ind]
            N = no[ind]
            x = pts[:, 0] * s + tx
            y = ty - pts[:, 1] * s
            u = np.float32(x / 864.0)
            vv = np.float32(y / 648.0)
            screen = b[np.int32(y + 0.5).clip(0, 647), np.int32(x + 0.5).clip(0, 863), 0]
            valid = (
                ramp(7.0, 1.4, screen - pts[:, 2])
                * ramp(-0.06, 0.42, N[:, 2])
                * ramp(-44.0, -18.0, pts[:, 2])
                if mat != 23
                else ramp(8.0, 2.0, screen - pts[:, 2]) * ramp(0.09, 0.7, N[:, 2])
            )
            val = remap_points(g, u * 1080, vv * 810)
            m = remap_points(w, u * 1080, vv * 810)
            vis = valid * m
            color = (0.27 + 0.57 * sat(val)) * vis + 0.54 * (1 - vis)
            if mat == 19:
                color *= 0.48
            if mat == 5:
                from .anatomy import radius

                dr = radius(k, x, y) / s
                color *= (
                    0.23
                    + 0.37 * ramp(1.95, 2.52, dr)
                    - 0.21 * ramp(4.5, 5.4, dr)
                    + 0.56 * ramp(5.4, 6.1, dr)
                )
            if mat in (9, 16):
                color[:] = 1.0
                valid *= 0
            C = np.repeat(color[:, None], 3, axis=1) ** 1.79
            # Source camera coordinates and confidence stay available to the inspector.
            attr = dict(
                POSITION=acc(pts * 0.001, target=34962),
                NORMAL=acc(unit(N), target=34962),
                TEXCOORD_0=acc(np.c_[u, vv], target=34962),
                COLOR_0=acc(C, target=34962),
                _COVERAGE=acc(valid, target=34962),
            )
            triidx = acc(tri.ravel(), "<u4" if len(ind) > 65534 else "<u2", 34963)
            prim = dict(
                attributes=attr,
                indices=triidx,
                mode=4,
                material=1 if mat == 9 else 2 if mat == 16 else 0,
                extras=dict(tag=int(mat), edgeView=block(np.uint8(faces[:, 3]).tobytes())),
            )
            mesh["primitives"].append(prim)
    mesh["extras"]["faces"] = count
    doc["meshes"].append(mesh)
    timeline = track(k)[218 - 196 : 274 - 196]
    tracks = {"translation": [], "rotation": [], "scale": []}
    ax, ay, az = anchor[k]
    pivot = np.array([(ax - tx) / s, (ty - ay) / s, az])
    for x, y, size, yaw, pitch, roll in timeline:
        R = rot(pitch, yaw, roll)
        sc = size * s / 3.0
        shift = np.array([(x - 432) / 3, (324 - y) / 3, -1660.0 - (k - 2) * 380.0]) - sc * (
            R @ pivot
        )
        tracks["translation"].append((shift * 0.001).tolist())
        tracks["rotation"].append(Rotation.from_matrix(R).as_quat().tolist())
        tracks["scale"].append([sc] * 3)
    node = dict(mesh=len(doc["meshes"]) - 1, name=mesh["name"])
    for path, arr in tracks.items():
        node[path] = arr[235 - 218]
        ani["channels"].append(
            dict(sampler=len(ani["samplers"]), target=dict(node=node_id, path=path))
        )
        ani["samplers"].append(dict(input=times, output=acc(arr), interpolation="LINEAR"))
    doc["nodes"].append(node)
    doc["scenes"][0]["nodes"].append(node_id)
    print(k, count, len(data))


times = acc(np.arange(56) / 25.0)
ani = dict(name="Shot 04 · Frames 218–273", samplers=[], channels=[])
doc["animations"] = [ani]
for k in (2, 3):
    actor(k)
doc["cameras"].append(
    dict(type="orthographic", orthographic=dict(xmag=0.144, ymag=0.108, znear=0.05, zfar=4.0))
)
doc["nodes"].append(dict(name="4:3 film gate", camera=0))
doc["scenes"][0]["nodes"].append(2)
while len(data) % 4:
    data.append(0)
doc["buffers"].append(dict(byteLength=len(data)))
meta = json.dumps(doc, separators=(",", ":")).encode()
meta += b" " * ((-len(meta)) % 4)
glb = (
    struct.pack("<4sIIII", b"glTF", 2, 28 + len(meta) + len(data), len(meta), 0x4E4F534A)
    + meta
    + struct.pack("<II", len(data), 0x004E4942)
    + data
)
(Path(sys.argv[1])).write_bytes(glb)
