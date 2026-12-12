import bpy, math, os, sys, random
from mathutils import Vector, Matrix
from pathlib import Path
from math import sin, cos, pi, radians

R = random.Random(1984)
base = Path(__file__).resolve().parent
out = base / "atrium"
out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.name = "01   /   BLOCK 14"
sc.render.engine = "CYCLES"
sc.render.resolution_x = 1440
sc.render.resolution_y = 1080
sc.render.resolution_percentage = 100
sc.render.fps = 25
sc.frame_start = 18
sc.frame_end = 105
sc.render.use_persistent_data = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_depth = "8"
sc.render.filepath = str(out) + "/atrium_"
sc.cycles.samples = 12
sc.cycles.max_bounces = 3
sc.cycles.transparent_max_bounces = 8
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.09
sc.cycles.use_denoising = True
sc.cycles.diffuse_bounces = 1
sc.cycles.glossy_bounces = 1
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = 0
sc.world = bpy.data.worlds.new("Industrial night")
sc.world.use_nodes = True
world = sc.world.node_tree.nodes.get("Background")
world.inputs["Color"].default_value = (0.061, 0.09, 0.15, 1)
world.inputs["Strength"].default_value = 0.19


def collection(name):
    global group
    group = bpy.data.collections.new(name)
    sc.collection.children.link(group)
    return group


collection("01   •   Superstructure")


def obj(name, data, loc=(0, 0, 0), mat=None, parent=None):
    o = bpy.data.objects.new(name, data)
    group.objects.link(o)
    o.parent = parent
    o.location = loc
    if mat and not data.materials:
        data.materials.append(mat)
    return o


def geo(name, v, f, loc=(0, 0, 0), mat=None, parent=None, sm=False):
    m = bpy.data.meshes.new(name)
    m.from_pydata(v, [], f)
    m.update()
    if sm:
        for a in m.polygons:
            a.use_smooth = True
    return obj(name, m, loc, mat, parent)


def box(name, loc, dim, m, bevel=0, parent=None):
    x, y, z = [a * 0.5 for a in dim]
    v = [
        (-x, -y, -z),
        (x, -y, -z),
        (x, y, -z),
        (-x, y, -z),
        (-x, -y, z),
        (x, -y, z),
        (x, y, z),
        (-x, y, z),
    ]
    f = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    o = geo(name, v, f, loc, m, parent)
    if bevel:
        mod = o.modifiers.new("Worn edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.harden_normals = True
    return o


def cyl(name, loc, r, h, m, n=48, axis="Y", parent=None, ends=True, arc=(0, 2 * pi)):
    v = []
    f = []
    for d in (-h / 2, h / 2):
        for j in range(n + 1):
            a = arc[0] + (arc[1] - arc[0]) * j / n
            u = r * cos(a)
            w = r * sin(a)
            v.append((u, d, w) if axis == "Y" else (u, w, d) if axis == "Z" else (d, u, w))
    s = n + 1
    for j in range(n):
        q = (j, j + s, j + 1 + s, j + 1)
        f.append(q if axis == "Y" else tuple(reversed(q)))
    if ends:
        f.extend([tuple(range(s)), tuple(reversed(range(s, s * 2)))])
    o = geo(name, v, f, loc, m, parent)
    for p in o.data.polygons[:n]:
        p.use_smooth = True
    return o


def mat(name, c, rough=0.64, metal=0, lamp=0, noise=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*c, 1)
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*c, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if lamp:
        p.inputs["Emission Color"].default_value = (*c, 1)
        p.inputs["Emission Strength"].default_value = lamp
    if noise:

        def node(k, x, y):
            n = t.nodes.new(k)
            n.location = x, y
            return n

        tex = node("ShaderNodeTexCoord", -1110, 280)
        a = node("ShaderNodeTexNoise", -860, 270)
        a.inputs["Scale"].default_value = noise
        a.inputs["Detail"].default_value = 6
        a.inputs["Roughness"].default_value = 0.73
        t.links.new(tex.outputs["Object"], a.inputs[0])
        r = node("ShaderNodeValToRGB", -580, 400)
        el = r.color_ramp.elements
        el[0].position = 0.29
        el[1].position = 0.7
        el[0].color = (*(x * 0.56 for x in c), 1)
        el[1].color = (*(x * 1.39 for x in c), 1)
        t.links.new(a.outputs["Fac"], r.inputs[0])
        t.links.new(r.outputs["Color"], p.inputs["Base Color"])
        b = node("ShaderNodeBump", -500, 90)
        b.inputs["Strength"].default_value = 0.26
        b.inputs["Distance"].default_value = 0.026
        t.links.new(a.outputs["Fac"], b.inputs["Height"])
        t.links.new(b.outputs["Normal"], p.inputs["Normal"])
    return m


concrete = mat("Rain-marked cast concrete", (0.036, 0.043, 0.058), 0.92, 0, 0, 1.27)
liner = mat("Carbon steel / pressed", (0.055, 0.077, 0.085), 0.64, 0.31, 0, 2.2)
tar = mat("Seam sealer", (0.009, 0.013, 0.021), 0.69, 0.18)
bright = mat("Aluminium trim", (0.37, 0.415, 0.48), 0.31, 0.72)
gray = mat("Blasted paint", (0.29, 0.335, 0.396), 0.81, 0.07, 0, 3.5)
band = mat("Joint collars", (0.09, 0.12, 0.15), 0.44, 0.67)
mail = mat("Grate", (0.16, 0.205, 0.265), 0.44, 0.52)
tube = mat("Cold cathode", (0.69, 0.81, 1), 0.3, 0, 3.6)
bb = mat("Broadcast phosphor", (0.095, 0.36, 0.93), 0.33, 0.25, 1.1)
amber = mat("Pilot lamp", (0.97, 0.18, 0.037), 0.28, 0, 2.3)
# Shell of a circular, ribbed shaft behind the bridge.
arc = (0.02, pi * 1.4)
cyl("Silo • recessed wall", (0, -6, 0), 23, 86, liner, 224, "Z", ends=False, arc=arc)
for i in range(-19, 12):
    z = i * 1.87
    cyl("Annular structural rib", (0, -6, z), 21.93, 1.32, liner, 210, "Z", ends=False, arc=arc)
    cyl("Annular channel", (0, -6, z + 0.61), 21.79, 0.09, concrete, 210, "Z", ends=False, arc=arc)
    cyl("Sliver of steel", (0, -6, z + 0.665), 21.77, 0.04, bright, 210, "Z", ends=False, arc=arc)
for j in range(12):
    a = j * pi / 12
    x = 21.63 * cos(a)
    y = -6 + 21.63 * sin(a)
    box("Vertical expansion joint", (x, y, -6), (0.065, 0.065, 55), tar, 0.02)
for j in range(-6, 4):
    z = j * 6.75 - 2.9
    box("Lift core / pour %02d" % j, (0.44, 3.59, z + 3.375), (11.25, 7.22, 6.722), concrete, 0.028)
    for x in [-4.25, -2.3, -0.35, 1.6, 3.55, 5.5]:
        for zz in [0.3, 3.34, 6.42]:
            cyl("Form tie", (x, -0.022, z + zz), 0.034, 0.022, tar, 10)
box("Core / sheer edge", (6.26, 3, 0), (0.57, 7, 62), liner, 0.06)
box("Edge channel", (-5.27, 2.7, 0), (0.23, 5.62, 63), tar, 0.02)
box("Core / lock", (0.4, -0.039, 3.846), (11.08, 0.02, 0.027), tar)
for x in (5.75, 5.84, 5.93, -5.05, -5):
    box("Conductors", (x, -0.04, 0), (0.026, 0.03, 62), band)


# Hand-drawn relief numerals.
def decal(poly, offset=0):
    import mathutils.geometry as geom

    v = [Vector((x, 0, z + 0.8)) for x, z in poly]
    fs = geom.tessellate_polygon([v])
    o = geo("Tower index / 14", v, fs, (0, -0.092 - offset, 0), gray)
    mod = o.modifiers.new("Cast thickness", "SOLIDIFY")
    mod.thickness = 0.025
    mod = o.modifiers.new("Chamfer", "BEVEL")
    mod.width = 0.014
    mod.segments = 2


decal(
    [
        (-2.07, 6.96),
        (-1.40, 7.37),
        (-0.95, 7.37),
        (-0.95, 4.03),
        (-1.59, 4.03),
        (-1.59, 6.56),
        (-2.07, 6.34),
    ]
)
decal(
    [
        (-0.53, 4.83),
        (-0.53, 5.38),
        (0.93, 7.37),
        (1.51, 7.37),
        (0.19, 5.38),
        (2.14, 5.38),
        (2.14, 4.83),
    ]
)
decal([(1.19, 4.03), (1.19, 7.37), (1.78, 7.37), (1.78, 4.03)], 0.04)
# Service junction and intake grille.
for r, y, d, m in [
    (1.83, -0.08, 0.22, tar),
    (1.75, -0.22, 0.31, band),
    (1.6, -0.31, 0.38, tar),
    (0.64, -0.13, 0.3, tar),
    (0.57, -0.25, 0.52, liner),
    (0.5, -0.55, 0.16, bright),
    (0.464, -0.62, 0.05, tar),
]:
    cyl("Port", (0, y, 0 if r > 1 else 2.63), r, d, m, 84)
for k in range(-5, 6):
    z = 0.074 * k
    box("Vent blade", (0, -0.66, 2.63 + z), (2 * (0.44**2 - z * z) ** 0.5, 0.049, 0.021), liner)
for k in range(26):
    a = k * 2 * pi / 26
    cyl("Rivet", (1.68 * cos(a), -0.385, 1.68 * sin(a)), 0.043, 0.12, bright, 8)
# Far elevated service crossing.
collection("02   •   Lower gallery")
for y in [-0.52, 0.52]:
    box("Service platform", (-10.5, 3.9 + y, -10.4), (30, 0.08, 0.38), liner)
    box("Handrail", (-10.5, 3.9 + y, -9.36), (30, 0.044, 0.044), bright)
    for i in range(31):
        box("Stanchion", (-24 + i, 3.9 + y, -9.84), (0.04, 0.04, 1.02), band)
box("Footway", (-10.5, 3.9, -10.33), (30, 1.05, 0.21), concrete)
for j in range(-3, 5):
    cyl("Steam riser", (-18 + j * 0.23, 3, 0), 0.065, 56, band, 24, "Z")
collection("03   •   Pressurised glass passage")
glass = bpy.data.materials.new("Tempered glass • grazing reflections")
glass.use_nodes = True
t = glass.node_tree
t.nodes.clear()


def gn(k, x, y):
    u = t.nodes.new(k)
    u.location = (x, y)
    return u


output = gn("ShaderNodeOutputMaterial", 480, 110)
mix = gn("ShaderNodeMixShader", 230, 140)
refl = gn("ShaderNodeBsdfAnisotropic", -60, 0)
refl.inputs["Color"].default_value = (0.73, 0.86, 1, 1)
refl.inputs["Roughness"].default_value = 0.17
tr = gn("ShaderNodeBsdfTransparent", -60, 140)
tr.inputs["Color"].default_value = (0.91, 0.946, 0.982, 1)
f = gn("ShaderNodeFresnel", -20, 330)
f.inputs["IOR"].default_value = 1.46
for src, d in [
    (tr, mix.inputs[1]),
    (refl, mix.inputs[2]),
    (f, mix.inputs[0]),
    (mix, output.inputs["Surface"]),
]:
    t.links.new(src.outputs[0], d)
cyl("Glazing", (0, -13, 0), 1.49, 26, glass, 112, ends=False)
cyl("Lower pan", (0, -13, 0), 1.48, 26, bright, 72, ends=False, arc=(pi * 1.193, pi * 1.807))
for j in range(13):
    y = -0.4 - 2.13 * j
    cyl("Glass seam", (0, y, 0), 1.504, 0.037, band, 112, ends=False)
    cyl("Seal", (0, y + 0.023, 0), 1.505, 0.01, bright, 112, ends=False)
for side in (-1, 1):
    cyl("Guide beam", (side * 1.41, -13, -0.5), 0.088, 26, bright, 28)
    cyl("Fluorescent strip", (side * 1.454, -13, -0.431), 0.048, 26, tube, 20)
    cyl("Window cap", (side * 1.31, -13, 0.72), 0.014, 26, bright, 12)
    box("Rail", (side * 0.85, -13, -0.96), (0.11, 26, 0.34), bright, 0.025)
    box("Sconce", (side * 0.91, -13, -0.8), (0.091, 26, 0.041), tube)
box("Deck", (0, -13, -1.08), (1.73, 26, 0.16), mail, 0.03)
for j in range(186):
    box("Metal slat", (0, -j * 0.14, -0.991), (1.69, 0.062, 0.018), liner)
for j in range(8):
    y = -0.99 - 3.32 * j
    box("Cathode monitor", (-1.067, y, 0.29), (0.45, 0.5, 0.422), tar, 0.062)
    box("Chrome bezel", (-1.067, y - 0.25, 0.30), (0.41, 0.048, 0.37), band, 0.024)
    box("Faceplate", (-1.067, y - 0.278, 0.31), (0.338, 0.034, 0.269), bb, 0.016)
    box("Screen highlight", (-1.08, y - 0.297, 0.33), (0.17, 0.01, 0.042), tube)
    box("Pilot", (-0.954, y - 0.295, 0.155), (0.021, 0.013, 0.013), amber)
    box("Bracket", (-1.28, y, 0.28), (0.36, 0.21, 0.14), band)
collection("04   •   Procession")
cloths = [
    mat(
        "Canvas / %02d" % i,
        (0.105 + i * 0.022, 0.136 + i * 0.022, 0.17 + i * 0.022),
        0.82,
        0,
        0,
        16,
    )
    for i in range(4)
]
boots = mat("Work boot", (0.032, 0.041, 0.056), 0.49)
skin = mat("Skin", (0.34, 0.237, 0.187), 0.5)
mask = mat("Respirator", (0.056, 0.069, 0.091), 0.42, 0.23)


def lathe(name, levels, loc, material, par, fold=0, n=14):
    v = []
    f = []
    for k, row in enumerate(levels):
        z, rx, ry, *ds = row
        y = ds[0] if ds else 0
        for j in range(n):
            a = j * 2 * pi / n
            e = 1 + fold * (R.random() - 0.45 + 0.4 * sin(a * 6 + z))
            v.append((rx * cos(a) * e, y + ry * sin(a) * e, z + (R.random() - 0.5) * 0.16 * fold))
            if k > 0:
                l = k * n + j
                next = k * n + (j + 1) % n
                f.append((l - n, next - n, next, l))
    f += [tuple(reversed(range(n))), tuple(range(len(v) - n, len(v)))]
    return geo(name, v, f, loc, material, par, True)


for i in range(30):
    unit = obj("Shift 14 / %02d" % (i + 1), None)
    unit.empty_display_size = 0.12
    xt = R.uniform(-0.026, 0.026)
    size = R.uniform(0.97, 1.055)
    unit.scale = (size, size, size)
    c = R.choice(cloths)
    ph = R.uniform(-0.18, 0.18) + 0.12 * i
    body = lathe(
        "Tunic",
        [
            (0.65, 0.204, 0.163),
            (0.674, 0.208, 0.163),
            (0.76, 0.199, 0.147),
            (0.9, 0.193, 0.156),
            (1, 0.179, 0.136),
            (1.09, 0.181, 0.133),
            (1.23, 0.188, 0.146),
            (1.35, 0.211, 0.141),
            (1.419, 0.245, 0.132),
            (1.48, 0.208, 0.12),
            (1.51, 0.12, 0.104),
        ],
        (0, 0, 0),
        c,
        unit,
        0.125,
        20,
    )
    lathe(
        "Hood",
        [
            (1.38, 0.18, 0.138, 0.07),
            (1.48, 0.209, 0.194, 0.048),
            (1.565, 0.156, 0.167, 0.051),
            (1.54, 0.101, 0.123, 0.02),
        ],
        (0, 0, 0),
        c,
        unit,
        0.08,
    )
    lathe(
        "Head",
        [
            (1.471, 0.058, 0.066),
            (1.548, 0.073, 0.081),
            (1.558, 0.067, 0.094, -0.025),
            (1.6, 0.095, 0.104, -0.022),
            (1.667, 0.105, 0.131),
            (1.721, 0.102, 0.126),
            (1.776, 0.071, 0.088),
            (1.798, 0.025, 0.038),
            (1.8, 0.01, 0.017),
        ],
        (0, -0.04, 0),
        skin,
        unit,
    )
    lathe(
        "Face mask",
        [
            (1.538, 0.039, 0.051, -0.009),
            (1.567, 0.078, 0.068, -0.01),
            (1.638, 0.1, 0.054),
            (1.665, 0.093, 0.039),
            (1.685, 0.067, 0.03),
        ],
        (0, -0.157, 0),
        mask,
        unit,
    )
    cyl("Filter", (0, -0.238, 1.578), 0.035, 0.056, band, 12, parent=unit)
    for side in (-1, 1):
        arm = lathe(
            "Sleeve",
            [
                (-0.655, 0.062, 0.07),
                (-0.58, 0.069, 0.089),
                (-0.497, 0.084, 0.082),
                (-0.38, 0.087, 0.105),
                (-0.333, 0.095, 0.087),
                (-0.206, 0.085, 0.094),
                (-0.104, 0.092, 0.108),
                (-0.014, 0.092, 0.127),
                (0.044, 0.051, 0.083),
            ],
            (0.232 * side, 0, 1.395),
            c,
            unit,
            0.16,
        )
        lathe(
            "Hand",
            [(-0.776, 0.024, 0.03), (-0.707, 0.049, 0.065), (-0.634, 0.04, 0.041)],
            (0, 0, 0),
            skin,
            arm,
        )
        leg = lathe(
            "Trouser",
            [
                (-0.79, 0.088, 0.103),
                (-0.765, 0.105, 0.104),
                (-0.717, 0.094, 0.097),
                (-0.65, 0.115, 0.105),
                (-0.528, 0.097, 0.105),
                (-0.448, 0.105, 0.129),
                (-0.351, 0.114, 0.111),
                (-0.28, 0.107, 0.109),
                (-0.14, 0.104, 0.129),
                (0, 0.105, 0.124),
            ],
            (0.112 * side, 0, 0.87),
            c,
            unit,
            0.153,
        )
        shoe = lathe(
            "Shoe",
            [
                (-0.878, 0.077, 0.154, -0.049),
                (-0.855, 0.084, 0.16, -0.049),
                (-0.802, 0.081, 0.152, -0.05),
                (-0.765, 0.075, 0.09),
                (-0.732, 0.062, 0.082),
            ],
            (0, 0, 0),
            boots,
            leg,
        )
        for fr in range(14, 111, 3):
            a = sin((fr - 20) * 0.206 + ph)
            arm.rotation_euler.x = -side * 0.105 * a - 0.03
            arm.keyframe_insert("rotation_euler", frame=fr, index=0)
            leg.rotation_euler.x = side * 0.296 * a
            leg.keyframe_insert("rotation_euler", frame=fr, index=0)
            shoe.rotation_euler.x = -side * 0.07 * a
            shoe.keyframe_insert("rotation_euler", frame=fr, index=0)
    for fr in range(14, 111, 3):
        a = (fr - 20) * 0.206 + ph
        unit.location = (
            xt + 0.016 * sin(a),
            1.185 - i * 0.727 - 0.038 * (fr - 18),
            -0.993 + 0.012 * cos(2 * a),
        )
        unit.rotation_euler.z = 0.026 * cos(a)
        unit.keyframe_insert("location", frame=fr)
        unit.keyframe_insert("rotation_euler", frame=fr, index=2)
collection("05   •   Lighting")


def area(name, loc, at, energy, size, c=(0.67, 0.79, 1), sizey=None):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.color = c
    data.shape = "RECTANGLE" if sizey else "DISK"
    data.size = size
    if sizey:
        data.size_y = sizey
    o = obj(name, data, loc)
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


area("Cloud light", (-6, -6, 13), (0, -2, 0), 615, 12, (0.63, 0.765, 1))
area("Back rim", (-4, -8, 3.1), (0, -8, 0), 1250, 3, (0.77, 0.86, 1), 19)
area("Floor return", (4, -9, -2.2), (0, -9, 0.04), 690, 2, (0.58, 0.69, 1), 17)
area("Ice / bottom of shaft", (7, -1, -14), (6, 0, 0), 1690, 8, (0.5, 0.62, 1))
area("Bridge / rim", (-10, 0, -4), (-12, 3.9, -10), 230, 6)
area("Wall wash", (11, 6, -7), (22, 1, 0), 2300, 10)
area("Numerals", (-1, -4.6, 6.6), (-0.3, 0, 6.3), 58, 3.6, (0.6, 0.74, 1))
collection("06   •   Crane")
cam = obj("Crane • 32 mm", bpy.data.cameras.new("Crane / film"))
sc.camera = cam
cam.data.lens = 32.5
cam.data.sensor_width = 36
cam.data.clip_end = 190
cam.data.clip_start = 0.16
for i in [18, 30, 52, 76, 90, 105]:
    t = (i - 51) / 60
    a = radians(32 + t * 1.65)
    p = radians(30 + t * 0.35)
    u = Vector((cos(a), sin(a), 0))
    v = Vector((-sin(a) * sin(p), cos(a) * sin(p), cos(p)))
    d = Vector((-sin(a) * cos(p), cos(a) * cos(p), -sin(p)))
    cam.location = -((25.1 - 2.4 * t) * d + (4.52 - 0.465 * t) * u + (1.12 + 3.37 * t) * v)
    cam.rotation_euler = Matrix((u, v, -d)).transposed().to_euler()
    cam.keyframe_insert("location", frame=i)
    cam.keyframe_insert("rotation_euler", frame=i)
sc.frame_set(51)
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.42
sc.render.film_transparent = False
sc.cycles.device = "GPU"
sc.render.filepath = "//frames/block14_"
bpy.ops.wm.save_as_mainfile(filepath=str(base / "Block14.blend"), compress=True)
