"""Build eleven editable Blender 5 scenes from the frozen draw lists."""

from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix

base = Path(__file__).parent
bpy.ops.wm.read_factory_settings(use_empty=True)
out = base / "Scenes.blend"
conv = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
mats = bpy.data.materials.new("Studio • Original vertex pigments")
mats.use_nodes = True
n = mats.node_tree.nodes.new("ShaderNodeVertexColor")
n.layer_name = "Pigment"
mats.node_tree.links.new(
    n.outputs[0], mats.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
)


def proto(v, t, name):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(v[:, :3], dtype="f").ravel())
    mesh.loops.add(len(t) * 3)
    mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(t[:, :3], dtype="i").ravel())
    mesh.polygons.add(len(t))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(t) * 3, 3, dtype="i"))
    mesh.polygons.foreach_set("use_smooth", np.full(len(t), True))
    mesh.update(calc_edges=True)
    pigment = mesh.color_attributes.new(name="Pigment", type="BYTE_COLOR", domain="POINT")
    rgba = np.ones((len(v), 4), "f")
    rgba[:, :3] = np.clip(v[:, 8:11], 0.002, 1.0) ** 2.15
    pigment.data.foreach_set("color", rgba.ravel())
    mesh.materials.append(mats)
    return mesh


titles = [
    (419, "Runner"),
    (116, "Glass tunnel"),
    (232, "Procession"),
    (283, "Patrol"),
    (493, "Auditorium"),
    (598, "Audience"),
    (822, "Centre aisle"),
    (1031, "Broadcast"),
    (1083, "Rotation"),
    (1107, "Release"),
    (1242, "After the flash"),
]
for i, (frame, title) in enumerate(titles):
    src = np.load(base / "snapshots" / ("%d.npz" % frame))
    scene = bpy.context.scene if i == 0 else bpy.data.scenes.new(title)
    scene.name = "%02d   /   %s   /   %04d" % (i + 1, title, frame)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 1080
    scene.render.fps = 25
    sh = scene.display.shading
    sh.color_type = "VERTEX"
    sh.show_cavity = True
    sh.cavity_type = "WORLD"
    scene.world = bpy.data.worlds.new(title + " • World")
    scene.world.color = (0.036, 0.046, 0.069)
    cam = bpy.data.cameras.new("35 mm • %s" % title)
    cam.lens = float(src["focal"])
    cam.clip_start = 0.015
    cam.clip_end = 125
    cam.shift_x = -float(src["offset"][0])
    cam.shift_y = 0.75 * float(src["offset"][1])
    c = bpy.data.objects.new("Camera • " + title, cam)
    scene.collection.objects.link(c)
    c.matrix_world = conv @ Matrix(src["cam"].tolist())
    scene.camera = c
    items = {}
    containers = {}
    for row in src["objects"]:
        k = int(row[0])
        if k not in items:
            v = src["v%d" % k]
            t = src["t%d" % k]
            tags = set(v[:, 3].astype(int))
            group = (
                "Scenery"
                if tags.intersection([7, 14, 20])
                else "Cast"
                if tags.intersection([3, 4, 5, 19])
                else "Wardrobe"
                if tags.intersection([1, 12, 13, 17])
                else "Props"
            )
            nm = (
                "Costume"
                if 17 in tags
                else "Speaker"
                if frame == 1031
                else "Runner • head"
                if 4 in tags
                else "Portrait"
                if 5 in tags
                else "Screen surface"
                if 11 in tags
                else "Anatomy"
                if 2 in tags
                else group
            )
            if group not in containers:
                containers[group] = bpy.data.collections.new("%02d  |  " % (i + 1) + group)
                scene.collection.children.link(containers[group])
            items[k] = (proto(v, t, nm), nm, containers[group])
        mesh, nm, group = items[k]
        o = bpy.data.objects.new(nm, mesh)
        group.objects.link(o)
        o.matrix_world = conv @ Matrix(row[1:].reshape(4, 4).tolist())
    scene["Film frame"] = frame
    print("Built", title, "objects", len(src["objects"]), flush=True)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.shading.type = "SOLID"
            space.shading.color_type = "VERTEX"
            space.shading.show_cavity = True
            space.shading.cavity_type = "WORLD"
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 10
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
