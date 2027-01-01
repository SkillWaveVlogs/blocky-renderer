"""Renders looping blocky-character animation clips with Blender (run: blender -b -P render_blocky.py).

Output: clips/<outfit>/<view>_<action>/0001.png ... (transparent PNG frames).
"""
import math
import os
import sys

import bpy
import numpy as np

OUT = os.environ.get("CLIPS_DIR", os.path.abspath("clips"))
WIDTH, HEIGHT = 720, 960
FPS = 24
SAMPLES = int(os.environ.get("SAMPLES", "12"))

OUTFITS = {
    # name: skin, shirt, pants, hair (None = bald), arms follow shirt?
    "redkid": ((1.0, 0.80, 0.62), (0.85, 0.12, 0.12), (0.15, 0.20, 0.45), (0.75, 0.18, 0.05), True),
    "noob": ((0.96, 0.80, 0.10), (0.05, 0.42, 0.85), (0.30, 0.65, 0.18), None, False),
    "grandma": ((0.95, 0.78, 0.66), (0.50, 0.25, 0.62), (0.35, 0.30, 0.40), (0.80, 0.80, 0.82), True),
    "cool": ((0.55, 0.36, 0.24), (0.08, 0.08, 0.10), (0.20, 0.35, 0.65), (0.06, 0.05, 0.05), True),
    "pink": ((1.0, 0.85, 0.75), (0.97, 0.97, 0.97), (0.95, 0.45, 0.70), (0.98, 0.55, 0.75), False),
    "hoodie": ((0.85, 0.62, 0.45), (0.15, 0.60, 0.30), (0.12, 0.12, 0.14), (0.35, 0.22, 0.10), True),
}

# action: (frames, views)
ACTIONS = {
    "idle": (48, ("front",)),
    "talk": (48, ("front",)),
    "walk": (24, ("front", "side")),
    "run": (16, ("front", "side")),
    "jump": (12, ("front", "side")),
    "fly": (24, ("front", "side")),
    "dance": (24, ("front",)),
    "fall": (16, ("front",)),
    "shake": (12, ("front",)),
}


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 3
    scene.render.film_transparent = True
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    return scene


def material(name, color, rough=0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    return mat


def face_material():
    size = 256
    pixels = np.zeros((size, size, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for cx in (88, 168):
        eye = ((xx - cx) / 14) ** 2 + ((yy - 100) / 26) ** 2 <= 1
        pixels[eye] = (0.02, 0.02, 0.02, 1)
    r = np.hypot(xx - 128, yy - 118)
    smile = (np.abs(r - 70) < 7) & (yy > 150) & (np.abs(xx - 128) < 62)
    pixels[smile] = (0.02, 0.02, 0.02, 1)
    image = bpy.data.images.new("face", size, size, alpha=True)
    image.pixels.foreach_set(np.flipud(pixels).ravel())
    image.pack()
    mat = bpy.data.materials.new("face")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes["Principled BSDF"]
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mat.node_tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    try:
        mat.blend_method = "BLEND"
    except Exception:
        pass
    return mat


def box(name, scale, location, mat, parent=None, bevel=0.06):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mod = obj.modifiers.new("bevel", "BEVEL")
    mod.width = bevel
    mod.segments = 3
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    attach(obj, parent)
    return obj


def pivot(name, location, parent=None):
    empty = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(empty)
    empty.location = location
    attach(empty, parent)
    return empty


def attach(child, parent):
    """Parent while keeping the child's current world position."""
    if parent is None:
        return
    bpy.context.view_layer.update()
    child.parent = parent
    child.matrix_parent_inverse = parent.matrix_world.inverted()


def build_character(outfit):
    skin, shirt, pants, hair, shirt_arms = OUTFITS[outfit]
    m_skin, m_shirt, m_pants = material("skin", skin), material("shirt", shirt), material("pants", pants)
    root = pivot("root", (0, 0, 0))
    body = pivot("body", (0, 0, 2.0), root)
    box("torso", (2, 1, 2), (0, 0, 3), m_shirt, body)
    neck = pivot("neck", (0, 0, 4.0), body)
    box("head", (1.2, 1.2, 1.2), (0, 0, 4.62), m_skin, neck, bevel=0.22)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, -0.615, 4.6), rotation=(math.pi / 2, 0, 0))
    face = bpy.context.active_object
    face.data.materials.append(face_material())
    attach(face, neck)
    if hair is not None:
        m_hair = material("hair", hair, 0.7)
        box("hair", (1.3, 1.3, 0.45), (0, 0.05, 5.15), m_hair, neck, bevel=0.15)
        box("hairback", (1.3, 0.35, 0.9), (0, 0.5, 4.75), m_hair, neck, bevel=0.12)
    arm_mat = m_shirt if shirt_arms else m_skin
    limbs = {}
    for side, x in (("L", 1.5), ("R", -1.5)):
        shoulder = pivot(f"shoulder{side}", (x, 0, 3.8), body)
        box(f"arm{side}", (1, 1, 2), (x, 0, 2.95), arm_mat, shoulder)
        limbs[f"arm{side}"] = shoulder
    for side, x in (("L", 0.5), ("R", -0.5)):
        hip = pivot(f"hip{side}", (x, 0, 2.0), root)
        box(f"leg{side}", (1, 1, 2), (x, 0, 1.0), m_pants, hip)
        limbs[f"leg{side}"] = hip
    return root, body, neck, limbs


def key_rot(obj, frame, x=0.0, y=0.0, z=0.0):
    obj.rotation_euler = (math.radians(x), math.radians(y), math.radians(z))
    obj.keyframe_insert("rotation_euler", frame=frame)


def animate(action, frames, body, neck, limbs):
    aL, aR, lL, lR = limbs["armL"], limbs["armR"], limbs["legL"], limbs["legR"]
    for f in range(1, frames + 2):
        p = 2 * math.pi * (f - 1) / frames
        s = math.sin(p)
        if action == "idle":
            key_rot(aL, f, x=3 * s, y=-3)
            key_rot(aR, f, x=-3 * s, y=3)
            key_rot(lL, f); key_rot(lR, f)
            key_rot(neck, f, z=4 * s)
            key_rot(body, f)
        elif action == "talk":
            key_rot(aL, f, x=4 * s)
            key_rot(aR, f, x=-55 - 20 * math.sin(2 * p), y=10)
            key_rot(lL, f); key_rot(lR, f)
            key_rot(neck, f, x=6 * math.sin(2 * p), z=6 * s)
            key_rot(body, f)
        elif action in ("walk", "run"):
            amp = 35 if action == "walk" else 60
            key_rot(aL, f, x=amp * s)
            key_rot(aR, f, x=-amp * s)
            key_rot(lL, f, x=-amp * s)
            key_rot(lR, f, x=amp * s)
            key_rot(body, f, x=0 if action == "walk" else -10)
            key_rot(neck, f)
        elif action == "jump":
            key_rot(aL, f, x=-170, y=-8)
            key_rot(aR, f, x=-170, y=8)
            key_rot(lL, f, x=-15 + 8 * s)
            key_rot(lR, f, x=15 - 8 * s)
            key_rot(body, f); key_rot(neck, f)
        elif action == "fly":
            key_rot(body, f, x=-35)
            key_rot(aL, f, x=-160 + 6 * s, y=-5)
            key_rot(aR, f, x=-160 + 6 * s, y=5)
            key_rot(lL, f, x=12 + 8 * s)
            key_rot(lR, f, x=12 - 8 * s)
            key_rot(neck, f, x=20)
        elif action == "dance":
            key_rot(body, f, z=20 * s)
            key_rot(aL, f, x=-150 * (0.5 + 0.5 * s), y=-15)
            key_rot(aR, f, x=-150 * (0.5 - 0.5 * s), y=15)
            key_rot(lL, f, x=15 * s)
            key_rot(lR, f, x=-15 * s)
            key_rot(neck, f, z=-10 * s)
        elif action == "fall":
            key_rot(aL, f, x=-150 + 40 * s, y=-20)
            key_rot(aR, f, x=-150 - 40 * s, y=20)
            key_rot(lL, f, x=25 * s)
            key_rot(lR, f, x=-25 * s)
            key_rot(body, f, y=8 * s); key_rot(neck, f)
        elif action == "shake":
            key_rot(body, f, z=6 * math.sin(3 * p), y=4 * math.sin(5 * p))
            key_rot(aL, f, x=-170, y=-8 + 6 * s)
            key_rot(aR, f, x=-170, y=8 - 6 * s)
            key_rot(lL, f); key_rot(lR, f)
            key_rot(neck, f, z=8 * math.sin(4 * p))
    for obj in (body, neck, aL, aR, lL, lR):
        if obj.animation_data and obj.animation_data.action:
            for curve in obj.animation_data.action.fcurves:
                for point in curve.keyframe_points:
                    point.interpolation = "LINEAR"


def setup_camera_and_light(view):
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 9.5
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    target = (0, 0, 2.9)
    angle = math.radians(-25 if view == "front" else 0)
    dist = 20
    cam.location = (target[0] - dist * math.sin(angle), target[1] - dist * math.cos(angle), target[2] + 2.5)
    direction = np.array(target) - np.array(cam.location)
    import mathutils
    cam.rotation_euler = mathutils.Vector(direction).to_track_quat("-Z", "Y").to_euler()
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.5
    sun_obj = bpy.data.objects.new("sun", sun)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(50), math.radians(-20), math.radians(-30))


def main():
    only = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    for outfit in OUTFITS:
        if only and outfit not in only:
            continue
        for action, (frames, views) in ACTIONS.items():
            for view in views:
                scene = reset_scene()
                root, body, neck, limbs = build_character(outfit)
                if view == "side":
                    root.rotation_euler = (0, 0, math.radians(90))  # face +X (screen right)
                animate(action, frames, body, neck, limbs)
                setup_camera_and_light(view)
                scene.frame_start, scene.frame_end = 1, frames
                folder = os.path.join(OUT, outfit, f"{view}_{action}")
                os.makedirs(folder, exist_ok=True)
                scene.render.filepath = os.path.join(folder, "")
                print(f"Rendering {outfit} {view} {action} ({frames} frames)", flush=True)
                bpy.ops.render.render(animation=True)


main()
