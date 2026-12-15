"""Headless Blender 5.3 verification renderer for CAD parts grid and assembly."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import mathutils

ROOT_DIR = Path("/home/ygtkula/Masaüstü/robotik_kol")
STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
OUT_DIR = ROOT_DIR / "docs" / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name: str, rgba: tuple[float, float, float, float], metallic: float = 0.05, roughness: float = 0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if rgba[3] < 0.99:
        bsdf.inputs["Alpha"].default_value = rgba[3]
    return mat


def setup_studio_lighting() -> None:
    # World light
    world = bpy.data.worlds.new("Studio")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.16, 0.18, 0.22, 1.0)
    bg.inputs["Strength"].default_value = 1.2

    # Key light
    bpy.ops.object.light_add(type="AREA", location=(0.65, -0.55, 0.85))
    key = bpy.context.active_object
    key.data.energy = 65.0
    key.data.size = 0.8
    key.rotation_euler = (math.radians(52), 0.0, math.radians(48))

    # Fill light
    bpy.ops.object.light_add(type="AREA", location=(-0.65, 0.45, 0.65))
    fill = bpy.context.active_object
    fill.data.energy = 35.0
    fill.data.size = 1.0
    fill.rotation_euler = (math.radians(60), 0.0, math.radians(-125))

    # Rim light
    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.75, 0.75))
    rim = bpy.context.active_object
    rim.data.energy = 45.0
    rim.data.size = 0.6
    rim.rotation_euler = (math.radians(-55), 0.0, 0.0)


def import_stl(path: Path, mat, scale: float = 0.001):
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = bpy.context.active_object
    obj.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return obj


def render_parts_grid() -> None:
    clear_scene()
    setup_studio_lighting()

    mat_pla = make_mat("PLA", (0.11, 0.12, 0.14, 1.0), metallic=0.05, roughness=0.42)
    mat_pla_alt = make_mat("PLA_Alt", (0.20, 0.22, 0.26, 1.0), metallic=0.08, roughness=0.38)
    mat_mg = make_mat("MG996R", (0.14, 0.14, 0.16, 1.0), metallic=0.1, roughness=0.35)
    mat_sg = make_mat("SG90", (0.10, 0.42, 0.90, 0.85), metallic=0.05, roughness=0.20)
    mat_alu = make_mat("Alu", (0.76, 0.78, 0.82, 1.0), metallic=0.85, roughness=0.25)

    # Light ground floor
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, -0.005))
    floor = bpy.context.active_object
    floor.data.materials.append(make_mat("Floor", (0.22, 0.24, 0.28, 1.0), 0.0, 0.75))

    grid_items = [
        ("p01_base_housing.stl", mat_pla, (-0.28, 0.18, 0.0)),
        ("p01b_base_bottom_plate.stl", mat_pla_alt, (-0.10, 0.18, 0.0)),
        ("p02_turntable_shoulder.stl", mat_pla, (0.08, 0.18, 0.0)),
        ("p03_upper_arm_truss.stl", mat_pla, (0.26, 0.18, 0.0)),
        ("p04_forearm_housing.stl", mat_pla, (-0.28, 0.0, 0.0)),
        ("p05_wrist_pitch_bracket.stl", mat_pla_alt, (-0.10, 0.0, 0.0)),
        ("p06_wrist_roll_carrier.stl", mat_pla_alt, (0.08, 0.0, 0.0)),
        ("p07_gripper_palm_base.stl", mat_pla, (0.26, 0.0, 0.0)),
        ("p07b_gripper_palm_cap.stl", mat_pla_alt, (-0.28, -0.18, 0.0)),
        ("p08_central_cam_hub.stl", mat_alu, (-0.10, -0.18, 0.0)),
        ("p09_finger_jaw.stl", mat_pla_alt, (0.08, -0.18, 0.0)),
        ("servo_mg996r.stl", mat_mg, (0.22, -0.18, 0.045)),
        ("servo_sg90.stl", mat_sg, (0.31, -0.18, 0.025)),
    ]

    for fname, mat, loc in grid_items:
        obj = import_stl(STL_DIR / fname, mat)
        if fname in ("p03_upper_arm_truss.stl", "p04_forearm_housing.stl"):
            obj.rotation_euler = (math.radians(90), 0.0, 0.0)
        obj.location = loc

    bpy.ops.object.camera_add(location=(0.02, -0.58, 0.56))
    cam = bpy.context.active_object
    direction = mathutils.Vector((0.02, 0.0, 0.02)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.filepath = str(OUT_DIR / "cad_parts_grid.png")
    bpy.ops.render.render(write_still=True)


def render_assembly_views() -> None:
    clear_scene()
    setup_studio_lighting()

    mat_pla = make_mat("PLA", (0.04, 0.045, 0.055, 1.0), metallic=0.05, roughness=0.45)
    mat_pla_alt = make_mat("PLA_Alt", (0.08, 0.09, 0.105, 1.0), metallic=0.08, roughness=0.40)
    mat_mg = make_mat("MG996R", (0.12, 0.12, 0.14, 1.0), metallic=0.1, roughness=0.35)
    mat_brass = make_mat("Brass", (0.80, 0.62, 0.24, 1.0), metallic=0.88, roughness=0.22)
    mat_alu = make_mat("Alu", (0.76, 0.78, 0.82, 1.0), metallic=0.88, roughness=0.24)
    mat_sg = make_mat("SG90", (0.08, 0.42, 0.90, 0.80), metallic=0.05, roughness=0.20)
    mat_white = make_mat("WhiteNylon", (0.92, 0.94, 0.96, 1.0), metallic=0.0, roughness=0.40)

    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.data.materials.append(make_mat("Desk", (0.20, 0.22, 0.25, 1.0), 0.0, 0.7))

    sys.path.insert(0, str(ROOT_DIR))
    from cad.parameters import (
        ARM_JOINTS,
        CAM_HUB_JOINT,
        FINGER_AZIMUTHS_DEG,
        FINGER_HINGE_RADIUS,
        FINGER_HINGE_Z,
        HOME_ARM_DEG,
        HOME_GRIP_DEG,
    )
    servo_mounts = json.loads((ROOT_DIR / "cad" / "export" / "servo_mounts.json").read_text())

    def _mat4_from_euler(pos_mm, rot_deg):
        loc = mathutils.Matrix.Translation(mathutils.Vector(pos_mm) * 0.001)
        rx = mathutils.Matrix.Rotation(math.radians(rot_deg[0]), 4, "X")
        ry = mathutils.Matrix.Rotation(math.radians(rot_deg[1]), 4, "Y")
        rz = mathutils.Matrix.Rotation(math.radians(rot_deg[2]), 4, "Z")
        return loc @ rz @ ry @ rx

    def _spawn(stl_name: str, mat, mat4):
        obj = import_stl(STL_DIR / stl_name, mat)
        obj.matrix_world = mat4
        return obj

    def _spawn_servos(lname: str, T_link):
        for m in servo_mounts.get(lname, []):
            Ts = T_link @ _mat4_from_euler(m["pos_mm"], m["rot_xyz_deg"])
            if m["type"] == "MG996R":
                _spawn("servo_mg996r_body.stl", mat_mg, Ts)
                _spawn("servo_mg996r_spline.stl", mat_brass, Ts)
                _spawn("servo_mg996r_horn.stl", mat_alu, Ts)
            else:
                _spawn("servo_sg90_body.stl", mat_sg, Ts)
                _spawn("servo_sg90_spline.stl", mat_white, Ts)
                _spawn("servo_sg90_horn.stl", mat_white, Ts)

    T = mathutils.Matrix.Identity(4)
    _spawn("p01_base_housing.stl", mat_pla, T)
    _spawn("p01b_base_bottom_plate.stl", mat_pla_alt, T)
    _spawn_servos("base_link", T)

    link_stls = [
        ("turntable_link", "p02_turntable_shoulder.stl", mat_pla),
        ("upper_arm_link", "p03_upper_arm_truss.stl", mat_pla),
        ("forearm_link", "p04_forearm_housing.stl", mat_pla),
        ("wrist_pitch_link", "p05_wrist_pitch_bracket.stl", mat_pla_alt),
        ("wrist_roll_link", "p06_wrist_roll_carrier.stl", mat_pla_alt),
        ("gripper_palm_link", "p07_gripper_palm_base.stl", mat_pla),
    ]
    for idx, (jdef, q_deg) in enumerate(zip(ARM_JOINTS, HOME_ARM_DEG)):
        lname, stl_name, mat = link_stls[idx]
        Tj = mathutils.Matrix.Translation(mathutils.Vector(jdef["xyz_mm"]) * 0.001)
        Rj = mathutils.Matrix.Rotation(math.radians(q_deg), 4, mathutils.Vector(jdef["axis"]))
        T = T @ Tj @ Rj
        _spawn(stl_name, mat, T)
        _spawn_servos(lname, T)

    _spawn("p07b_gripper_palm_cap.stl", mat_pla_alt, T @ mathutils.Matrix.Translation((0, 0, 0.014)))
    _spawn("p08_central_cam_hub.stl", mat_alu, T @ mathutils.Matrix.Translation(mathutils.Vector(CAM_HUB_JOINT["xyz_mm"]) * 0.001))

    for az_deg in FINGER_AZIMUTHS_DEG:
        az = math.radians(az_deg)
        Tf = (
            T
            @ mathutils.Matrix.Translation((FINGER_HINGE_RADIUS * math.cos(az) * 0.001, FINGER_HINGE_RADIUS * math.sin(az) * 0.001, FINGER_HINGE_Z * 0.001))
            @ mathutils.Matrix.Rotation(az, 4, "Z")
            @ mathutils.Matrix.Rotation(math.radians(HOME_GRIP_DEG), 4, mathutils.Vector((0, -1, 0)))
        )
        _spawn("p09_finger_jaw.stl", mat_pla_alt, Tf)

    bpy.ops.object.camera_add(location=(0.42, -0.36, 0.30))
    cam = bpy.context.active_object
    direction = mathutils.Vector((0.08, 0.0, 0.14)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.filepath = str(OUT_DIR / "cad_assembly_views.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render_parts_grid()
    render_assembly_views()
    print("[BLENDER] Saved cad_parts_grid.png and cad_assembly_views.png")
