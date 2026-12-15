"""Reusable headless Blender 5.3 Cycles multi-view studio renderer for RK6-3F v2 stages.

Always pass absolute paths and invoke via:
flatpak run --command=blender org.blender.Blender --background --python \
    /home/ygtkula/Masaüstü/robotik_kol/tests/render_stage.py -- --stage 1
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import mathutils

ROOT_DIR = Path("/home/ygtkula/Masaüstü/robotik_kol")
STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
OUT_DIR = ROOT_DIR / "docs" / "renders" / "v2"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.05,
    roughness: float = 0.40,
    coat: float = 0.0,
    specular_ior: float = 0.50,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def build_palette() -> dict[str, object]:
    """Build PBR material palette matched to RK6-3F_Kinematik.html."""
    return {
        "pla_charcoal": make_mat(
            "PLA_Charcoal", (0.022, 0.028, 0.038, 1.0), metallic=0.08, roughness=0.38, coat=0.05, specular_ior=0.28
        ),
        "pla_graph": make_mat(
            "PLA_Graph", (0.038, 0.048, 0.064, 1.0), metallic=0.22, roughness=0.32, specular_ior=0.32
        ),
        "pla_bottom": make_mat(
            "PLA_Bottom", (0.032, 0.040, 0.054, 1.0), metallic=0.14, roughness=0.36, specular_ior=0.30
        ),
        "nickel_bolt": make_mat("Nickel_Bolt", (0.68, 0.72, 0.76, 1.0), metallic=0.90, roughness=0.18),
        "steel_washer": make_mat("Steel_Washer", (0.34, 0.38, 0.42, 1.0), metallic=0.88, roughness=0.22),
        "dark_metal": make_mat("Dark_Metal", (0.052, 0.066, 0.088, 1.0), metallic=0.80, roughness=0.26),
        "socket_dark": make_mat("Socket_Dark", (0.004, 0.005, 0.008, 1.0), metallic=0.02, roughness=0.55),
        "brass_gold": make_mat("Brass_Gold", (0.76, 0.44, 0.11, 1.0), metallic=0.82, roughness=0.22),
        "mg996r_body": make_mat("MG996R_Body", (0.010, 0.013, 0.018, 1.0), metallic=0.06, roughness=0.42, specular_ior=0.25),
        "mg996r_label": make_mat("MG996R_Label", (0.78, 0.56, 0.10, 1.0), metallic=0.22, roughness=0.32),
        "sg90_blue": make_mat("SG90_Blue", (0.008, 0.093, 0.571, 1.0), metallic=0.18, roughness=0.24, coat=0.15),
        "sg90_navy": make_mat("SG90_Navy", (0.004, 0.040, 0.287, 1.0), metallic=0.14, roughness=0.28),
        "ivory_horn": make_mat("Ivory_Horn", (0.78, 0.77, 0.67, 1.0), metallic=0.06, roughness=0.38),
        "wire_brown": make_mat("Wire_Brown", (0.133, 0.032, 0.019, 1.0), metallic=0.04, roughness=0.35),
        "wire_red": make_mat("Wire_Red", (0.571, 0.030, 0.013, 1.0), metallic=0.06, roughness=0.35),
        "wire_orange": make_mat("Wire_Orange", (0.973, 0.242, 0.009, 1.0), metallic=0.05, roughness=0.35),
        "rubber_pad": make_mat("Rubber_Pad", (0.012, 0.014, 0.017, 1.0), metallic=0.02, roughness=0.74, specular_ior=0.22),
        "rubber_tread": make_mat("Rubber_Tread", (0.042, 0.052, 0.064, 1.0), metallic=0.05, roughness=0.58, specular_ior=0.25),
        "prop_red": make_mat("Prop_Red", (0.75, 0.09, 0.08, 1.0), metallic=0.04, roughness=0.32),
    }


def setup_studio() -> None:
    world = bpy.data.worlds.new("RK6_Studio")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")
    cam_bg = nt.nodes.new("ShaderNodeBackground")
    env_bg = nt.nodes.new("ShaderNodeBackground")

    cam_bg.inputs["Color"].default_value = (0.80, 0.84, 0.86, 1.0)
    cam_bg.inputs["Strength"].default_value = 0.95
    env_bg.inputs["Color"].default_value = (0.14, 0.17, 0.21, 1.0)
    env_bg.inputs["Strength"].default_value = 0.32

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(env_bg.outputs["Background"], mix.inputs[1])
    nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    # Matte light studio floor
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.data.materials.append(make_mat("StudioFloor", (0.74, 0.78, 0.81, 1.0), metallic=0.0, roughness=0.88, specular_ior=0.20))

    # 3-point softbox lighting
    def add_area(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], energy: float, size: float, color=(1.0, 1.0, 1.0)):
        bpy.ops.object.light_add(type="AREA", location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.data.energy = energy
        obj.data.size = size
        obj.data.color = color
        direction = mathutils.Vector(target) - obj.location
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area("KeyLight", (0.30, -0.35, 0.45), (0.0, 0.0, 0.03), energy=26.0, size=0.35, color=(1.0, 0.98, 0.95))
    add_area("FillLight", (-0.38, -0.22, 0.34), (0.0, 0.0, 0.03), energy=12.0, size=0.50, color=(0.90, 0.95, 1.0))
    add_area("RimLight", (-0.10, 0.40, 0.38), (0.0, 0.0, 0.03), energy=26.0, size=0.35, color=(0.98, 0.99, 1.0))


def configure_cycles(res_x: int = 900, res_y: int = 700, samples: int = 40) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.view_settings.view_transform = "AgX" if hasattr(scene.view_settings, "view_transform") else "Filmic"


def import_stl(path: Path, mat, scale: float = 0.001, name: str | None = None):
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = bpy.context.active_object
    if name:
        obj.name = name
    obj.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
    es.split_angle = math.radians(24.0)
    es.use_edge_angle = True
    wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    wn.weight = 100
    wn.keep_sharp = True
    if hasattr(obj, "cycles") and hasattr(obj.cycles, "shadow_terminator_offset"):
        obj.cycles.shadow_terminator_offset = 0.05
    return obj


def set_camera(loc: tuple[float, float, float], target: tuple[float, float, float], lens_mm: float = 55.0) -> None:
    cam = bpy.context.scene.camera
    if cam is None:
        bpy.ops.object.camera_add(location=loc)
        cam = bpy.context.active_object
        bpy.context.scene.camera = cam
    cam.location = loc
    cam.data.lens = lens_mm
    direction = mathutils.Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_to(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def render_stage1() -> None:
    panel_dir = OUT_DIR / "stage01_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panels 1-3: Assembled P01 + P01b + Stage 1 hardware + S1 MG996R
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    import_stl(V2_STL_DIR / "p01_base_housing.stl", pal["pla_charcoal"], name="p01")
    import_stl(V2_STL_DIR / "p01b_base_bottom_plate.stl", pal["pla_bottom"], name="p01b")
    import_stl(V2_STL_DIR / "hw_p01_washers.stl", pal["steel_washer"], name="washers")
    import_stl(V2_STL_DIR / "hw_p01_bolts.stl", pal["nickel_bolt"], name="bolts")
    import_stl(V2_STL_DIR / "hw_p01_sockets.stl", pal["socket_dark"], name="sockets")
    import_stl(V2_STL_DIR / "hw_p01_bearing_seat.stl", pal["dark_metal"], name="bearing_seat")
    import_stl(V2_STL_DIR / "hw_p01_bearing_race.stl", pal["steel_washer"], name="bearing_race")

    # S1_MG996R mounted inside P01 (pos=[0, 0, 46.5] mm)
    for sub, mat_key in (("body", "mg996r_body"), ("spline", "brass_gold"), ("label", "mg996r_label")):
        sobj = import_stl(STL_DIR / f"servo_mg996r_{sub}.stl", pal[mat_key], name=f"s1_{sub}")
        sobj.location = (0.0, 0.0, 0.0465)

    # Panel 1: Hero 3/4 Isometric
    set_camera((0.175, -0.175, 0.125), (0.0, 0.0, 0.024), lens_mm=55.0)
    render_to(panel_dir / "p1_iso.png")

    # Panel 2: Front-Side Vent & Seam Detail
    set_camera((0.080, -0.205, 0.046), (0.0, 0.0, 0.024), lens_mm=60.0)
    render_to(panel_dir / "p2_front.png")

    # Panel 3: Top-Down Layout
    set_camera((0.0, -0.022, 0.255), (0.0, 0.0, 0.025), lens_mm=55.0)
    render_to(panel_dir / "p3_top.png")

    # Panel 4: Underside Interior & Exploded Fit
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    # Inverted p01_base_housing so z=3.5 open underside faces UP at z=0.045, and top deck sits at z=0
    p01_inv = import_stl(V2_STL_DIR / "p01_base_housing.stl", pal["pla_charcoal"], name="p01_inv")
    p01_inv.rotation_euler = (math.radians(180.0), 0.0, 0.0)
    p01_inv.location = (-0.072, 0.015, 0.0485)

    # MG996R standing upright next to housing showing scale & mount orientation
    for sub, mat_key in (("body", "mg996r_body"), ("spline", "brass_gold"), ("label", "mg996r_label")):
        sobj = import_stl(STL_DIR / f"servo_mg996r_{sub}.stl", pal[mat_key], name=f"s1_{sub}")
        sobj.location = (0.010, -0.055, 0.043)

    # Inverted p01b_base_bottom_plate showing underside 6 hex nut traps & 4 rubber-foot recesses
    p01b_inv = import_stl(V2_STL_DIR / "p01b_base_bottom_plate.stl", pal["pla_bottom"], name="p01b_inv")
    p01b_inv.rotation_euler = (math.radians(180.0), 0.0, 0.0)
    p01b_inv.location = (0.074, 0.015, 0.0035)

    set_camera((0.0, -0.36, 0.29), (0.0, 0.005, 0.018), lens_mm=48.0)
    render_to(panel_dir / "p4_underside.png")


def _spawn_stage1(pal: dict[str, object], z_offset: float = 0.0) -> None:
    for fname, mat_key in (
        ("p01_base_housing.stl", "pla_charcoal"),
        ("p01b_base_bottom_plate.stl", "pla_bottom"),
        ("hw_p01_washers.stl", "steel_washer"),
        ("hw_p01_bolts.stl", "nickel_bolt"),
        ("hw_p01_sockets.stl", "socket_dark"),
        ("hw_p01_bearing_seat.stl", "dark_metal"),
        ("hw_p01_bearing_race.stl", "steel_washer"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.location = (0.0, 0.0, z_offset)

    for sub, mat_key in (("body", "mg996r_body"), ("spline", "brass_gold"), ("label", "mg996r_label")):
        sobj = import_stl(STL_DIR / f"servo_mg996r_{sub}.stl", pal[mat_key])
        sobj.location = (0.0, 0.0, 0.0465 + z_offset)


def _spawn_stage2(pal: dict[str, object], z_offset: float = 0.0) -> None:
    for fname, mat_key in (
        ("p02_turntable_shoulder.stl", "pla_charcoal"),
        ("hw_p02_trim_ring.stl", "pla_graph"),
        ("hw_p02_hub_discs.stl", "pla_graph"),
        ("hw_p02_hub_rings.stl", "steel_washer"),
        ("hw_p02_brass_bushings.stl", "brass_gold"),
        ("hw_p02_shaft.stl", "dark_metal"),
        ("hw_p02_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p02_bolts_dark.stl", "dark_metal"),
        ("hw_p02_washers.stl", "steel_washer"),
        ("hw_p02_sockets.stl", "socket_dark"),
        ("hw_p02_wire_brown.stl", "wire_brown"),
        ("hw_p02_wire_red.stl", "wire_red"),
        ("hw_p02_wire_orange.stl", "wire_orange"),
        ("hw_p02_s2_body.stl", "mg996r_body"),
        ("hw_p02_s2_trim.stl", "steel_washer"),
        ("hw_p02_s2_label_gold.stl", "mg996r_label"),
        ("hw_p02_s2_label_black.stl", "socket_dark"),
        ("hw_p02_s2_spline.stl", "brass_gold"),
        ("hw_p02_s2_horn.stl", "steel_washer"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.location = (0.0, 0.0, z_offset)


def render_stage2() -> None:
    panel_dir = OUT_DIR / "stage02_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panels 1 & 2: Standalone P02 + coaxial shoulder hub hardware
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage2(pal, z_offset=0.0)

    # Panel 1: Hero 3/4 Isometric
    set_camera((0.155, -0.155, 0.115), (0.0, 0.0, 0.027), lens_mm=58.0)
    render_to(panel_dir / "p1_iso.png")

    # Panel 2: Coaxial Shoulder Hub Close-Up
    set_camera((0.065, -0.135, 0.058), (0.0, 0.0, 0.032), lens_mm=62.0)
    render_to(panel_dir / "p2_hub_closeup.png")

    # Panel 3: Stacked Assembly Check (Stage 1 + Stage 2 at J1 Z=50 mm)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage1(pal, z_offset=0.0)
    _spawn_stage2(pal, z_offset=0.050)
    set_camera((0.215, -0.215, 0.165), (0.0, 0.0, 0.048), lens_mm=55.0)
    render_to(panel_dir / "p3_stacked.png")

    # Panel 4: Printability & Underside Detail (Left: rotated 35 deg upright; Right: inverted showing horn recess & holes)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    p02_up = import_stl(V2_STL_DIR / "p02_turntable_shoulder.stl", pal["pla_charcoal"], name="p02_up")
    p02_up.rotation_euler = (0.0, 0.0, math.radians(35.0))
    p02_up.location = (-0.058, 0.0, 0.0)

    p02_inv = import_stl(V2_STL_DIR / "p02_turntable_shoulder.stl", pal["pla_charcoal"], name="p02_inv")
    p02_inv.rotation_euler = (math.radians(180.0), 0.0, math.radians(-20.0))
    p02_inv.location = (0.058, 0.0, 0.055)

    set_camera((0.0, -0.26, 0.21), (0.0, 0.0, 0.026), lens_mm=50.0)
    render_to(panel_dir / "p4_underside.png")


def _spawn_stage3(pal: dict[str, object], mat4: mathutils.Matrix) -> None:
    for fname, mat_key in (
        ("p03_upper_arm_truss.stl", "pla_charcoal"),
        ("hw_p03_hub_discs.stl", "pla_graph"),
        ("hw_p03_hub_rings.stl", "steel_washer"),
        ("hw_p03_brass_bushings.stl", "brass_gold"),
        ("hw_p03_shaft.stl", "dark_metal"),
        ("hw_p03_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p03_bolts_dark.stl", "dark_metal"),
        ("hw_p03_washers.stl", "steel_washer"),
        ("hw_p03_sockets.stl", "socket_dark"),
        ("hw_p03_wire_brown.stl", "wire_brown"),
        ("hw_p03_wire_red.stl", "wire_red"),
        ("hw_p03_wire_orange.stl", "wire_orange"),
        ("hw_p03_s3_body.stl", "mg996r_body"),
        ("hw_p03_s3_trim.stl", "steel_washer"),
        ("hw_p03_s3_label_gold.stl", "mg996r_label"),
        ("hw_p03_s3_label_black.stl", "socket_dark"),
        ("hw_p03_s3_spline.stl", "brass_gold"),
        ("hw_p03_s3_horn.stl", "steel_washer"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = mat4


def render_stage3() -> None:
    panel_dir = OUT_DIR / "stage03_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panels 1 & 2: Standalone P03 + J3 elbow hub hardware resting on floor (J2 Z=18 mm)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    T_stand = mathutils.Matrix.Translation((0.0, 0.0, 0.018))
    _spawn_stage3(pal, T_stand)

    # Panel 1: Hero 3/4 Isometric
    set_camera((0.205, -0.225, 0.155), (0.0, 0.0, 0.082), lens_mm=55.0)
    render_to(panel_dir / "p1_iso.png")

    # Panel 2: Warren Truss & Coaxial J3 Elbow Hub Close-Up
    set_camera((0.095, -0.155, 0.165), (0.0, 0.0, 0.125), lens_mm=60.0)
    render_to(panel_dir / "p2_elbow_closeup.png")

    # Panel 3: Stacked 3-Stage Assembly Check (P01 + P02 + P03 @ HOME J2=+28 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage1(pal, z_offset=0.0)
    _spawn_stage2(pal, z_offset=0.050)
    T_j2 = mathutils.Matrix.Translation((0.0, 0.0, 0.088)) @ mathutils.Matrix.Rotation(math.radians(28.0), 4, "Y")
    _spawn_stage3(pal, T_j2)
    set_camera((0.30, -0.29, 0.23), (0.025, 0.0, 0.115), lens_mm=55.0)
    render_to(panel_dir / "p3_stacked_home.png")

    # Panel 4: Printability, J2 Coupling Pocket & Flared Elbow Gap Detail
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    p03_left = import_stl(V2_STL_DIR / "p03_upper_arm_truss.stl", pal["pla_charcoal"], name="p03_left")
    p03_left.matrix_world = (
        mathutils.Matrix.Translation((-0.052, 0.0, 0.018))
        @ mathutils.Matrix.Rotation(math.radians(-18.0), 4, "Z")
    )

    p03_right = import_stl(V2_STL_DIR / "p03_upper_arm_truss.stl", pal["pla_charcoal"], name="p03_right")
    p03_right.matrix_world = (
        mathutils.Matrix.Translation((0.052, 0.0, 0.018))
        @ mathutils.Matrix.Rotation(math.radians(135.0), 4, "Z")
    )

    set_camera((0.0, -0.34, 0.19), (0.0, 0.0, 0.082), lens_mm=50.0)
    render_to(panel_dir / "p4_truss_detail.png")


def _spawn_stage4(pal: dict[str, object], mat4: mathutils.Matrix) -> None:
    for fname, mat_key in (
        ("p04_forearm_housing.stl", "pla_charcoal"),
        ("hw_p04_elbow_bushing.stl", "steel_washer"),
        ("hw_p04_bolts_dark.stl", "dark_metal"),
        ("hw_p04_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p04_washers.stl", "steel_washer"),
        ("hw_p04_sockets.stl", "socket_dark"),
        ("hw_p04_wire_brown.stl", "wire_brown"),
        ("hw_p04_wire_red.stl", "wire_red"),
        ("hw_p04_wire_orange.stl", "wire_orange"),
        ("hw_p04_s4_blue.stl", "sg90_blue"),
        ("hw_p04_s4_navy.stl", "sg90_navy"),
        ("hw_p04_s4_label_gold.stl", "mg996r_label"),
        ("hw_p04_s4_label_black.stl", "socket_dark"),
        ("hw_p04_s4_spline.stl", "brass_gold"),
        ("hw_p04_s4_horn.stl", "ivory_horn"),
        ("hw_p04_s4_bearing.stl", "steel_washer"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = mat4


def render_stage4() -> None:
    panel_dir = OUT_DIR / "stage04_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panels 1 & 2: Standalone P04 horizontal (+X) with S4_SG90 & 3-wire ribbon
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    T_horiz = mathutils.Matrix.Translation((0.0, 0.0, 0.018)) @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Y")
    _spawn_stage4(pal, T_horiz)

    # Panel 1: Hero 3/4 Isometric
    set_camera((0.075, -0.175, 0.105), (0.035, 0.0, 0.018), lens_mm=55.0)
    render_to(panel_dir / "p1_iso.png")

    # Panel 2: Cooling Vents, 3-Wire Ribbon & Inline Blue S4_SG90 Close-Up
    set_camera((0.088, -0.118, 0.054), (0.052, 0.0, 0.018), lens_mm=58.0)
    render_to(panel_dir / "p2_sg90_closeup.png")

    # Panel 3: Stacked 4-Stage Assembly Check (P01..P04 @ HOME J2=+28 deg, J3=+68 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage1(pal, z_offset=0.0)
    _spawn_stage2(pal, z_offset=0.050)
    T_j2 = mathutils.Matrix.Translation((0.0, 0.0, 0.088)) @ mathutils.Matrix.Rotation(math.radians(28.0), 4, "Y")
    _spawn_stage3(pal, T_j2)
    T_j3 = T_j2 @ mathutils.Matrix.Translation((0.0, 0.0, 0.115)) @ mathutils.Matrix.Rotation(math.radians(68.0), 4, "Y")
    _spawn_stage4(pal, T_j3)
    set_camera((0.36, -0.34, 0.27), (0.065, 0.0, 0.120), lens_mm=52.0)
    render_to(panel_dir / "p3_stacked_home.png")

    # Panel 4: Raw Printable P04 Detail (Elbow Bore, Vents, Ribbon Port & Open SG90 Cradle)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    p04_left = import_stl(V2_STL_DIR / "p04_forearm_housing.stl", pal["pla_charcoal"], name="p04_left")
    p04_left.matrix_world = (
        mathutils.Matrix.Translation((-0.072, 0.0, 0.018))
        @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Y")
    )

    p04_right = import_stl(V2_STL_DIR / "p04_forearm_housing.stl", pal["pla_charcoal"], name="p04_right")
    p04_right.matrix_world = (
        mathutils.Matrix.Translation((0.055, 0.0, 0.018))
        @ mathutils.Matrix.Rotation(math.radians(140.0), 4, "Z")
    )

    set_camera((0.0, -0.26, 0.17), (0.0, 0.0, 0.042), lens_mm=50.0)
    render_to(panel_dir / "p4_printability.png")


def _spawn_stage5_p05(pal: dict[str, object], mat4: mathutils.Matrix) -> None:
    for fname, mat_key in (
        ("p05_wrist_pitch_bracket.stl", "pla_charcoal"),
        ("hw_p05_s5_blue.stl", "sg90_blue"),
        ("hw_p05_s5_navy.stl", "sg90_navy"),
        ("hw_p05_s5_caps_blue.stl", "sg90_blue"),
        ("hw_p05_s5_brass_rings.stl", "brass_gold"),
        ("hw_p05_s5_shaft.stl", "dark_metal"),
        ("hw_p05_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p05_bolts_steel.stl", "steel_washer"),
        ("hw_p05_washers.stl", "steel_washer"),
        ("hw_p05_sockets.stl", "socket_dark"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = mat4


def _spawn_stage5_p06(pal: dict[str, object], mat4: mathutils.Matrix) -> None:
    for fname, mat_key in (
        ("p06_wrist_roll_carrier.stl", "pla_charcoal"),
        ("hw_p06_flange.stl", "pla_graph"),
        ("hw_p06_bearing_ring.stl", "steel_washer"),
        ("hw_p06_horn.stl", "ivory_horn"),
        ("hw_p06_carrier_disc.stl", "dark_metal"),
        ("hw_p06_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p06_washers.stl", "steel_washer"),
        ("hw_p06_sockets.stl", "socket_dark"),
        ("hw_p06_s6_blue.stl", "sg90_blue"),
        ("hw_p06_s6_navy.stl", "sg90_navy"),
        ("hw_p06_s6_label_gold.stl", "mg996r_label"),
        ("hw_p06_s6_label_black.stl", "socket_dark"),
        ("hw_p06_s6_spline.stl", "brass_gold"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = mat4


def render_stage5() -> None:
    panel_dir = OUT_DIR / "stage05_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panel 1: Hero 3/4 Isometric of assembled Wrist Module (P05 horiz @ Z=35.5mm, P06 pitched +84 deg down)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    T_p05_horiz = mathutils.Matrix.Translation((0.0, 0.0, 0.0355)) @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Y")
    T_p06_down = T_p05_horiz @ mathutils.Matrix.Translation((0.0, 0.0, 0.034)) @ mathutils.Matrix.Rotation(math.radians(84.0), 4, "Y")
    _spawn_stage5_p05(pal, T_p05_horiz)
    _spawn_stage5_p06(pal, T_p06_down)
    set_camera((0.095, -0.140, 0.082), (0.022, 0.0, 0.028), lens_mm=58.0)
    render_to(panel_dir / "p1_iso.png")

    # Panel 2: Close-Up of P05 Blue J5 Hub, Oval Window & P06 Vertical S6 + Stepped Flange
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage5_p05(pal, mathutils.Matrix.Identity(4))
    T_p06_tilt = mathutils.Matrix.Translation((0.0, 0.0, 0.034)) @ mathutils.Matrix.Rotation(math.radians(35.0), 4, "Y")
    _spawn_stage5_p06(pal, T_p06_tilt)
    set_camera((0.068, -0.108, 0.072), (0.010, 0.0, 0.036), lens_mm=58.0)
    render_to(panel_dir / "p2_closeup.png")

    # Panel 3: Stacked 5-Stage Assembly Check (P01..P06 @ HOME J2=+28, J3=+68, J5=+84)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage1(pal, z_offset=0.0)
    _spawn_stage2(pal, z_offset=0.050)
    T_j2 = mathutils.Matrix.Translation((0.0, 0.0, 0.088)) @ mathutils.Matrix.Rotation(math.radians(28.0), 4, "Y")
    _spawn_stage3(pal, T_j2)
    T_j3 = T_j2 @ mathutils.Matrix.Translation((0.0, 0.0, 0.115)) @ mathutils.Matrix.Rotation(math.radians(68.0), 4, "Y")
    _spawn_stage4(pal, T_j3)
    T_j4 = T_j3 @ mathutils.Matrix.Translation((0.0, 0.0, 0.086))
    _spawn_stage5_p05(pal, T_j4)
    T_j5 = T_j4 @ mathutils.Matrix.Translation((0.0, 0.0, 0.034)) @ mathutils.Matrix.Rotation(math.radians(84.0), 4, "Y")
    _spawn_stage5_p06(pal, T_j5)
    set_camera((0.40, -0.36, 0.28), (0.085, 0.0, 0.125), lens_mm=52.0)
    render_to(panel_dir / "p3_stacked_home.png")

    # Panel 4: Raw Printable P05 & P06 Trio (Upright P05, Inverted P05 horn pocket, Upright P06)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    p05_up = import_stl(V2_STL_DIR / "p05_wrist_pitch_bracket.stl", pal["pla_charcoal"], name="p05_up")
    p05_up.matrix_world = mathutils.Matrix.Translation((-0.052, 0.0, 0.0)) @ mathutils.Matrix.Rotation(math.radians(25.0), 4, "Z")

    p05_inv = import_stl(V2_STL_DIR / "p05_wrist_pitch_bracket.stl", pal["pla_charcoal"], name="p05_inv")
    p05_inv.matrix_world = (
        mathutils.Matrix.Translation((0.0, 0.0, 0.0467))
        @ mathutils.Matrix.Rotation(math.radians(180.0), 4, "X")
        @ mathutils.Matrix.Rotation(math.radians(-15.0), 4, "Z")
    )

    p06_up = import_stl(V2_STL_DIR / "p06_wrist_roll_carrier.stl", pal["pla_charcoal"], name="p06_up")
    p06_up.matrix_world = (
        mathutils.Matrix.Translation((0.052, 0.0, 0.013))
        @ mathutils.Matrix.Rotation(math.radians(-25.0), 4, "Z")
    )

    set_camera((0.0, -0.195, 0.135), (0.0, 0.0, 0.024), lens_mm=52.0)
    render_to(panel_dir / "p4_printability.png")


def _spawn_stage6_gripper(
    pal: dict[str, object],
    mat4: mathutils.Matrix,
    grip_deg: float = 4.0,
    cam_deg: float = 10.0,
) -> None:
    for fname, mat_key in (
        ("p07_gripper_palm_base.stl", "pla_charcoal"),
        ("hw_p07_standoffs.stl", "steel_washer"),
        ("hw_p07_guide_posts.stl", "pla_graph"),
        ("hw_p07_hinge_pins.stl", "steel_washer"),
        ("hw_p07_brass_nuts.stl", "brass_gold"),
        ("hw_p07_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p07_washers.stl", "steel_washer"),
        ("hw_p07_sockets.stl", "socket_dark"),
        ("hw_p07_s7_blue.stl", "sg90_blue"),
        ("hw_p07_s7_navy.stl", "sg90_navy"),
        ("hw_p07_s7_label_gold.stl", "mg996r_label"),
        ("hw_p07_s7_label_black.stl", "socket_dark"),
        ("hw_p07_s7_spline.stl", "brass_gold"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = mat4

    cap = import_stl(V2_STL_DIR / "p07b_gripper_palm_cap.stl", pal["pla_graph"])
    cap.matrix_world = mat4 @ mathutils.Matrix.Translation((0.0, 0.0, 0.0196))

    T_cam = mat4 @ mathutils.Matrix.Translation((0.0, 0.0, 0.0255)) @ mathutils.Matrix.Rotation(math.radians(cam_deg), 4, "Z")
    for fname, mat_key in (
        ("p08_central_cam_hub.stl", "dark_metal"),
        ("hw_p08_cam_pins.stl", "brass_gold"),
        ("hw_p08_bolt_nickel.stl", "nickel_bolt"),
        ("hw_p08_washer.stl", "steel_washer"),
        ("hw_p08_socket.stl", "socket_dark"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = T_cam

    for az_deg in (0.0, 120.0, 240.0):
        az = math.radians(az_deg)
        T_f = (
            mat4
            @ mathutils.Matrix.Translation((0.023 * math.cos(az), 0.023 * math.sin(az), 0.014))
            @ mathutils.Matrix.Rotation(az, 4, "Z")
            @ mathutils.Matrix.Rotation(math.radians(grip_deg), 4, mathutils.Vector((0.0, -1.0, 0.0)))
        )
        for fname, mat_key in (
            ("p09_finger_jaw.stl", "pla_charcoal"),
            ("hw_p09_cam_roller.stl", "brass_gold"),
            ("hw_p09_grip_pad.stl", "rubber_pad"),
            ("hw_p09_grip_teeth.stl", "rubber_tread"),
        ):
            obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
            obj.matrix_world = T_f


def render_stage6() -> None:
    panel_dir = OUT_DIR / "stage06_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panel 1: Hero 3/4 Isometric of hanging 120-deg 3-Finger Gripper (grip=4 deg, cam=10 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    T_hang = mathutils.Matrix.Translation((0.0, 0.0, 0.068)) @ mathutils.Matrix.Rotation(math.radians(180.0), 4, "X")
    _spawn_stage6_gripper(pal, T_hang, grip_deg=4.0, cam_deg=10.0)
    set_camera((0.115, -0.125, 0.065), (0.0, 0.0, 0.032), lens_mm=58.0)
    render_to(panel_dir / "p1_iso_open.png")

    # Panel 2: Live 32 mm Cube Grasp Close-Up (grip=17.0 deg, cam=42 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    bpy.ops.mesh.primitive_cube_add(size=0.032, location=(0.0, 0.0, 0.016))
    cube = bpy.context.active_object
    cube.data.materials.append(pal["prop_red"])
    bev = cube.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0012
    bev.segments = 2

    T_grasp = mathutils.Matrix.Translation((0.0, 0.0, 0.074)) @ mathutils.Matrix.Rotation(math.radians(180.0), 4, "X")
    _spawn_stage6_gripper(pal, T_grasp, grip_deg=17.0, cam_deg=42.0)
    set_camera((0.108, -0.120, 0.064), (0.0, 0.0, 0.032), lens_mm=56.0)
    render_to(panel_dir / "p2_grasp_cube.png")

    # Panel 3: FULL 6-AXIS + 3-FINGER COMPLETE ARM @ HOME POSE (J2=+28, J3=+68, J5=+84, J7=4)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage1(pal, z_offset=0.0)
    _spawn_stage2(pal, z_offset=0.050)
    T_j2 = mathutils.Matrix.Translation((0.0, 0.0, 0.088)) @ mathutils.Matrix.Rotation(math.radians(28.0), 4, "Y")
    _spawn_stage3(pal, T_j2)
    T_j3 = T_j2 @ mathutils.Matrix.Translation((0.0, 0.0, 0.115)) @ mathutils.Matrix.Rotation(math.radians(68.0), 4, "Y")
    _spawn_stage4(pal, T_j3)
    T_j4 = T_j3 @ mathutils.Matrix.Translation((0.0, 0.0, 0.086))
    _spawn_stage5_p05(pal, T_j4)
    T_j5 = T_j4 @ mathutils.Matrix.Translation((0.0, 0.0, 0.034)) @ mathutils.Matrix.Rotation(math.radians(84.0), 4, "Y")
    _spawn_stage5_p06(pal, T_j5)
    T_j6 = T_j5 @ mathutils.Matrix.Translation((0.0, 0.0, 0.034))
    _spawn_stage6_gripper(pal, T_j6, grip_deg=4.0, cam_deg=10.0)
    set_camera((0.44, -0.40, 0.30), (0.105, 0.0, 0.125), lens_mm=52.0)
    render_to(panel_dir / "p3_full_arm_home.png")

    # Panel 4: Raw Printable 4-Part Kit laid flat on build plate
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    p07 = import_stl(V2_STL_DIR / "p07_gripper_palm_base.stl", pal["pla_charcoal"], name="kit_p07")
    p07.matrix_world = mathutils.Matrix.Translation((-0.048, 0.015, 0.0))

    p07b = import_stl(V2_STL_DIR / "p07b_gripper_palm_cap.stl", pal["pla_graph"], name="kit_p07b")
    p07b.matrix_world = mathutils.Matrix.Translation((0.015, 0.028, 0.0))

    p08 = import_stl(V2_STL_DIR / "p08_central_cam_hub.stl", pal["dark_metal"], name="kit_p08")
    p08.matrix_world = mathutils.Matrix.Translation((0.055, 0.025, 0.0032))

    p09 = import_stl(V2_STL_DIR / "p09_finger_jaw.stl", pal["pla_charcoal"], name="kit_p09")
    p09.matrix_world = (
        mathutils.Matrix.Translation((-0.015, -0.042, 0.0055))
        @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Z")
        @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "X")
    )

    set_camera((0.0, -0.185, 0.155), (0.005, 0.002, 0.010), lens_mm=52.0)
    render_to(panel_dir / "p4_printability.png")


def _spawn_full_arm(
    pal: dict[str, object],
    arm_deg: list[float] | tuple[float, ...] = (0.0, 28.0, 68.0, 0.0, 84.0, 0.0),
    grip_deg: float = 4.0,
    cam_deg: float = 10.0,
) -> None:
    """Spawn the complete 6-DOF + 3-Finger v2 assembly at any 6-DOF joint pose (deg)."""
    j1, j2, j3, j4, j5, j6 = arm_deg
    _spawn_stage1(pal, z_offset=0.0)

    T_j1 = mathutils.Matrix.Translation((0.0, 0.0, 0.050)) @ mathutils.Matrix.Rotation(math.radians(j1), 4, "Z")
    # _spawn_stage2 takes z_offset; apply arbitrary matrix transform cleanly via T_j1
    for fname, mat_key in (
        ("p02_turntable_shoulder.stl", "pla_charcoal"),
        ("hw_p02_trim_ring.stl", "pla_graph"),
        ("hw_p02_hub_discs.stl", "pla_graph"),
        ("hw_p02_hub_rings.stl", "steel_washer"),
        ("hw_p02_brass_bushings.stl", "brass_gold"),
        ("hw_p02_shaft.stl", "dark_metal"),
        ("hw_p02_bolts_nickel.stl", "nickel_bolt"),
        ("hw_p02_bolts_dark.stl", "dark_metal"),
        ("hw_p02_washers.stl", "steel_washer"),
        ("hw_p02_sockets.stl", "socket_dark"),
        ("hw_p02_wire_brown.stl", "wire_brown"),
        ("hw_p02_wire_red.stl", "wire_red"),
        ("hw_p02_wire_orange.stl", "wire_orange"),
        ("hw_p02_s2_body.stl", "mg996r_body"),
        ("hw_p02_s2_trim.stl", "steel_washer"),
        ("hw_p02_s2_label_gold.stl", "mg996r_label"),
        ("hw_p02_s2_label_black.stl", "socket_dark"),
        ("hw_p02_s2_spline.stl", "brass_gold"),
        ("hw_p02_s2_horn.stl", "steel_washer"),
    ):
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = T_j1

    T_j2 = T_j1 @ mathutils.Matrix.Translation((0.0, 0.0, 0.038)) @ mathutils.Matrix.Rotation(math.radians(j2), 4, "Y")
    _spawn_stage3(pal, T_j2)
    T_j3 = T_j2 @ mathutils.Matrix.Translation((0.0, 0.0, 0.115)) @ mathutils.Matrix.Rotation(math.radians(j3), 4, "Y")
    _spawn_stage4(pal, T_j3)
    T_j4 = T_j3 @ mathutils.Matrix.Translation((0.0, 0.0, 0.086)) @ mathutils.Matrix.Rotation(math.radians(j4), 4, "Z")
    _spawn_stage5_p05(pal, T_j4)
    T_j5 = T_j4 @ mathutils.Matrix.Translation((0.0, 0.0, 0.034)) @ mathutils.Matrix.Rotation(math.radians(j5), 4, "Y")
    _spawn_stage5_p06(pal, T_j5)
    T_j6 = T_j5 @ mathutils.Matrix.Translation((0.0, 0.0, 0.034)) @ mathutils.Matrix.Rotation(math.radians(j6), 4, "Z")
    _spawn_stage6_gripper(pal, T_j6, grip_deg=grip_deg, cam_deg=cam_deg)


def _spawn_full_arm_home(pal: dict[str, object], grip_deg: float = 4.0, cam_deg: float = 10.0) -> None:
    """Spawn the complete 6-DOF + 3-Finger v2 assembly at HOME pose."""
    _spawn_full_arm(pal, arm_deg=(0.0, 28.0, 68.0, 0.0, 84.0, 0.0), grip_deg=grip_deg, cam_deg=cam_deg)


def render_stage7() -> None:
    """Render Stage 7 4-panel studio sheet: HOME, ZERO, Live 32mm Grasp, and Full 13-Piece Printable Kit."""
    panel_dir = OUT_DIR / "stage07_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panel 1: Hero 3/4 HOME Pose
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_full_arm(pal, arm_deg=(0.0, 28.0, 68.0, 0.0, 84.0, 0.0), grip_deg=4.0, cam_deg=10.0)
    set_camera((0.45, -0.41, 0.31), (0.105, -0.015, 0.125), lens_mm=52.0)
    render_to(panel_dir / "p1_home_pose.png")

    # Panel 2: ZERO Upright Pose (~400 mm vertical stature)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_full_arm(pal, arm_deg=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), grip_deg=4.0, cam_deg=10.0)
    set_camera((0.56, -0.56, 0.36), (0.0, 0.0, 0.215), lens_mm=44.0)
    render_to(panel_dir / "p2_zero_upright.png")

    # Panel 3: Live 32 mm Red Cube Grasp Pose (exact IK: q_pick=[-25.907, 49.271, 67.224, 0, 63.504, 0], grip=17 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    bpy.ops.mesh.primitive_cube_add(size=0.032, location=(0.175, -0.085, 0.016))
    cube = bpy.context.active_object
    cube.rotation_euler = (0.0, 0.0, math.atan2(-0.085, 0.175))
    cube.data.materials.append(pal["prop_red"])
    bev = cube.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0012
    bev.segments = 2

    _spawn_full_arm(pal, arm_deg=(-25.907, 49.271, 67.224, 0.0, 63.504, 0.0), grip_deg=17.0, cam_deg=42.0)
    set_camera((0.47, -0.40, 0.25), (0.095, -0.035, 0.088), lens_mm=48.0)
    render_to(panel_dir / "p3_grasp_pose.png")

    # Panel 4: Complete 13-Piece 3D-Printable PLA Production Kit (11 unique designs + 2 extra fingers)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()

    kit_specs = [
        # Row 1 (Rear Y ~ +0.095): Base, Bottom Plate, Turntable
        ("p01_base_housing.stl", "pla_charcoal", mathutils.Matrix.Translation((-0.145, 0.095, -0.0035))),
        ("p01b_base_bottom_plate.stl", "pla_bottom", mathutils.Matrix.Translation((0.0, 0.095, 0.0))),
        ("p02_turntable_shoulder.stl", "pla_charcoal", mathutils.Matrix.Translation((0.130, 0.095, 0.0))),
        # Row 2 (Mid Y ~ -0.020): Upper Arm, Forearm, Wrist Pitch, Wrist Roll
        (
            "p03_upper_arm_truss.stl",
            "pla_charcoal",
            mathutils.Matrix.Translation((-0.075, -0.020, 0.025))
            @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Z")
            @ mathutils.Matrix.Rotation(math.radians(-90.0), 4, "X"),
        ),
        (
            "p04_forearm_housing.stl",
            "pla_charcoal",
            mathutils.Matrix.Translation((0.055, -0.020, 0.013))
            @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Z")
            @ mathutils.Matrix.Rotation(math.radians(-90.0), 4, "X"),
        ),
        ("p05_wrist_pitch_bracket.stl", "pla_graph", mathutils.Matrix.Translation((0.115, -0.020, 0.0))),
        ("p06_wrist_roll_carrier.stl", "pla_graph", mathutils.Matrix.Translation((0.168, -0.020, 0.013))),
        # Row 3 (Front Y ~ -0.105): Palm, Palm Cap, Cam Hub, 3x Fingers
        ("p07_gripper_palm_base.stl", "pla_charcoal", mathutils.Matrix.Translation((-0.145, -0.105, 0.0))),
        ("p07b_gripper_palm_cap.stl", "pla_graph", mathutils.Matrix.Translation((-0.075, -0.105, 0.0))),
        ("p08_central_cam_hub.stl", "dark_metal", mathutils.Matrix.Translation((-0.025, -0.105, 0.0032))),
    ]
    for fx in (0.035, 0.095, 0.155):
        kit_specs.append((
            "p09_finger_jaw.stl",
            "pla_charcoal",
            mathutils.Matrix.Translation((fx, -0.105, 0.0055))
            @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "Z")
            @ mathutils.Matrix.Rotation(math.radians(90.0), 4, "X"),
        ))
    for fname, mat_key, mat4 in kit_specs:
        obj = import_stl(V2_STL_DIR / fname, pal[mat_key])
        obj.matrix_world = mat4

    set_camera((0.0, -0.44, 0.44), (0.005, -0.005, 0.018), lens_mm=48.0)
    render_to(panel_dir / "p4_printable_kit.png")


def render_stage_joint_servos() -> None:
    """Render 4-panel verification sheet for J2 (Shoulder) & J3 (Elbow) open-frame MG996R servos."""
    panel_dir = OUT_DIR / "stage23_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    # Panels 1 & 2: Full 6-DOF + 3-Finger Arm @ HOME pose (-Y servo hero side & +Y counter-bearing side)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_full_arm_home(pal)

    set_camera((0.44, -0.40, 0.30), (0.105, -0.015, 0.125), lens_mm=52.0)
    render_to(panel_dir / "p1_full_servo_side.png")

    # Add gentle +Y front fill so counter-bearing hubs read cleanly in Panel 2
    bpy.ops.object.light_add(type="AREA", location=(0.42, 0.28, 0.40))
    fill_pos_y = bpy.context.active_object
    fill_pos_y.name = "FillPosY"
    fill_pos_y.data.energy = 20.0
    fill_pos_y.data.size = 0.42
    fill_pos_y.data.color = (0.96, 0.98, 1.0)
    direction = mathutils.Vector((0.105, 0.0, 0.125)) - fill_pos_y.location
    fill_pos_y.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    set_camera((0.44, 0.40, 0.30), (0.105, 0.0, 0.125), lens_mm=52.0)
    render_to(panel_dir / "p2_full_bearing_side.png")

    # Panel 3: J2 Shoulder Close-Up (P01 + P02 + S2_MG996R + P03 @ J2=+28 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    _spawn_stage1(pal, z_offset=0.0)
    _spawn_stage2(pal, z_offset=0.050)
    T_j2 = mathutils.Matrix.Translation((0.0, 0.0, 0.088)) @ mathutils.Matrix.Rotation(math.radians(28.0), 4, "Y")
    _spawn_stage3(pal, T_j2)
    set_camera((0.135, -0.225, 0.145), (-0.008, -0.020, 0.088), lens_mm=58.0)
    render_to(panel_dir / "p3_j2_closeup.png")

    # Panel 4: J3 Elbow Close-Up (P03 + S3_MG996R + P04 @ HOME J2=+28, J3=+68 deg)
    clear_scene()
    setup_studio()
    configure_cycles(900, 700, samples=40)
    pal = build_palette()
    T_j3 = T_j2 @ mathutils.Matrix.Translation((0.0, 0.0, 0.115)) @ mathutils.Matrix.Rotation(math.radians(68.0), 4, "Y")
    _spawn_stage3(pal, T_j2)
    _spawn_stage4(pal, T_j3)
    set_camera((0.185, -0.245, 0.255), (0.055, -0.025, 0.182), lens_mm=58.0)
    render_to(panel_dir / "p4_j3_closeup.png")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, required=True)
    args = parser.parse_args(argv)

    if args.stage == 1:
        render_stage1()
    elif args.stage == 2:
        render_stage2()
    elif args.stage == 3:
        render_stage3()
    elif args.stage == 4:
        render_stage4()
    elif args.stage == 5:
        render_stage5()
    elif args.stage == 6:
        render_stage6()
    elif args.stage == 7:
        render_stage7()
    elif args.stage == 23:
        render_stage_joint_servos()
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")


if __name__ == "__main__":
    main()
