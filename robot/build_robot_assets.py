"""Convert CAD STLs into multi-material visual/collision/UE5 meshes, URDF, and native OpenUSD."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
import urdf_usd_converter
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    CAM_HUB_JOINT,
    FINGER_AZIMUTHS_DEG,
    FINGER_HINGE_RADIUS,
    FINGER_HINGE_Z,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    PALM_CAP_Z,
    WORKBENCH_SIZE_M,
    get_finger_joints,
)

STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
EXPORT_DIR = ROOT_DIR / "cad" / "export"
VIS_DIR = ROOT_DIR / "assets" / "meshes" / "visual"
COL_DIR = ROOT_DIR / "assets" / "meshes" / "collision"
UE5_DIR = ROOT_DIR / "assets" / "meshes" / "ue5"
USD_DIR = ROOT_DIR / "robot" / "usd"

# Unified 18-material v2 PBR palette shared across glTF (UE5) and OpenUSD (Isaac Sim)
V2_MAT_SPECS: dict[str, tuple[tuple[float, float, float, float], float, float]] = {
    "pla_charcoal": ((0.068, 0.082, 0.105, 1.0), 0.08, 0.42),
    "pla_graph": ((0.115, 0.135, 0.165, 1.0), 0.22, 0.34),
    "pla_bottom": ((0.095, 0.112, 0.140, 1.0), 0.14, 0.38),
    "nickel_bolt": ((0.72, 0.75, 0.79, 1.0), 0.90, 0.18),
    "steel_washer": ((0.40, 0.44, 0.49, 1.0), 0.88, 0.22),
    "dark_metal": ((0.12, 0.14, 0.17, 1.0), 0.80, 0.26),
    "socket_dark": ((0.015, 0.018, 0.024, 1.0), 0.02, 0.55),
    "brass_gold": ((0.78, 0.48, 0.14, 1.0), 0.82, 0.22),
    "mg996r_body": ((0.032, 0.038, 0.048, 1.0), 0.06, 0.44),
    "mg996r_label": ((0.80, 0.58, 0.14, 1.0), 0.22, 0.32),
    "sg90_blue": ((0.04, 0.24, 0.78, 1.0), 0.16, 0.24),
    "sg90_navy": ((0.02, 0.12, 0.46, 1.0), 0.14, 0.28),
    "ivory_horn": ((0.82, 0.80, 0.70, 1.0), 0.06, 0.38),
    "wire_brown": ((0.24, 0.08, 0.04, 1.0), 0.04, 0.38),
    "wire_red": ((0.72, 0.07, 0.04, 1.0), 0.06, 0.36),
    "wire_orange": ((0.96, 0.34, 0.03, 1.0), 0.05, 0.36),
    "rubber_pad": ((0.035, 0.040, 0.048, 1.0), 0.02, 0.74),
    "rubber_tread": ((0.085, 0.100, 0.118, 1.0), 0.05, 0.58),
}


def _load_stl_m(path: Path | str) -> trimesh.Trimesh:
    p = path if isinstance(path, Path) else (STL_DIR / f"{path}.stl")
    m = trimesh.load(str(p), force="mesh")
    m.apply_scale(0.001)
    return m


def _make_pbr_mat(name: str, rgba: tuple[float, float, float, float], metallic: float, roughness: float) -> trimesh.visual.material.PBRMaterial:
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=[int(c * 255) for c in rgba],
        metallicFactor=metallic,
        roughnessFactor=roughness,
        alphaMode="BLEND" if rgba[3] < 0.99 else "OPAQUE",
    )


def _build_v2_link_maps() -> tuple[
    dict[str, list[tuple[Path, str, list[float]]]],
    dict[str, list[tuple[Path, list[float]]]],
]:
    """Return full v2 per-link visual specs and structural collision hulls."""
    zero = [0.0, 0.0, 0.0]
    visuals: dict[str, list[tuple[Path, str, list[float]]]] = {
        "base_link": [
            (V2_STL_DIR / "p01_base_housing.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "p01b_base_bottom_plate.stl", "pla_bottom", zero),
            (V2_STL_DIR / "hw_p01_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p01_bolts.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p01_sockets.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p01_bearing_seat.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p01_bearing_race.stl", "steel_washer", zero),
            (STL_DIR / "servo_mg996r_body.stl", "mg996r_body", [0.0, 0.0, 0.0465]),
            (STL_DIR / "servo_mg996r_spline.stl", "brass_gold", [0.0, 0.0, 0.0465]),
            (STL_DIR / "servo_mg996r_label.stl", "mg996r_label", [0.0, 0.0, 0.0465]),
        ],
        "turntable_link": [
            (V2_STL_DIR / "p02_turntable_shoulder.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "hw_p02_trim_ring.stl", "pla_graph", zero),
            (V2_STL_DIR / "hw_p02_hub_discs.stl", "pla_graph", zero),
            (V2_STL_DIR / "hw_p02_hub_rings.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p02_brass_bushings.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p02_shaft.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p02_bolts_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p02_bolts_dark.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p02_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p02_sockets.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p02_wire_brown.stl", "wire_brown", zero),
            (V2_STL_DIR / "hw_p02_wire_red.stl", "wire_red", zero),
            (V2_STL_DIR / "hw_p02_wire_orange.stl", "wire_orange", zero),
            (V2_STL_DIR / "hw_p02_s2_body.stl", "mg996r_body", zero),
            (V2_STL_DIR / "hw_p02_s2_trim.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p02_s2_label_gold.stl", "mg996r_label", zero),
            (V2_STL_DIR / "hw_p02_s2_label_black.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p02_s2_spline.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p02_s2_horn.stl", "steel_washer", zero),
        ],
        "upper_arm_link": [
            (V2_STL_DIR / "p03_upper_arm_truss.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "hw_p03_hub_discs.stl", "pla_graph", zero),
            (V2_STL_DIR / "hw_p03_hub_rings.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p03_brass_bushings.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p03_shaft.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p03_bolts_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p03_bolts_dark.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p03_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p03_sockets.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p03_wire_brown.stl", "wire_brown", zero),
            (V2_STL_DIR / "hw_p03_wire_red.stl", "wire_red", zero),
            (V2_STL_DIR / "hw_p03_wire_orange.stl", "wire_orange", zero),
            (V2_STL_DIR / "hw_p03_s3_body.stl", "mg996r_body", zero),
            (V2_STL_DIR / "hw_p03_s3_trim.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p03_s3_label_gold.stl", "mg996r_label", zero),
            (V2_STL_DIR / "hw_p03_s3_label_black.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p03_s3_spline.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p03_s3_horn.stl", "steel_washer", zero),
        ],
        "forearm_link": [
            (V2_STL_DIR / "p04_forearm_housing.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "hw_p04_elbow_bushing.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p04_bolts_dark.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p04_bolts_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p04_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p04_sockets.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p04_wire_brown.stl", "wire_brown", zero),
            (V2_STL_DIR / "hw_p04_wire_red.stl", "wire_red", zero),
            (V2_STL_DIR / "hw_p04_wire_orange.stl", "wire_orange", zero),
            (V2_STL_DIR / "hw_p04_s4_blue.stl", "sg90_blue", zero),
            (V2_STL_DIR / "hw_p04_s4_navy.stl", "sg90_navy", zero),
            (V2_STL_DIR / "hw_p04_s4_label_gold.stl", "mg996r_label", zero),
            (V2_STL_DIR / "hw_p04_s4_label_black.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p04_s4_spline.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p04_s4_horn.stl", "ivory_horn", zero),
            (V2_STL_DIR / "hw_p04_s4_bearing.stl", "steel_washer", zero),
        ],
        "wrist_pitch_link": [
            (V2_STL_DIR / "p05_wrist_pitch_bracket.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "hw_p05_s5_blue.stl", "sg90_blue", zero),
            (V2_STL_DIR / "hw_p05_s5_navy.stl", "sg90_navy", zero),
            (V2_STL_DIR / "hw_p05_s5_caps_blue.stl", "sg90_blue", zero),
            (V2_STL_DIR / "hw_p05_s5_brass_rings.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p05_s5_shaft.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p05_bolts_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p05_bolts_steel.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p05_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p05_sockets.stl", "socket_dark", zero),
        ],
        "wrist_roll_link": [
            (V2_STL_DIR / "p06_wrist_roll_carrier.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "hw_p06_flange.stl", "pla_graph", zero),
            (V2_STL_DIR / "hw_p06_bearing_ring.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p06_horn.stl", "ivory_horn", zero),
            (V2_STL_DIR / "hw_p06_carrier_disc.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p06_bolts_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p06_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p06_sockets.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p06_s6_blue.stl", "sg90_blue", zero),
            (V2_STL_DIR / "hw_p06_s6_navy.stl", "sg90_navy", zero),
            (V2_STL_DIR / "hw_p06_s6_label_gold.stl", "mg996r_label", zero),
            (V2_STL_DIR / "hw_p06_s6_label_black.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p06_s6_spline.stl", "brass_gold", zero),
        ],
        "gripper_palm_link": [
            (V2_STL_DIR / "p07_gripper_palm_base.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "p07b_gripper_palm_cap.stl", "pla_graph", [0.0, 0.0, PALM_CAP_Z * 0.001]),
            (V2_STL_DIR / "hw_p07_standoffs.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p07_guide_posts.stl", "pla_graph", zero),
            (V2_STL_DIR / "hw_p07_hinge_pins.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p07_brass_nuts.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p07_bolts_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p07_washers.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p07_sockets.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p07_s7_blue.stl", "sg90_blue", zero),
            (V2_STL_DIR / "hw_p07_s7_navy.stl", "sg90_navy", zero),
            (V2_STL_DIR / "hw_p07_s7_label_gold.stl", "mg996r_label", zero),
            (V2_STL_DIR / "hw_p07_s7_label_black.stl", "socket_dark", zero),
            (V2_STL_DIR / "hw_p07_s7_spline.stl", "brass_gold", zero),
        ],
        "cam_hub_link": [
            (V2_STL_DIR / "p08_central_cam_hub.stl", "dark_metal", zero),
            (V2_STL_DIR / "hw_p08_cam_pins.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p08_bolt_nickel.stl", "nickel_bolt", zero),
            (V2_STL_DIR / "hw_p08_washer.stl", "steel_washer", zero),
            (V2_STL_DIR / "hw_p08_socket.stl", "socket_dark", zero),
        ],
        "finger_link": [
            (V2_STL_DIR / "p09_finger_jaw.stl", "pla_charcoal", zero),
            (V2_STL_DIR / "hw_p09_cam_roller.stl", "brass_gold", zero),
            (V2_STL_DIR / "hw_p09_grip_pad.stl", "rubber_pad", zero),
            (V2_STL_DIR / "hw_p09_grip_teeth.stl", "rubber_tread", zero),
        ],
    }
    colliders: dict[str, list[tuple[Path, list[float]]]] = {
        "base_link": [
            (V2_STL_DIR / "p01_base_housing.stl", zero),
            (V2_STL_DIR / "p01b_base_bottom_plate.stl", zero),
        ],
        "turntable_link": [
            (V2_STL_DIR / "p02_turntable_shoulder.stl", zero),
            (V2_STL_DIR / "hw_p02_s2_body.stl", zero),
        ],
        "upper_arm_link": [
            (V2_STL_DIR / "p03_upper_arm_truss.stl", zero),
            (V2_STL_DIR / "hw_p03_s3_body.stl", zero),
        ],
        "forearm_link": [(V2_STL_DIR / "p04_forearm_housing.stl", zero)],
        "wrist_pitch_link": [(V2_STL_DIR / "p05_wrist_pitch_bracket.stl", zero)],
        "wrist_roll_link": [(V2_STL_DIR / "p06_wrist_roll_carrier.stl", zero)],
        "gripper_palm_link": [
            (V2_STL_DIR / "p07_gripper_palm_base.stl", zero),
            (V2_STL_DIR / "p07b_gripper_palm_cap.stl", [0.0, 0.0, PALM_CAP_Z * 0.001]),
        ],
        "cam_hub_link": [(V2_STL_DIR / "p08_central_cam_hub.stl", zero)],
        "finger_link": [
            (V2_STL_DIR / "p09_finger_jaw.stl", zero),
            (V2_STL_DIR / "hw_p09_grip_pad.stl", zero),
        ],
    }
    return visuals, colliders


def build_visual_and_ue5_meshes() -> dict[str, list[tuple[str, trimesh.Trimesh, str]]]:
    """Assemble v2 multi-material visual meshes (m, Z-up) + UE5 GLBs (m, glTF Y-up) + colliders."""
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    COL_DIR.mkdir(parents=True, exist_ok=True)
    UE5_DIR.mkdir(parents=True, exist_ok=True)

    mats = {
        mname: _make_pbr_mat(mname, rgba, met, rough)
        for mname, (rgba, met, rough) in V2_MAT_SPECS.items()
    }
    link_visuals, link_colliders = _build_v2_link_maps()

    # Z-up -> standard glTF Y-up matrix: R_x(-90 deg)
    T_zup_to_yup = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0])

    link_submeshes: dict[str, list[tuple[str, trimesh.Trimesh, str]]] = {}

    for lname, items in link_visuals.items():
        by_mat: dict[str, list[trimesh.Trimesh]] = {}
        for stl_path, mat_key, offset_m in items:
            m = _load_stl_m(stl_path)
            if any(abs(v) > 1e-9 for v in offset_m):
                m.apply_translation(offset_m)
            by_mat.setdefault(mat_key, []).append(m)

        sub_list: list[tuple[str, trimesh.Trimesh, str]] = []
        scene_zup = trimesh.Scene()
        scene_yup = trimesh.Scene()

        # Merge submeshes per material within each link to keep USD/UE5 prim counts clean
        for mat_key, mesh_list in by_mat.items():
            merged = mesh_list[0].copy() if len(mesh_list) == 1 else trimesh.util.concatenate(mesh_list)
            merged.visual = trimesh.visual.TextureVisuals(material=mats[mat_key])
            gname = f"{lname}__{mat_key}"
            sub_list.append((gname, merged, mat_key))
            scene_zup.add_geometry(merged, node_name=gname, geom_name=gname)

            m_yup = merged.copy()
            m_yup.apply_transform(T_zup_to_yup)
            scene_yup.add_geometry(m_yup, node_name=gname, geom_name=gname)

        link_submeshes[lname] = sub_list

        combined_vis = trimesh.util.concatenate([item[1] for item in sub_list])
        combined_vis.export(str(VIS_DIR / f"{lname}.obj"))
        scene_zup.export(str(VIS_DIR / f"{lname}.glb"))
        scene_yup.export(str(UE5_DIR / f"{lname}.glb"))

        # Export structural collision convex hull(s)
        col_meshes: list[trimesh.Trimesh] = []
        for col_path, col_off in link_colliders[lname]:
            cm = _load_stl_m(col_path)
            if any(abs(v) > 1e-9 for v in col_off):
                cm.apply_translation(col_off)
            col_meshes.append(cm)

        if lname == "finger_link":
            f_mesh = trimesh.util.concatenate(col_meshes)
            v = f_mesh.vertices
            pts_shank = v[v[:, 2] <= 0.032]
            pts_tip = v[v[:, 2] >= 0.028]
            h_shank = trimesh.Trimesh(vertices=pts_shank).convex_hull if len(pts_shank) >= 4 else f_mesh.convex_hull
            h_tip = trimesh.Trimesh(vertices=pts_tip).convex_hull if len(pts_tip) >= 4 else f_mesh.convex_hull
            h_shank.export(str(COL_DIR / "finger_shank_col.obj"))
            h_tip.export(str(COL_DIR / "finger_tip_col.obj"))
            f_mesh.convex_hull.export(str(COL_DIR / f"{lname}_col.obj"))
        else:
            hull_parts = [cm.convex_hull for cm in col_meshes]
            merged_hull = trimesh.util.concatenate(hull_parts)
            if lname in ("upper_arm_link", "forearm_link", "wrist_pitch_link", "gripper_palm_link"):
                merged_hull.export(str(COL_DIR / f"{lname}_col.obj"))
            else:
                merged_hull.convex_hull.export(str(COL_DIR / f"{lname}_col.obj"))

    # Also export workbench prop GLBs for UE5
    prop_materials = {
        "p10a_prop_cube": ("prop_red", (0.86, 0.18, 0.16, 1.0)),
        "p10b_prop_cylinder": ("prop_blue", (0.15, 0.45, 0.88, 1.0)),
        "p10c_prop_puck": ("prop_yellow", (0.93, 0.74, 0.12, 1.0)),
    }
    for stl_stem, (mname, rgba) in prop_materials.items():
        pm = _load_stl_m(stl_stem)
        pm.visual = trimesh.visual.TextureVisuals(material=_make_pbr_mat(mname, rgba, 0.05, 0.45))
        pm_yup = pm.copy()
        pm_yup.apply_transform(T_zup_to_yup)
        trimesh.Scene([pm_yup]).export(str(UE5_DIR / f"{stl_stem}.glb"))
        pm.export(str(VIS_DIR / f"{stl_stem}.obj"))

    # Export clean PBR GLB environment meshes so UE5 Interchange builds precompiled shaders (no checkerboard!)
    env_specs = {
        "env_studio_floor": ((4.0, 4.0, 0.02), (0.54, 0.56, 0.60, 1.0), 0.02, 0.78),
        "env_workbench_table": (WORKBENCH_SIZE_M, (0.24, 0.26, 0.30, 1.0), 0.08, 0.55),
        "env_pick_pad": ((0.11, 0.12, 0.002), (0.12, 0.48, 0.28, 1.0), 0.05, 0.65),
        "env_place_tray": ((0.11, 0.12, 0.002), (0.14, 0.35, 0.66, 1.0), 0.05, 0.65),
    }
    for ename, (extents, rgba, met, rough) in env_specs.items():
        em = trimesh.creation.box(extents=extents)
        em.visual = trimesh.visual.TextureVisuals(material=_make_pbr_mat(f"{ename}_mat", rgba, met, rough))
        em.apply_transform(T_zup_to_yup)
        trimesh.Scene([em]).export(str(UE5_DIR / f"{ename}.glb"))

    print(f"[ASSETS] Exported v2 multi-material visual, collision, and UE5 GLB meshes for {len(link_visuals)} links + 3 props + 4 env meshes")
    return link_submeshes


def build_urdf(bom: dict) -> Path:
    """Emit robot/rk6_3f.urdf with calibrated BOM masses & inertia tensors."""
    lines = [
        '<?xml version="1.0"?>',
        '<robot name="rk6_3f">',
        '  <material name="pla_dark"><color rgba="0.10 0.11 0.13 1.0"/></material>',
        '  <link name="world"/>',
        '  <joint name="world_to_base" type="fixed">',
        '    <parent link="world"/>',
        '    <child link="base_link"/>',
        '    <origin xyz="0 0 0" rpy="0 0 0"/>',
        '  </joint>',
    ]

    def _add_link(name: str, bom_key: str, vis_file: str, col_file: str) -> None:
        info = bom["links"][bom_key]
        com = info["com_m"]
        iner = info["inertia_kg_m2"]
        lines.extend([
            f'  <link name="{name}">',
            '    <inertial>',
            f'      <origin xyz="{com[0]} {com[1]} {com[2]}" rpy="0 0 0"/>',
            f'      <mass value="{info["mass_kg"]}"/>',
            f'      <inertia ixx="{iner["ixx"]}" ixy="{iner["ixy"]}" ixz="{iner["ixz"]}" iyy="{iner["iyy"]}" iyz="{iner["iyz"]}" izz="{iner["izz"]}"/>',
            '    </inertial>',
            '    <visual>',
            f'      <geometry><mesh filename="../assets/meshes/visual/{vis_file}"/></geometry>',
            '      <material name="pla_dark"/>',
            '    </visual>',
            '    <collision>',
            f'      <geometry><mesh filename="../assets/meshes/collision/{col_file}"/></geometry>',
            '    </collision>',
            '  </link>',
        ])

    _add_link("base_link", "base_link", "base_link.obj", "base_link_col.obj")
    for j in ARM_JOINTS:
        child = j["child"]
        _add_link(child, child, f"{child}.obj", f"{child}_col.obj")
        xyz = [v * 0.001 for v in j["xyz_mm"]]
        ax = j["axis"]
        lo, hi = [math.radians(a) for a in j["limit_deg"]]
        lines.extend([
            f'  <joint name="{j["name"]}" type="revolute">',
            f'    <parent link="{j["parent"]}"/>',
            f'    <child link="{child}"/>',
            f'    <origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 0 0"/>',
            f'    <axis xyz="{ax[0]} {ax[1]} {ax[2]}"/>',
            f'    <limit lower="{lo:.6f}" upper="{hi:.6f}" effort="{j["max_effort"]}" velocity="{j["max_vel_rad"]}"/>',
            '    <dynamics damping="0.1" friction="0.05"/>',
            '  </joint>',
        ])

    # Central cam hub
    _add_link("cam_hub_link", "cam_hub_link", "cam_hub_link.obj", "cam_hub_link_col.obj")
    cxyz = [v * 0.001 for v in CAM_HUB_JOINT["xyz_mm"]]
    clo, chi = [math.radians(a) for a in CAM_HUB_JOINT["limit_deg"]]
    lines.extend([
        f'  <joint name="{CAM_HUB_JOINT["name"]}" type="revolute">',
        '    <parent link="gripper_palm_link"/>',
        '    <child link="cam_hub_link"/>',
        f'    <origin xyz="{cxyz[0]} {cxyz[1]} {cxyz[2]}" rpy="0 0 0"/>',
        '    <axis xyz="0 0 1"/>',
        f'    <limit lower="{clo:.6f}" upper="{chi:.6f}" effort="0.5" velocity="5.0"/>',
        '  </joint>',
    ])

    # 3 symmetric fingers
    for fj in get_finger_joints():
        _add_link(fj["child"], "finger_link", "finger_link.obj", "finger_link_col.obj")
        fxyz = [v * 0.001 for v in fj["xyz_mm"]]
        frpy = fj["rpy_rad"]
        flo, fhi = [math.radians(a) for a in fj["limit_deg"]]
        lines.extend([
            f'  <joint name="{fj["name"]}" type="revolute">',
            f'    <parent link="{fj["parent"]}"/>',
            f'    <child link="{fj["child"]}"/>',
            f'    <origin xyz="{fxyz[0]} {fxyz[1]} {fxyz[2]}" rpy="{frpy[0]} {frpy[1]} {frpy[2]}"/>',
            '    <axis xyz="0 -1 0"/>',
            f'    <limit lower="{flo:.6f}" upper="{fhi:.6f}" effort="{fj["max_effort"]}" velocity="{fj["max_vel_rad"]}"/>',
            '    <dynamics damping="0.05" friction="0.02"/>',
            '  </joint>',
        ])

    lines.append('</robot>')
    urdf_path = ROOT_DIR / "robot" / "rk6_3f.urdf"
    urdf_path.write_text("\n".join(lines))
    print(f"[URDF] Wrote {urdf_path}")

    # Validate via urdf_usd_converter
    conv_dir = USD_DIR / "rk6_3f_from_urdf"
    conv_dir.mkdir(parents=True, exist_ok=True)
    res_path = urdf_usd_converter.Converter().convert(str(urdf_path), str(conv_dir))
    print(f"[URDF->USD] Validated URDF conversion via urdf_usd_converter -> {res_path}")
    return urdf_path


def _define_usd_materials(stage: Usd.Stage, root_path: str) -> dict[str, UsdShade.Material]:
    looks = UsdGeom.Scope.Define(stage, f"{root_path}/Looks")
    out: dict[str, UsdShade.Material] = {}
    for mname, (rgba, metal, rough) in V2_MAT_SPECS.items():
        mat = UsdShade.Material.Define(stage, f"{looks.GetPath()}/{mname}")
        shader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(rgba[3])
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        out[mname] = mat
    return out


def _add_usd_mesh(stage: Usd.Stage, prim_path: str, mesh: trimesh.Trimesh, mat: UsdShade.Material | None = None, is_collider: bool = False) -> UsdGeom.Mesh:
    umesh = UsdGeom.Mesh.Define(stage, prim_path)
    pts = Vt.Vec3fArray([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in mesh.vertices])
    faces = mesh.faces
    counts = Vt.IntArray([3] * len(faces))
    indices = Vt.IntArray([int(i) for f in faces for i in f])
    umesh.CreatePointsAttr(pts)
    umesh.CreateFaceVertexCountsAttr(counts)
    umesh.CreateFaceVertexIndicesAttr(indices)
    umesh.CreateSubdivisionSchemeAttr("none")
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(umesh.GetPrim()).Bind(mat)
    if is_collider:
        umesh.CreatePurposeAttr("guide")
        umesh.GetPrim().CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("invisible")
        UsdPhysics.CollisionAPI.Apply(umesh.GetPrim())
        mcol = UsdPhysics.MeshCollisionAPI.Apply(umesh.GetPrim())
        mcol.CreateApproximationAttr("convexHull")
    return umesh


def build_native_usda(bom: dict, link_submeshes: dict[str, list[tuple[str, trimesh.Trimesh, str]]]) -> Path:
    """Build canonical native OpenUSD Physics Articulation robot/usd/rk6_3f.usda."""
    USD_DIR.mkdir(parents=True, exist_ok=True)
    usda_path = USD_DIR / "rk6_3f.usda"
    if usda_path.exists():
        usda_path.unlink()

    stage = Usd.Stage.CreateNew(str(usda_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root_path = "/RK6_3F"
    root_xf = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root_xf.GetPrim())

    # ArticulationRoot on /RK6_3F + PhysxArticulationAPI attributes
    UsdPhysics.ArticulationRootAPI.Apply(root_xf.GetPrim())
    root_xf.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    root_xf.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    root_xf.GetPrim().CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(24)
    root_xf.GetPrim().CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)

    usd_mats = _define_usd_materials(stage, root_path)

    # High-friction physics material for gripper fingers
    grip_phys_mat = UsdShade.Material.Define(stage, f"{root_path}/Looks/GripPadPhysics")
    pmat_api = UsdPhysics.MaterialAPI.Apply(grip_phys_mat.GetPrim())
    pmat_api.CreateStaticFrictionAttr(1.6)
    pmat_api.CreateDynamicFrictionAttr(1.4)
    pmat_api.CreateRestitutionAttr(0.02)

    # Compute world pose of each link at zero config q = 0 for clean initial USD placement
    link_world_poses: dict[str, tuple[Gf.Vec3d, Gf.Quatf]] = {
        "base_link": (Gf.Vec3d(0, 0, 0), Gf.Quatf(1, 0, 0, 0))
    }
    cur_pos = Gf.Vec3d(0, 0, 0)
    for j in ARM_JOINTS:
        cur_pos = cur_pos + Gf.Vec3d(*[v * 0.001 for v in j["xyz_mm"]])
        link_world_poses[j["child"]] = (cur_pos, Gf.Quatf(1, 0, 0, 0))

    palm_pos = link_world_poses["gripper_palm_link"][0]
    cam_pos = palm_pos + Gf.Vec3d(*[v * 0.001 for v in CAM_HUB_JOINT["xyz_mm"]])
    link_world_poses["cam_hub_link"] = (cam_pos, Gf.Quatf(1, 0, 0, 0))

    for fj in get_finger_joints():
        f_pos = palm_pos + Gf.Vec3d(*[v * 0.001 for v in fj["xyz_mm"]])
        az_deg = fj["azimuth_deg"]
        q_az = Gf.Rotation(Gf.Vec3d(0, 0, 1), az_deg).GetQuat()
        link_world_poses[fj["child"]] = (f_pos, Gf.Quatf(q_az))

    def _create_link_prim(link_name: str, bom_key: str, mesh_key: str, high_friction: bool = False) -> UsdGeom.Xform:
        l_path = f"{root_path}/{link_name}"
        l_xf = UsdGeom.Xform.Define(stage, l_path)
        pos, quat = link_world_poses[link_name]
        l_xf.AddTranslateOp().Set(pos)
        l_xf.AddOrientOp().Set(quat)

        rb = UsdPhysics.RigidBodyAPI.Apply(l_xf.GetPrim())
        rb.CreateRigidBodyEnabledAttr(True)
        info = bom["links"][bom_key]
        mass_api = UsdPhysics.MassAPI.Apply(l_xf.GetPrim())
        mass_api.CreateMassAttr(float(info["mass_kg"]))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*info["com_m"]))
        iner = info["inertia_kg_m2"]
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(
            max(1e-7, float(iner["ixx"])),
            max(1e-7, float(iner["iyy"])),
            max(1e-7, float(iner["izz"])),
        ))

        vis_scope = UsdGeom.Scope.Define(stage, f"{l_path}/visuals")
        for sub_name, sub_mesh, mat_key in link_submeshes[mesh_key]:
            safe_name = sub_name.replace("-", "_")
            _add_usd_mesh(stage, f"{vis_scope.GetPath()}/{safe_name}", sub_mesh, mat=usd_mats[mat_key], is_collider=False)

        col_scope = UsdGeom.Scope.Define(stage, f"{l_path}/collisions")
        if mesh_key == "finger_link":
            for part_stem in ("finger_shank_col", "finger_tip_col"):
                cm = trimesh.load(str(COL_DIR / f"{part_stem}.obj"), force="mesh")
                um = _add_usd_mesh(stage, f"{col_scope.GetPath()}/{part_stem}", cm, is_collider=True)
                if high_friction:
                    UsdShade.MaterialBindingAPI.Apply(um.GetPrim()).Bind(grip_phys_mat, materialPurpose="physics")
        else:
            cm = trimesh.load(str(COL_DIR / f"{mesh_key}_col.obj"), force="mesh")
            _add_usd_mesh(stage, f"{col_scope.GetPath()}/col_hull", cm, is_collider=True)

        return l_xf

    _create_link_prim("base_link", "base_link", "base_link")
    for j in ARM_JOINTS:
        _create_link_prim(j["child"], j["child"], j["child"])
    _create_link_prim("cam_hub_link", "cam_hub_link", "cam_hub_link")
    for fj in get_finger_joints():
        _create_link_prim(fj["child"], "finger_link", "finger_link", high_friction=True)

    # Joints scope
    j_scope = UsdGeom.Scope.Define(stage, f"{root_path}/Joints")

    # Anchor base_link via FixedJoint
    fj_base = UsdPhysics.FixedJoint.Define(stage, f"{j_scope.GetPath()}/world_to_base")
    fj_base.CreateBody1Rel().SetTargets([Sdf.Path(f"{root_path}/base_link")])

    def _axis_token(ax: tuple[float, float, float]) -> str:
        if abs(ax[0]) > 0.5:
            return "X"
        if abs(ax[1]) > 0.5:
            return "Y"
        return "Z"

    # Arm revolute joints
    for j in ARM_JOINTS:
        j_prim = UsdPhysics.RevoluteJoint.Define(stage, f"{j_scope.GetPath()}/{j['name']}")
        j_prim.CreateBody0Rel().SetTargets([Sdf.Path(f"{root_path}/{j['parent']}")])
        j_prim.CreateBody1Rel().SetTargets([Sdf.Path(f"{root_path}/{j['child']}")])
        j_prim.CreateAxisAttr(_axis_token(j["axis"]))
        j_prim.CreateLocalPos0Attr(Gf.Vec3f(*[v * 0.001 for v in j["xyz_mm"]]))
        j_prim.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        j_prim.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        j_prim.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        j_prim.CreateLowerLimitAttr(float(j["limit_deg"][0]))
        j_prim.CreateUpperLimitAttr(float(j["limit_deg"][1]))

        drive = UsdPhysics.DriveAPI.Apply(j_prim.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(float(j["stiffness"]))
        drive.CreateDampingAttr(float(j["damping"]))
        drive.CreateMaxForceAttr(float(j["max_effort"]))
        drive.CreateTargetPositionAttr(float(j["home_deg"]))

    # Central cam hub joint
    cj = UsdPhysics.RevoluteJoint.Define(stage, f"{j_scope.GetPath()}/{CAM_HUB_JOINT['name']}")
    cj.CreateBody0Rel().SetTargets([Sdf.Path(f"{root_path}/gripper_palm_link")])
    cj.CreateBody1Rel().SetTargets([Sdf.Path(f"{root_path}/cam_hub_link")])
    cj.CreateAxisAttr("Z")
    cj.CreateLocalPos0Attr(Gf.Vec3f(*[v * 0.001 for v in CAM_HUB_JOINT["xyz_mm"]]))
    cj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    cj.CreateLowerLimitAttr(float(CAM_HUB_JOINT["limit_deg"][0]))
    cj.CreateUpperLimitAttr(float(CAM_HUB_JOINT["limit_deg"][1]))
    cdrive = UsdPhysics.DriveAPI.Apply(cj.GetPrim(), "angular")
    cdrive.CreateTypeAttr("force")
    cdrive.CreateStiffnessAttr(float(CAM_HUB_JOINT["stiffness"]))
    cdrive.CreateDampingAttr(float(CAM_HUB_JOINT["damping"]))
    cdrive.CreateMaxForceAttr(float(CAM_HUB_JOINT["max_effort"]))
    cdrive.CreateTargetPositionAttr(float(CAM_HUB_JOINT["home_deg"]))

    # 3 symmetric finger revolute joints (joint +Y aligned with finger -Y via R_x(180))
    q_rx180 = Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180.0).GetQuat())
    for fj in get_finger_joints():
        f_prim = UsdPhysics.RevoluteJoint.Define(stage, f"{j_scope.GetPath()}/{fj['name']}")
        f_prim.CreateBody0Rel().SetTargets([Sdf.Path(f"{root_path}/{fj['parent']}")])
        f_prim.CreateBody1Rel().SetTargets([Sdf.Path(f"{root_path}/{fj['child']}")])
        f_prim.CreateAxisAttr("Y")
        f_prim.CreateLocalPos0Attr(Gf.Vec3f(*[v * 0.001 for v in fj["xyz_mm"]]))
        f_prim.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        q_az = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), fj["azimuth_deg"]).GetQuat())
        f_prim.CreateLocalRot0Attr(q_az * q_rx180)
        f_prim.CreateLocalRot1Attr(q_rx180)
        f_prim.CreateLowerLimitAttr(float(fj["limit_deg"][0]))
        f_prim.CreateUpperLimitAttr(float(fj["limit_deg"][1]))

        fdrive = UsdPhysics.DriveAPI.Apply(f_prim.GetPrim(), "angular")
        fdrive.CreateTypeAttr("force")
        fdrive.CreateStiffnessAttr(float(fj["stiffness"]))
        fdrive.CreateDampingAttr(float(fj["damping"]))
        fdrive.CreateMaxForceAttr(float(fj["max_effort"]))
        fdrive.CreateTargetPositionAttr(float(fj["home_deg"]))

    stage.GetRootLayer().Save()
    print(f"[USD] Saved canonical native OpenUSD articulation -> {usda_path}")
    return usda_path


def main() -> None:
    bom = json.loads((EXPORT_DIR / "bom_and_inertia.json").read_text())
    link_submeshes = build_visual_and_ue5_meshes()
    build_urdf(bom)
    build_native_usda(bom, link_submeshes)


if __name__ == "__main__":
    main()
