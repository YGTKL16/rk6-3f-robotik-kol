"""Generate self-contained MuJoCo MJCF model (rl/rk6_3f.xml) from CAD parameters & BOM."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    CAM_HUB_JOINT,
    PICK_PAD_POS_M,
    PLACE_TRAY_POS_M,
    TCP_Z_IN_PALM,
    WORKBENCH_CENTER_M,
    WORKBENCH_PROPS,
    WORKBENCH_SIZE_M,
    get_finger_joints,
)

COL_SRC_DIR = ROOT_DIR / "assets" / "meshes" / "collision"
BOM_PATH = ROOT_DIR / "cad" / "export" / "bom_and_inertia.json"
RL_DIR = ROOT_DIR / "rl"
MESH_DST_DIR = RL_DIR / "meshes"
XML_OUT_PATH = RL_DIR / "rk6_3f.xml"

MESH_FILES = [
    "base_link_col.obj",
    "turntable_link_col.obj",
    "upper_arm_link_col.obj",
    "forearm_link_col.obj",
    "wrist_pitch_link_col.obj",
    "wrist_roll_link_col.obj",
    "gripper_palm_link_col.obj",
    "cam_hub_link_col.obj",
    "finger_shank_col.obj",
    "finger_tip_col.obj",
]


def _fmt3(vals) -> str:
    return f"{vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f}"


def _inertial_xml(info: dict) -> str:
    com = info["com_m"]
    iner = info["inertia_kg_m2"]
    ixx = max(1e-7, float(iner["ixx"]))
    iyy = max(1e-7, float(iner["iyy"]))
    izz = max(1e-7, float(iner["izz"]))
    return (
        f'<inertial pos="{_fmt3(com)}" mass="{float(info["mass_kg"]):.6f}" '
        f'diaginertia="{ixx:.8f} {iyy:.8f} {izz:.8f}"/>'
    )


def build_mujoco_model(xml_path: Path = XML_OUT_PATH) -> Path:
    """Copy collision .obj meshes into rl/meshes/ and emit self-contained rl/rk6_3f.xml."""
    MESH_DST_DIR.mkdir(parents=True, exist_ok=True)
    for fname in MESH_FILES:
        src = COL_SRC_DIR / fname
        assert src.exists(), f"Missing collision mesh: {src} (run robot/build_robot_assets.py first)"
        shutil.copy2(src, MESH_DST_DIR / fname)

    bom = json.loads(BOM_PATH.read_text())
    links = bom["links"]

    wb_half = [v * 0.5 for v in WORKBENCH_SIZE_M]
    cube_prop = WORKBENCH_PROPS[0]
    cube_half = [v * 0.0005 for v in cube_prop["size_mm"]]
    cube_pos = cube_prop["pick_pos_m"]

    lines: list[str] = [
        '<mujoco model="rk6_3f">',
        '  <compiler angle="radian" meshdir="meshes"/>',
        '  <option timestep="0.00416667" integrator="implicitfast" cone="elliptic" noslip_iterations="3" gravity="0 0 -9.81"/>',
        '  <asset>',
    ]
    for fname in MESH_FILES:
        stem = Path(fname).stem
        lines.append(f'    <mesh name="{stem}" file="{fname}"/>')
    lines.extend([
        '  </asset>',
        '  <default>',
        '    <joint damping="0.08" armature="0.01"/>',
        '    <geom condim="4" friction="1.4 0.01 0.005"/>',
        '  </default>',
        '  <worldbody>',
        '    <light name="studio_key" pos="0.35 -0.35 0.65" dir="-0.35 0.35 -0.8" diffuse="0.85 0.85 0.85"/>',
        '    <light name="studio_fill" pos="-0.35 0.35 0.55" dir="0.35 -0.35 -0.7" diffuse="0.45 0.48 0.55"/>',
        f'    <geom name="workbench_geom" type="box" size="{_fmt3(wb_half)}" pos="{_fmt3(WORKBENCH_CENTER_M)}" '
        f'contype="1" conaffinity="3" friction="1.5 0.01 0.005" rgba="0.24 0.26 0.30 1"/>',
        f'    <site name="pick_pad" type="box" size="0.055 0.060 0.001" pos="{PICK_PAD_POS_M[0]:.4f} {PICK_PAD_POS_M[1]:.4f} 0.0005" rgba="0.12 0.48 0.28 0.85"/>',
        f'    <site name="place_tray" type="box" size="0.055 0.060 0.001" pos="{PLACE_TRAY_POS_M[0]:.4f} {PLACE_TRAY_POS_M[1]:.4f} 0.0005" rgba="0.14 0.35 0.66 0.85"/>',
        '    <site name="target_marker" type="sphere" size="0.012" pos="0.173 0.0 -0.200" rgba="0.15 0.90 0.45 0.45"/>',
        '    <site name="goal_marker" type="sphere" size="0.010" pos="0.175 0.085 -0.200" rgba="0.25 0.65 0.95 0.45"/>',
    ])

    # Dynamic cube_red prop
    lines.extend([
        f'    <body name="cube_red" pos="{_fmt3(cube_pos)}">',
        '      <freejoint name="cube_red_free"/>',
        f'      <geom name="cube_red_geom" type="box" size="{_fmt3(cube_half)}" mass="{cube_prop["mass_kg"]:.4f}" '
        'contype="1" conaffinity="3" friction="1.5 0.01 0.005" solimp="0.95 0.99 0.001" solref="0.015 1.0" rgba="0.86 0.18 0.16 1"/>',
        '    </body>',
    ])

    # Fixed base_link + recursive 6-DOF arm tree
    indent = "    "
    lines.append(f'{indent}<body name="base_link" pos="0 0 0">')
    lines.append(f'{indent}  {_inertial_xml(links["base_link"])}')
    lines.append(f'{indent}  <geom name="base_col" type="mesh" mesh="base_link_col" contype="0" conaffinity="0" rgba="0.14 0.17 0.21 1"/>')

    for j in ARM_JOINTS:
        indent += "  "
        child = j["child"]
        xyz = [v * 0.001 for v in j["xyz_mm"]]
        ax = j["axis"]
        lo, hi = [math.radians(a) for a in j["limit_deg"]]
        rgba = "0.18 0.21 0.26 1" if "wrist" in child else "0.14 0.17 0.21 1"
        lines.append(f'{indent}<body name="{child}" pos="{_fmt3(xyz)}">')
        lines.append(f'{indent}  {_inertial_xml(links[child])}')
        lines.append(
            f'{indent}  <joint name="{j["name"]}" type="hinge" axis="{_fmt3(ax)}" '
            f'range="{lo:.6f} {hi:.6f}" damping="0.10" armature="0.01"/>'
        )
        col_con = 'contype="2" conaffinity="1"' if child == "gripper_palm_link" else 'contype="0" conaffinity="0"'
        lines.append(f'{indent}  <geom name="{child}_col" type="mesh" mesh="{child}_col" {col_con} rgba="{rgba}"/>')

    # TCP site & palm attachments inside gripper_palm_link
    p_ind = indent + "  "
    lines.append(f'{p_ind}<site name="tcp_site" pos="0 0 {TCP_Z_IN_PALM * 0.001:.6f}" size="0.005" rgba="0.95 0.85 0.15 0.9"/>')

    c_xyz = [v * 0.001 for v in CAM_HUB_JOINT["xyz_mm"]]
    clo, chi = [math.radians(a) for a in CAM_HUB_JOINT["limit_deg"]]
    lines.extend([
        f'{p_ind}<body name="cam_hub_link" pos="{_fmt3(c_xyz)}">',
        f'{p_ind}  {_inertial_xml(links["cam_hub_link"])}',
        f'{p_ind}  <joint name="{CAM_HUB_JOINT["name"]}" type="hinge" axis="0 0 1" range="{clo:.6f} {chi:.6f}" damping="0.02" armature="0.002"/>',
        f'{p_ind}  <geom name="cam_hub_col" type="mesh" mesh="cam_hub_link_col" contype="0" conaffinity="0" rgba="0.72 0.76 0.80 1"/>',
        f'{p_ind}</body>',
    ])

    # 3 symmetric 120-deg fingers with high-friction shank + tip hulls
    for fj in get_finger_joints():
        f_xyz = [v * 0.001 for v in fj["xyz_mm"]]
        half_az = math.radians(fj["azimuth_deg"]) * 0.5
        qw, qz = math.cos(half_az), math.sin(half_az)
        flo, fhi = [math.radians(a) for a in fj["limit_deg"]]
        lines.extend([
            f'{p_ind}<body name="{fj["child"]}" pos="{_fmt3(f_xyz)}" quat="{qw:.8f} 0.0 0.0 {qz:.8f}">',
            f'{p_ind}  {_inertial_xml(links["finger_link"])}',
            f'{p_ind}  <joint name="{fj["name"]}" type="hinge" axis="0 -1 0" range="{flo:.6f} {fhi:.6f}" damping="0.04" armature="0.003"/>',
            f'{p_ind}  <geom name="{fj["child"]}_shank" type="mesh" mesh="finger_shank_col" contype="2" conaffinity="1" '
            'friction="1.6 0.01 0.005" solimp="0.95 0.99 0.001" solref="0.015 1.0" rgba="0.16 0.19 0.24 1"/>',
            f'{p_ind}  <geom name="{fj["child"]}_tip" type="mesh" mesh="finger_tip_col" contype="2" conaffinity="1" '
            'friction="1.7 0.02 0.005" solimp="0.95 0.99 0.001" solref="0.015 1.0" rgba="0.10 0.12 0.15 1"/>',
            f'{p_ind}</body>',
        ])

    # Close gripper_palm_link -> turntable_link and base_link
    for _ in ARM_JOINTS:
        lines.append(f'{indent}</body>')
        indent = indent[:-2]
    lines.append(f'{indent}</body>')
    lines.append('  </worldbody>')

    # Position PD Actuators matching CAD drives (10 total)
    lines.append('  <actuator>')
    for j in ARM_JOINTS:
        eff = float(j["max_effort"])
        lines.append(
            f'    <position name="act_{j["name"]}" joint="{j["name"]}" '
            f'kp="{float(j["stiffness"]):.1f}" kv="{float(j["damping"]):.1f}" forcerange="{-eff:.2f} {eff:.2f}"/>'
        )
    c_eff = float(CAM_HUB_JOINT["max_effort"])
    lines.append(
        f'    <position name="act_{CAM_HUB_JOINT["name"]}" joint="{CAM_HUB_JOINT["name"]}" '
        f'kp="{float(CAM_HUB_JOINT["stiffness"]):.1f}" kv="{float(CAM_HUB_JOINT["damping"]):.1f}" forcerange="{-c_eff:.2f} {c_eff:.2f}"/>'
    )
    for fj in get_finger_joints():
        f_eff = float(fj["max_effort"])
        lines.append(
            f'    <position name="act_{fj["name"]}" joint="{fj["name"]}" '
            f'kp="85.0" kv="4.5" forcerange="{-f_eff:.2f} {f_eff:.2f}"/>'
        )
    lines.append('  </actuator>')
    lines.append('</mujoco>')

    xml_path.write_text("\n".join(lines) + "\n")
    print(f"[MUJOCO] Generated self-contained MJCF -> {xml_path}")
    return xml_path


if __name__ == "__main__":
    build_mujoco_model()
