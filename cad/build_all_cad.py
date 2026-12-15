"""Build all parametric CadQuery parts, detailed servos, and full assembly."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cadquery as cq

from cad.hardware import (
    build_mg996r_v2_parts,
    build_sg90_v2_parts,
    export_stage1_hardware,
    export_stage2_hardware,
    export_stage3_hardware,
    export_stage4_hardware,
    export_stage5_hardware,
    export_stage6_hardware,
)
from cad.parameters import (
    ARM_JOINTS,
    CAM_HUB_JOINT,
    FINGER_AZIMUTHS_DEG,
    FINGER_HINGE_RADIUS,
    FINGER_HINGE_Z,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    PALM_CAP_Z,
    WORKBENCH_PROPS,
)
from cad.servos import build_mg996r, build_mg996r_parts, build_sg90, build_sg90_parts
from cad.parts.p01_base_housing import BASE_BOLT_PTS, build_base_bottom_plate, build_base_housing
from cad.parts.p02_turntable_shoulder import build_turntable_shoulder
from cad.parts.p03_upper_arm_truss import build_upper_arm_truss
from cad.parts.p04_forearm_housing import build_forearm_housing
from cad.parts.p05_wrist_pitch import build_wrist_pitch_bracket
from cad.parts.p06_wrist_roll import build_wrist_roll_carrier
from cad.parts.p07_gripper_palm import build_gripper_palm_base, build_gripper_palm_cap
from cad.parts.p08_gripper_cam_fingers import build_central_cam_hub, build_finger_jaw
from cad.parts.p10_workbench_props import build_prop_cube, build_prop_cylinder, build_prop_puck

ROOT_DIR = Path(__file__).resolve().parent.parent
EXPORT_STEP_DIR = ROOT_DIR / "cad" / "export" / "step"
EXPORT_STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = EXPORT_STL_DIR / "v2"
EXPORT_DIR = ROOT_DIR / "cad" / "export"

# Exact v2 servo placement per link (pos_mm, euler_xyz_extrinsic_deg)
# MG996R origin: output spline base at Z=0 (+Z shaft, -X bulk).
# SG90 v2 (bottom_centered_v2) origin: centered housing bottom at Z=0 (+Z shaft).
SERVO_MOUNTS = {
    "base_link": [
        {"id": "s1_waist", "type": "MG996R", "pos_mm": [0.0, 0.0, 46.5], "rot_xyz_deg": [0.0, 0.0, 0.0]},
    ],
    "turntable_link": [
        {"id": "s2_shoulder", "type": "MG996R", "pos_mm": [0.0, -10.55, 38.0], "rot_xyz_deg": [-90.0, 0.0, 0.0]},
    ],
    "upper_arm_link": [
        {"id": "s3_elbow", "type": "MG996R", "pos_mm": [0.0, -16.55, 115.0], "rot_xyz_deg": [-90.0, -90.0, 0.0]},
    ],
    "forearm_link": [
        {
            "id": "s4_roll",
            "type": "SG90",
            "pos_mm": [0.0, 0.0, 59.75],
            "rot_xyz_deg": [0.0, 0.0, 0.0],
            "origin": "bottom_centered_v2",
        },
    ],
    "wrist_pitch_link": [
        {
            "id": "s5_pitch",
            "type": "SG90",
            "pos_mm": [0.0, 0.0, 3.70],
            "rot_xyz_deg": [0.0, 0.0, 0.0],
            "origin": "bottom_centered_v2",
        },
    ],
    "wrist_roll_link": [
        {
            "id": "s6_roll",
            "type": "SG90",
            "pos_mm": [0.0, 0.0, 10.50],
            "rot_xyz_deg": [0.0, 0.0, 0.0],
            "origin": "bottom_centered_v2",
        },
    ],
    "gripper_palm_link": [
        {
            "id": "s7_gripper",
            "type": "SG90",
            "pos_mm": [0.0, 0.0, 0.05],
            "rot_xyz_deg": [0.0, 0.0, 0.0],
            "origin": "bottom_centered_v2",
        },
    ],
}


def _cq_location(pos_mm: list[float], rot_xyz_deg: list[float]) -> cq.Location:
    """Create CadQuery Location from extrinsic XYZ Euler angles (deg) and translation (mm)."""
    rx, ry, rz = rot_xyz_deg
    # Apply extrinsic X -> Y -> Z rotation by composing rotations in reverse matrix order
    loc = cq.Location(cq.Vector(0, 0, 0))
    if abs(rx) > 1e-9:
        loc = cq.Location(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), rx) * loc
    if abs(ry) > 1e-9:
        loc = cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), ry) * loc
    if abs(rz) > 1e-9:
        loc = cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), rz) * loc
    return cq.Location(cq.Vector(*pos_mm)) * loc


def _export_part(name: str, wp: cq.Workplane, also_v2: bool = False) -> None:
    step_path = EXPORT_STEP_DIR / f"{name}.step"
    stl_path = EXPORT_STL_DIR / f"{name}.stl"
    cq.exporters.export(wp, str(step_path))
    cq.exporters.export(wp, str(stl_path), tolerance=0.05, angularTolerance=0.14)
    if also_v2:
        cq.exporters.export(wp, str(V2_STL_DIR / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
    print(f"  [CAD v2] Exported {name}: STEP + STL")


def build_all() -> None:
    EXPORT_STEP_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_STL_DIR.mkdir(parents=True, exist_ok=True)
    V2_STL_DIR.mkdir(parents=True, exist_ok=True)

    print("[CAD v2] Building all v2 printable structural parts & props...")
    parts_map: dict[str, cq.Workplane] = {
        "p01_base_housing": build_base_housing(),
        "p01b_base_bottom_plate": build_base_bottom_plate(),
        "p02_turntable_shoulder": build_turntable_shoulder(),
        "p03_upper_arm_truss": build_upper_arm_truss(),
        "p04_forearm_housing": build_forearm_housing(),
        "p05_wrist_pitch_bracket": build_wrist_pitch_bracket(),
        "p06_wrist_roll_carrier": build_wrist_roll_carrier(),
        "p07_gripper_palm_base": build_gripper_palm_base(),
        "p07b_gripper_palm_cap": build_gripper_palm_cap(),
        "p08_central_cam_hub": build_central_cam_hub(),
        "p09_finger_jaw": build_finger_jaw(),
        "p10a_prop_cube": build_prop_cube(WORKBENCH_PROPS[0]["size_mm"][0]),
        "p10b_prop_cylinder": build_prop_cylinder(WORKBENCH_PROPS[1]["size_mm"][0], WORKBENCH_PROPS[1]["size_mm"][2]),
        "p10c_prop_puck": build_prop_puck(WORKBENCH_PROPS[2]["size_mm"][0], WORKBENCH_PROPS[2]["size_mm"][2]),
    }

    for name, wp in parts_map.items():
        _export_part(name, wp, also_v2=True)

    print("[CAD v2] Building reference MG996R & SG90 servo models + all Stage 1-6 hardware STLs...")
    mg_unified = build_mg996r(include_horn=True)
    sg_unified = build_sg90(include_horn=True)
    _export_part("servo_mg996r", mg_unified)
    _export_part("servo_sg90", sg_unified)

    mg_parts = build_mg996r_parts(include_horn=True)
    for sub, wp in mg_parts.items():
        cq.exporters.export(wp, str(EXPORT_STL_DIR / f"servo_mg996r_{sub}.stl"), tolerance=0.05, angularTolerance=0.15)

    sg_parts = build_sg90_parts(include_horn=True)
    for sub, wp in sg_parts.items():
        cq.exporters.export(wp, str(EXPORT_STL_DIR / f"servo_sg90_{sub}.stl"), tolerance=0.05, angularTolerance=0.15)

    export_stage1_hardware(V2_STL_DIR, BASE_BOLT_PTS)
    export_stage2_hardware(V2_STL_DIR)
    export_stage3_hardware(V2_STL_DIR)
    export_stage4_hardware(V2_STL_DIR)
    export_stage5_hardware(V2_STL_DIR)
    export_stage6_hardware(V2_STL_DIR)

    # Save v2 servo mount metadata JSON
    servo_meta_path = EXPORT_DIR / "servo_mounts.json"
    servo_meta_path.write_text(json.dumps(SERVO_MOUNTS, indent=2))
    print(f"[CAD v2] Wrote {servo_meta_path}")

    # Build full color-coded CadQuery Assembly in HOME pose
    print("[CAD v2] Assembling full RK6-3F v2 STEP assembly in HOME pose...")
    pla_color = cq.Color(0.12, 0.14, 0.18, 1.0)
    pla_alt = cq.Color(0.18, 0.21, 0.26, 1.0)
    mg_color = cq.Color(0.08, 0.09, 0.11, 1.0)
    sg_color = cq.Color(0.06, 0.36, 0.88, 0.90)
    alu_color = cq.Color(0.74, 0.78, 0.82, 1.0)
    brass_color = cq.Color(0.80, 0.60, 0.20, 1.0)
    gold_color = cq.Color(0.78, 0.56, 0.12, 1.0)

    mg_v2_disc = build_mg996r_v2_parts(horn_mode="disc")
    mg_v2_coupler = build_mg996r_v2_parts(horn_mode="coupler")
    sg_v2_bearing = build_sg90_v2_parts(include_horn=True, include_bearing=True)
    sg_v2_horn = build_sg90_v2_parts(include_horn=True, include_bearing=False)
    sg_v2_plain = build_sg90_v2_parts(include_horn=False, include_bearing=False)
    s5_compact_body = cq.Workplane("XY").rect(22.5, 12.2).extrude(12.1).edges("|Z").fillet(0.80)

    def _add_servo(assy: cq.Assembly, parent_loc: cq.Location, mount: dict, prefix: str) -> None:
        m_loc = parent_loc * _cq_location(mount["pos_mm"], mount["rot_xyz_deg"])
        sid = mount["id"]
        if sid == "s1_waist":
            assy.add(mg_parts["body"], name=f"{prefix}_body", loc=m_loc, color=mg_color)
            assy.add(mg_parts["spline"], name=f"{prefix}_spline", loc=m_loc, color=brass_color)
            assy.add(mg_parts["label"], name=f"{prefix}_label", loc=m_loc, color=gold_color)
        elif sid in ("s2_shoulder", "s3_elbow"):
            sub_map = mg_v2_disc if sid == "s2_shoulder" else mg_v2_coupler
            assy.add(sub_map["body"], name=f"{prefix}_body", loc=m_loc, color=mg_color)
            assy.add(sub_map["spline"], name=f"{prefix}_spline", loc=m_loc, color=brass_color)
            assy.add(sub_map["horn"], name=f"{prefix}_horn", loc=m_loc, color=alu_color)
            assy.add(sub_map["label_gold"], name=f"{prefix}_label", loc=m_loc, color=gold_color)
        elif sid == "s5_pitch":
            assy.add(s5_compact_body, name=f"{prefix}_body", loc=m_loc, color=sg_color)
        else:
            sub_map = sg_v2_bearing if sid == "s4_roll" else (sg_v2_horn if sid == "s6_roll" else sg_v2_plain)
            assy.add(sub_map["blue"], name=f"{prefix}_body", loc=m_loc, color=sg_color)
            assy.add(sub_map["spline"], name=f"{prefix}_spline", loc=m_loc, color=brass_color)
            if "horn" in sub_map:
                assy.add(sub_map["horn"], name=f"{prefix}_horn", loc=m_loc, color=cq.Color(0.92, 0.90, 0.80, 1.0))

    assy = cq.Assembly(name="RK6_3F_v2")
    loc = cq.Location(cq.Vector(0, 0, 0))
    assy.add(parts_map["p01_base_housing"], name="p01_base_housing", loc=loc, color=pla_color)
    assy.add(parts_map["p01b_base_bottom_plate"], name="p01b_base_bottom_plate", loc=loc, color=pla_alt)
    _add_servo(assy, loc, SERVO_MOUNTS["base_link"][0], "s1_waist")

    link_parts = [
        ("turntable_link", "p02_turntable_shoulder", pla_color),
        ("upper_arm_link", "p03_upper_arm_truss", pla_color),
        ("forearm_link", "p04_forearm_housing", pla_color),
        ("wrist_pitch_link", "p05_wrist_pitch_bracket", pla_alt),
        ("wrist_roll_link", "p06_wrist_roll_carrier", pla_alt),
        ("gripper_palm_link", "p07_gripper_palm_base", pla_color),
    ]
    for idx, (jdef, q_deg) in enumerate(zip(ARM_JOINTS, HOME_ARM_DEG)):
        lname, pname, col = link_parts[idx]
        t_loc = cq.Location(cq.Vector(*jdef["xyz_mm"]))
        r_loc = cq.Location(cq.Vector(0, 0, 0), cq.Vector(*jdef["axis"]), q_deg)
        loc = loc * t_loc * r_loc
        assy.add(parts_map[pname], name=pname, loc=loc, color=col)
        for m in SERVO_MOUNTS.get(lname, []):
            _add_servo(assy, loc, m, m["id"])

    # Palm cap (Z=19.60 mm) + cam hub (Z=25.50 mm) + 3 fingers
    cap_loc = loc * cq.Location(cq.Vector(0, 0, PALM_CAP_Z))
    assy.add(parts_map["p07b_gripper_palm_cap"], name="p07b_gripper_palm_cap", loc=cap_loc, color=pla_alt)
    cam_loc = loc * cq.Location(cq.Vector(0, 0, 25.5))
    assy.add(parts_map["p08_central_cam_hub"], name="p08_central_cam_hub", loc=cam_loc, color=alu_color)

    for f_idx, az_deg in enumerate(FINGER_AZIMUTHS_DEG, start=1):
        az = math.radians(az_deg)
        fx = FINGER_HINGE_RADIUS * math.cos(az)
        fy = FINGER_HINGE_RADIUS * math.sin(az)
        f_hinge = (
            loc
            * cq.Location(cq.Vector(fx, fy, FINGER_HINGE_Z))
            * cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), az_deg)
            * cq.Location(cq.Vector(0, 0, 0), cq.Vector(0, -1, 0), HOME_GRIP_DEG)
        )
        assy.add(parts_map["p09_finger_jaw"], name=f"p09_finger_{f_idx}", loc=f_hinge, color=pla_alt)

    assy_step_path = EXPORT_STEP_DIR / "rk6_3f_assembly.step"
    assy.save(str(assy_step_path))
    print(f"[CAD] Saved full STEP assembly: {assy_step_path}")


if __name__ == "__main__":
    build_all()
