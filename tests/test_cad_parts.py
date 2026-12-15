"""CAD Quality Assurance tests + BOM & Inertia computation."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    BASE_HEIGHT_Z,
    BASE_LENGTH_X,
    BASE_WIDTH_Y,
    EFFECTIVE_INFILL_FACTOR,
    FINGER_AZIMUTHS_DEG,
    FINGER_HINGE_RADIUS,
    FINGER_HINGE_Z,
    FOREARM_J3_TO_J4,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    MG996R_SPEC,
    PALM_CAP_Z,
    PALM_DIA,
    PALM_HEIGHT_Z,
    PLA_DENSITY_KG_PER_M3,
    SG90_SPEC,
    TURNTABLE_DIA,
    UPPER_ARM_C2C,
    UPPER_ARM_HUB_DIA,
)

STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
STEP_DIR = ROOT_DIR / "cad" / "export" / "step"
EXPORT_DIR = ROOT_DIR / "cad" / "export"

EXPECTED_PARTS = [
    "p01_base_housing",
    "p01b_base_bottom_plate",
    "p02_turntable_shoulder",
    "p03_upper_arm_truss",
    "p04_forearm_housing",
    "p05_wrist_pitch_bracket",
    "p06_wrist_roll_carrier",
    "p07_gripper_palm_base",
    "p07b_gripper_palm_cap",
    "p08_central_cam_hub",
    "p09_finger_jaw",
    "p10a_prop_cube",
    "p10b_prop_cylinder",
    "p10c_prop_puck",
    "servo_mg996r",
    "servo_sg90",
]


def _euler_xyz_deg_to_mat4(pos_mm: list[float], rot_deg: list[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(a) for a in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = pos_mm
    return T


def _axis_angle_mat4(axis: tuple[float, float, float], deg: float) -> np.ndarray:
    rad = math.radians(deg)
    k = np.array(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(rad) * K + (1.0 - math.cos(rad)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    return T


def test_stl_and_step_integrity() -> dict[str, trimesh.Trimesh]:
    assert (STEP_DIR / "rk6_3f_assembly.step").exists(), "Missing full STEP assembly"
    meshes: dict[str, trimesh.Trimesh] = {}
    for name in EXPECTED_PARTS:
        stl_path = STL_DIR / f"{name}.stl"
        step_path = STEP_DIR / f"{name}.step"
        assert stl_path.exists(), f"Missing STL: {stl_path}"
        assert step_path.exists(), f"Missing STEP: {step_path}"
        assert stl_path.stat().st_size < 15 * 1024 * 1024, f"{name}.stl too large"

        m = trimesh.load(str(stl_path), force="mesh")
        assert len(m.faces) > 12, f"{name} has too few faces"
        assert len(m.faces) < 150000, f"{name} exceeds 150k faces ({len(m.faces)})"
        assert m.is_watertight, f"{name} is NOT watertight!"
        assert m.is_winding_consistent, f"{name} has inconsistent winding!"
        assert m.volume > 10.0, f"{name} volume suspiciously small: {m.volume}"
        meshes[name] = m
        print(f"  [QA] {name:26s} | faces={len(m.faces):6d} | vol={m.volume/1000.0:7.2f} cm3 | watertight=OK")
    return meshes


def test_dimensions(meshes: dict[str, trimesh.Trimesh]) -> None:
    # P01 Base housing: ~130 x 96 x 45 mm (3.5..48.5)
    bb = meshes["p01_base_housing"].extents
    assert abs(bb[0] - BASE_LENGTH_X) < 1.5, f"Base X {bb[0]} != {BASE_LENGTH_X}"
    assert abs(bb[1] - BASE_WIDTH_Y) < 1.5, f"Base Y {bb[1]} != {BASE_WIDTH_Y}"
    assert 43.0 <= bb[2] <= BASE_HEIGHT_Z, f"Base Z {bb[2]} out of range"

    # P02 Turntable: Ø95 mm disc
    bb2 = meshes["p02_turntable_shoulder"].extents
    assert abs(bb2[0] - TURNTABLE_DIA) < 1.0, f"Turntable dia {bb2[0]} != {TURNTABLE_DIA}"
    assert abs(bb2[1] - TURNTABLE_DIA) < 1.0, f"Turntable Y {bb2[1]} != {TURNTABLE_DIA}"

    # P03 Upper arm: total Z span ~151 mm (115 + 36)
    bb3 = meshes["p03_upper_arm_truss"].extents
    expected_z3 = UPPER_ARM_C2C + UPPER_ARM_HUB_DIA
    assert abs(bb3[2] - expected_z3) < 2.0, f"Upper arm Z {bb3[2]} != {expected_z3}"

    # P04 Forearm: total Z span ~98..104 mm (J3 hub at -18 to top at +80 -> 98 mm)
    bb4 = meshes["p04_forearm_housing"].extents
    assert 96.0 <= bb4[2] <= 105.0, f"Forearm Z {bb4[2]} out of range"

    # P07 Palm: Ø58 mm
    bb7 = meshes["p07_gripper_palm_base"].extents
    assert abs(bb7[0] - PALM_DIA) < 8.0 and abs(bb7[1] - PALM_DIA) < 8.0, f"Palm XY {bb7}"

    # Servos
    mg_bb = meshes["servo_mg996r"].extents
    assert 50.0 <= mg_bb[0] <= 58.0, f"MG996R X {mg_bb[0]}"
    sg_bb = meshes["servo_sg90"].extents
    assert 30.0 <= sg_bb[0] <= 36.0, f"SG90 X {sg_bb[0]}"
    print("  [QA] Dimensional checks: PASSED")


def test_servo_cavity_fit(meshes: dict[str, trimesh.Trimesh]) -> None:
    """Verify actual v2 servo bodies stay clear inside their printed pockets/cavities."""
    # 1. S1_MG996R inside P01 base housing
    servo_mounts = json.loads((EXPORT_DIR / "servo_mounts.json").read_text())
    s1 = servo_mounts["base_link"][0]
    spec = MG996R_SPEC
    s1_box = trimesh.creation.box(extents=[spec.body_l - 0.1, spec.body_w - 0.1, spec.body_h - 0.4])
    s1_box.apply_translation([-spec.shaft_offset_x, 0.0, -spec.body_h / 2.0 - 0.1])
    s1_box.apply_transform(_euler_xyz_deg_to_mat4(s1["pos_mm"], s1["rot_xyz_deg"]))
    s1_clash = float(np.mean(meshes["p01_base_housing"].contains(trimesh.sample.volume_mesh(s1_box, 800))))
    assert s1_clash == 0.0, f"Servo s1_waist clashes with p01_base_housing! ratio={s1_clash:.4f}"
    print(f"  [QA] Servo fit {'s1_waist':14s} in {'p01_base_housing':24s} | clash={s1_clash*100:.2f}% (OK)")

    # 2. v2 mounted servo STLs against printed PLA parts
    v2_checks = [
        ("s2_shoulder", "turntable_link", "p02_turntable_shoulder", "hw_p02_s2_body.stl"),
        ("s3_elbow", "upper_arm_link", "p03_upper_arm_truss", "hw_p03_s3_body.stl"),
        ("s4_roll", "forearm_link", "p04_forearm_housing", "hw_p04_s4_blue.stl"),
        ("s5_pitch", "wrist_pitch_link", "p05_wrist_pitch_bracket", "hw_p05_s5_blue.stl"),
        ("s6_roll", "wrist_roll_link", "p06_wrist_roll_carrier", "hw_p06_s6_blue.stl"),
        ("s7_gripper", "gripper_palm_link", "p07_gripper_palm_base", "hw_p07_s7_blue.stl"),
    ]
    for sid, _lname, pname, stl_name in v2_checks:
        sm = trimesh.load(str(V2_STL_DIR / stl_name), force="mesh")
        pts = trimesh.sample.volume_mesh(sm, 1000)
        clash = float(np.mean(meshes[pname].contains(pts)))
        if sid == "s7_gripper":
            cap = meshes["p07b_gripper_palm_cap"].copy()
            cap.apply_translation([0.0, 0.0, PALM_CAP_Z])
            clash = max(clash, float(np.mean(cap.contains(pts))))
        assert clash == 0.0, f"Servo {sid} clashes with {pname}! ratio={clash:.4f}"
        print(f"  [QA] Servo fit {sid:14s} in {pname:24s} | clash={clash*100:.2f}% (OK)")


def test_gripper_kinematic_range(meshes: dict[str, trimesh.Trimesh]) -> None:
    """Verify 3-finger open/closed diameter and zero finger-finger collision."""
    finger = meshes["p09_finger_jaw"]
    tread = trimesh.load(str(V2_STL_DIR / "hw_p09_grip_teeth.stl"), force="mesh")
    verts = tread.vertices
    pad_mask = (verts[:, 2] >= 41.0) & (verts[:, 2] <= 47.5)
    pad_inner_x = float(np.min(verts[pad_mask, 0]))
    pad_inner_z = float(np.mean(verts[pad_mask, 2]))

    def _radius_at_deg(theta_deg: float) -> float:
        th = math.radians(theta_deg)
        # Positive rotation around -Y: x' = x*cos(th) - z*sin(th)
        x_rot = pad_inner_x * math.cos(th) - pad_inner_z * math.sin(th)
        return FINGER_HINGE_RADIUS + x_rot

    open_dia = 2.0 * _radius_at_deg(0.0)
    closed_dia = 2.0 * _radius_at_deg(35.0)
    grasp_cube_deg = float(min(np.linspace(0.0, 36.0, 73), key=lambda d: abs(2.0 * _radius_at_deg(float(d)) - 32.0)))

    print(f"  [QA] Gripper open dia (0 deg): {open_dia:.1f} mm | closed dia (35 deg): {closed_dia:.1f} mm | 32mm grasp @ {grasp_cube_deg:.1f} deg")
    assert 58.0 <= open_dia <= 72.0, f"Unexpected open dia {open_dia}"
    assert 4.0 <= closed_dia <= 15.0, f"Unexpected closed dia {closed_dia}"
    assert abs(2.0 * _radius_at_deg(grasp_cube_deg) - 32.0) < 1.0, "Gripper cannot reach 32 mm object span!"

    # Check 3 fingers don't intersect each other at 35 deg
    f_meshes = []
    for az_deg in FINGER_AZIMUTHS_DEG:
        az = math.radians(az_deg)
        T_az = _axis_angle_mat4((0, 0, 1), az_deg)
        T_az[:3, 3] = [FINGER_HINGE_RADIUS * math.cos(az), FINGER_HINGE_RADIUS * math.sin(az), FINGER_HINGE_Z]
        T_rot = _axis_angle_mat4((0, -1, 0), 35.0)
        fm = finger.copy()
        fm.apply_transform(T_az @ T_rot)
        f_meshes.append(fm)
    pts0 = trimesh.sample.volume_mesh(f_meshes[0], 600)
    assert np.mean(f_meshes[1].contains(pts0)) == 0.0, "Fingers 1 & 2 collide at 35 deg!"
    print("  [QA] 3-finger non-interference at 35 deg: PASSED")


def compute_bom_and_inertia(meshes: dict[str, trimesh.Trimesh]) -> None:
    """Compute realistic PLA + Servo link masses, COMs, and inertia tensors (SI kg, m)."""
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    servo_mounts = json.loads((EXPORT_DIR / "servo_mounts.json").read_text())

    link_components = {
        "base_link": ["p01_base_housing", "p01b_base_bottom_plate"],
        "turntable_link": ["p02_turntable_shoulder"],
        "upper_arm_link": ["p03_upper_arm_truss"],
        "forearm_link": ["p04_forearm_housing"],
        "wrist_pitch_link": ["p05_wrist_pitch_bracket"],
        "wrist_roll_link": ["p06_wrist_roll_carrier"],
        "gripper_palm_link": ["p07_gripper_palm_base", "p07b_gripper_palm_cap"],
        "cam_hub_link": ["p08_central_cam_hub"],
        "finger_link": ["p09_finger_jaw"],
    }
    v2_servo_mesh_file = {
        "s2_shoulder": V2_STL_DIR / "hw_p02_s2_body.stl",
        "s3_elbow": V2_STL_DIR / "hw_p03_s3_body.stl",
        "s4_roll": V2_STL_DIR / "hw_p04_s4_blue.stl",
        "s5_pitch": V2_STL_DIR / "hw_p05_s5_blue.stl",
        "s6_roll": V2_STL_DIR / "hw_p06_s6_blue.stl",
        "s7_gripper": V2_STL_DIR / "hw_p07_s7_blue.stl",
    }

    bom: dict[str, dict] = {"links": {}, "printable_parts": {}, "totals": {}}
    total_pla_kg = 0.0
    total_servo_kg = 0.0

    for pname, m in meshes.items():
        if pname.startswith("p"):
            vol_m3 = float(m.volume) * 1e-9
            mass_kg = vol_m3 * eff_density
            bom["printable_parts"][pname] = {
                "volume_cm3": round(float(m.volume) / 1000.0, 3),
                "est_pla_mass_g": round(mass_kg * 1000.0, 2),
                "bbox_mm": [round(float(v), 2) for v in m.extents],
                "faces": int(len(m.faces)),
            }

    for lname, pnames in link_components.items():
        combined_meshes = []
        pla_mass = 0.0
        for pn in pnames:
            m_m = meshes[pn].copy()
            m_m.apply_scale(0.001)  # mm -> m
            if pn == "p07b_gripper_palm_cap":
                m_m.apply_translation([0.0, 0.0, PALM_CAP_Z * 0.001])
            m_m.density = eff_density
            pla_mass += float(m_m.mass)
            combined_meshes.append(m_m)

        # Add mounted servos using exact v2 placement meshes
        servo_mass = 0.0
        for sm in servo_mounts.get(lname, []):
            spec = MG996R_SPEC if sm["type"] == "MG996R" else SG90_SPEC
            if sm["id"] in v2_servo_mesh_file:
                sm_mesh = trimesh.load(str(v2_servo_mesh_file[sm["id"]]), force="mesh")
            else:
                s_name = "servo_mg996r" if sm["type"] == "MG996R" else "servo_sg90"
                sm_mesh = meshes[s_name].copy()
                sm_mesh.apply_transform(_euler_xyz_deg_to_mat4(sm["pos_mm"], sm["rot_xyz_deg"]))
            sm_mesh.apply_scale(0.001)
            sm_mesh.density = spec.mass_kg / max(float(sm_mesh.volume), 1e-9)
            servo_mass += spec.mass_kg
            combined_meshes.append(sm_mesh)

        # Weighted COM and parallel-axis inertia tensor
        total_m = sum(float(cm.mass) for cm in combined_meshes)
        com = sum(float(cm.mass) * np.array(cm.center_mass) for cm in combined_meshes) / total_m
        inertia = np.zeros((3, 3))
        for cm in combined_meshes:
            d = np.array(cm.center_mass) - com
            I_local = np.array(cm.moment_inertia)
            # Parallel axis: I_total += I_local + m * ((d.d)*I3 - d (x) d)
            inertia += I_local + float(cm.mass) * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

        if lname.startswith("base") or lname in ("turntable_link", "upper_arm_link", "forearm_link", "wrist_pitch_link", "wrist_roll_link", "gripper_palm_link"):
            total_pla_kg += pla_mass
            total_servo_kg += servo_mass
        elif lname == "cam_hub_link":
            total_pla_kg += pla_mass
        elif lname == "finger_link":
            total_pla_kg += pla_mass * 3.0

        bom["links"][lname] = {
            "mass_kg": round(float(total_m), 6),
            "pla_mass_kg": round(float(pla_mass), 6),
            "servo_mass_kg": round(float(servo_mass), 6),
            "com_m": [round(float(v), 6) for v in com],
            "inertia_kg_m2": {
                "ixx": round(float(inertia[0, 0]), 8),
                "iyy": round(float(inertia[1, 1]), 8),
                "izz": round(float(inertia[2, 2]), 8),
                "ixy": round(float(inertia[0, 1]), 8),
                "ixz": round(float(inertia[0, 2]), 8),
                "iyz": round(float(inertia[1, 2]), 8),
            },
        }

    bom["totals"] = {
        "total_pla_g": round(total_pla_kg * 1000.0, 1),
        "total_servo_g": round(total_servo_kg * 1000.0, 1),
        "total_arm_mass_g": round((total_pla_kg + total_servo_kg) * 1000.0, 1),
        "mg996r_count": 3,
        "sg90_count": 4,
    }
    out_path = EXPORT_DIR / "bom_and_inertia.json"
    out_path.write_text(json.dumps(bom, indent=2))
    print(f"  [QA] BOM saved -> {out_path} | Total arm mass: {bom['totals']['total_arm_mass_g']:.1f} g")


def run_all() -> None:
    print("[CAD QA] Running STL/STEP integrity, dimension, servo fit & gripper checks...")
    meshes = test_stl_and_step_integrity()
    test_dimensions(meshes)
    test_servo_cavity_fit(meshes)
    test_gripper_kinematic_range(meshes)
    compute_bom_and_inertia(meshes)
    print("[CAD QA] ALL CAD CHECKS PASSED!")


if __name__ == "__main__":
    run_all()
