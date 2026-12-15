"""Stage 6 Quality Assurance: P07 Palm, P07b Cap, P08 Cam, P09 Fingers, Hardware & Grasp Range."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    EFFECTIVE_INFILL_FACTOR,
    FINGER_AZIMUTHS_DEG,
    FINGER_HINGE_RADIUS,
    FINGER_HINGE_Z,
    PLA_DENSITY_KG_PER_M3,
    WRIST_ROLL_J5_TO_J6,
)

STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
STEP_DIR = ROOT_DIR / "cad" / "export" / "step"


def _rot_y_mat4(deg: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    T = np.eye(4)
    T[0, 0], T[0, 2] = c, s
    T[2, 0], T[2, 2] = -s, c
    return T


def _rot_z_mat4(deg: float, z_trans: float = 0.0) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    T = np.eye(4)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[2, 3] = z_trans
    return T


def run_stage6_qa() -> None:
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    printable = [
        "p07_gripper_palm_base",
        "p07b_gripper_palm_cap",
        "p08_central_cam_hub",
        "p09_finger_jaw",
    ]
    hw_names = [
        "hw_p07_standoffs",
        "hw_p07_guide_posts",
        "hw_p07_hinge_pins",
        "hw_p07_brass_nuts",
        "hw_p07_bolts_nickel",
        "hw_p07_washers",
        "hw_p07_sockets",
        "hw_p07_s7_blue",
        "hw_p07_s7_navy",
        "hw_p07_s7_label_gold",
        "hw_p07_s7_label_black",
        "hw_p07_s7_spline",
        "hw_p08_cam_pins",
        "hw_p08_bolt_nickel",
        "hw_p08_washer",
        "hw_p08_socket",
        "hw_p09_cam_roller",
        "hw_p09_grip_pad",
        "hw_p09_grip_teeth",
    ]

    meshes: dict[str, trimesh.Trimesh] = {}
    print("[STAGE 6 QA] Checking watertightness, winding & face counts...")
    for name in printable:
        step_path = STEP_DIR / f"{name}.step"
        stl_path = V2_STL_DIR / f"{name}.stl"
        assert step_path.exists(), f"Missing STEP: {step_path}"
        assert stl_path.exists(), f"Missing STL: {stl_path}"
        m = trimesh.load(str(stl_path), force="mesh")
        assert m.is_watertight, f"{name} is NOT watertight!"
        assert m.is_winding_consistent, f"{name} has inconsistent winding!"
        assert 100 < len(m.faces) < 150000, f"{name} face count out of bounds: {len(m.faces)}"
        mass_g = (float(m.volume) * 1e-9) * eff_density * 1000.0
        ext = [round(float(v), 2) for v in m.extents]
        zb = [round(float(m.bounds[0][2]), 2), round(float(m.bounds[1][2]), 2)]
        print(
            f"  [PASS] {name:26s} | faces={len(m.faces):6d} | bbox={ext} mm | z={zb} | est PLA={mass_g:6.2f} g | watertight=OK"
        )
        meshes[name] = m

    for name in hw_names:
        hw_path = V2_STL_DIR / f"{name}.stl"
        assert hw_path.exists(), f"Missing hardware STL: {hw_path}"
        hm = trimesh.load(str(hw_path), force="mesh")
        assert hm.is_watertight, f"{name} is NOT watertight!"
        assert hm.is_winding_consistent, f"{name} winding inconsistent!"
        print(f"  [PASS] {name:26s} | faces={len(hm.faces):6d} | watertight=OK")
        meshes[name] = hm

    p07 = meshes["p07_gripper_palm_base"]
    p07b = meshes["p07b_gripper_palm_cap"]
    p08 = meshes["p08_central_cam_hub"]
    p09 = meshes["p09_finger_jaw"]
    pad = meshes["hw_p09_grip_pad"]

    # Dimensional assertions
    assert 48.0 <= p07.extents[0] <= 55.0 and 54.0 <= p07.extents[1] <= 62.0 and 18.5 <= p07.extents[2] <= 20.5, p07.extents
    assert abs(p07b.extents[0] - 35.0) <= 0.3 and abs(p07b.extents[2] - 2.8) <= 0.2, p07b.extents
    assert 28.0 <= p08.extents[0] <= 32.0 and 8.5 <= p08.extents[2] <= 10.0, p08.extents
    assert 26.0 <= p09.extents[0] <= 31.0 and abs(p09.extents[1] - 11.0) <= 0.3 and 52.0 <= p09.extents[2] <= 55.0, p09.extents
    print("  [PASS] Dimensional assertions: OK")

    # S7_SG90 fit inside P07 & P07b
    s7_box = trimesh.creation.box(extents=[22.40, 12.10, 22.60])
    s7_box.apply_translation([0.0, 0.0, 0.05 + 22.70 / 2.0])
    pts_s7 = trimesh.sample.volume_mesh(s7_box, 800)
    assert float(np.mean(p07.contains(pts_s7))) == 0.0, "S7_SG90 clashes with P07!"
    p07b_shifted = p07b.copy()
    p07b_shifted.apply_translation([0.0, 0.0, 19.60])
    assert float(np.mean(p07b_shifted.contains(pts_s7))) == 0.0, "S7_SG90 clashes with P07b!"
    print("  [PASS] S7_SG90 fit inside P07 & P07b: clash=0.00%")

    # 3-Finger kinematic range using inner rubber tread contact face
    pv = meshes["hw_p09_grip_teeth"].vertices
    pad_mask = (pv[:, 2] >= 41.0) & (pv[:, 2] <= 47.5)
    pad_inner_x = float(np.min(pv[pad_mask, 0]))
    pad_inner_z = float(np.mean(pv[pad_mask, 2]))

    def _radius_at(deg: float) -> float:
        th = math.radians(deg)
        return FINGER_HINGE_RADIUS + (pad_inner_x * math.cos(th) - pad_inner_z * math.sin(th))

    open_dia = 2.0 * _radius_at(0.0)
    closed_dia = 2.0 * _radius_at(35.0)
    grasp_deg = min(np.linspace(0.0, 36.0, 73), key=lambda d: abs(2.0 * _radius_at(float(d)) - 32.0))
    print(
        f"  [PASS] Gripper range: open={open_dia:.1f} mm | closed(35 deg)={closed_dia:.1f} mm | 32mm cube @ {grasp_deg:.1f} deg"
    )
    assert 58.0 <= open_dia <= 72.0, f"Open dia {open_dia} out of range"
    assert 4.0 <= closed_dia <= 15.0, f"Closed dia {closed_dia} out of range"

    # Finger-to-finger collision at 35 deg & finger-to-palm (p07) clearance at 0, 20, 35 deg
    pts_f_local = trimesh.sample.volume_mesh(p09, 1000)
    for th_deg in (0.0, 20.0, 35.0):
        az = math.radians(FINGER_AZIMUTHS_DEG[0])
        T_f = _rot_z_mat4(FINGER_AZIMUTHS_DEG[0], FINGER_HINGE_Z)
        T_f[:3, 3] = [FINGER_HINGE_RADIUS * math.cos(az), FINGER_HINGE_RADIUS * math.sin(az), FINGER_HINGE_Z]
        T_f = T_f @ _rot_y_mat4(-th_deg)
        pts_in_palm = trimesh.transform_points(pts_f_local, T_f)
        clash_palm = float(np.mean(p07.contains(pts_in_palm)))
        assert clash_palm == 0.0, f"Finger clashes with P07 at {th_deg} deg! ratio={clash_palm:.4f}"
    print("  [PASS] Finger vs P07 palm clearance @ 0, 20, 35 deg: 0.00%")

    f_meshes = []
    for az_deg in FINGER_AZIMUTHS_DEG:
        az = math.radians(az_deg)
        T_f = _rot_z_mat4(az_deg, FINGER_HINGE_Z)
        T_f[:3, 3] = [FINGER_HINGE_RADIUS * math.cos(az), FINGER_HINGE_RADIUS * math.sin(az), FINGER_HINGE_Z]
        T_f = T_f @ _rot_y_mat4(-35.0)
        fm = p09.copy()
        fm.apply_transform(T_f)
        f_meshes.append(fm)
    pts0 = trimesh.sample.volume_mesh(f_meshes[0], 600)
    assert float(np.mean(f_meshes[1].contains(pts0))) == 0.0, "Fingers 1 & 2 collide at 35 deg!"
    print("  [PASS] 3-finger non-interference @ 35 deg closed: 0.00%")

    # P06 vs P07 wrist roll clearance
    p06 = trimesh.load(str(V2_STL_DIR / "p06_wrist_roll_carrier.stl"), force="mesh")
    pts_p07 = trimesh.sample.volume_mesh(p07, 1000)
    for ang_deg in (0.0, 60.0, 120.0):
        T = _rot_z_mat4(ang_deg, WRIST_ROLL_J5_TO_J6 + 0.05)
        assert float(np.mean(p06.contains(trimesh.transform_points(pts_p07, T)))) == 0.0
    print("  [PASS] P06 vs P07 wrist roll clearance @ 0, 60, 120 deg: 0.00%")

    print("[STAGE 6 QA] ALL CHECKS PASSED!")


if __name__ == "__main__":
    run_stage6_qa()
