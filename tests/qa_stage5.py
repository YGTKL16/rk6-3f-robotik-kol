"""Stage 5 Quality Assurance: P05 Wrist Pitch, P06 Wrist Roll, S5/S6 SG90 Fit & Sweep Clearance."""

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
    FOREARM_J3_TO_J4,
    PLA_DENSITY_KG_PER_M3,
    WRIST_PITCH_J4_TO_J5,
)

STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
STEP_DIR = ROOT_DIR / "cad" / "export" / "step"


def _rot_y_mat4(deg: float, z_trans: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    T = np.eye(4)
    T[0, 0], T[0, 2] = c, s
    T[2, 0], T[2, 2] = -s, c
    T[2, 3] = z_trans
    return T


def _rot_z_mat4(deg: float, z_trans: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    T = np.eye(4)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[2, 3] = z_trans
    return T


def run_stage5_qa() -> None:
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    printable = ["p05_wrist_pitch_bracket", "p06_wrist_roll_carrier"]
    hw_names = [
        "hw_p05_s5_blue",
        "hw_p05_s5_navy",
        "hw_p05_s5_caps_blue",
        "hw_p05_s5_brass_rings",
        "hw_p05_s5_shaft",
        "hw_p05_bolts_nickel",
        "hw_p05_bolts_steel",
        "hw_p05_washers",
        "hw_p05_sockets",
        "hw_p06_flange",
        "hw_p06_bearing_ring",
        "hw_p06_horn",
        "hw_p06_carrier_disc",
        "hw_p06_bolts_nickel",
        "hw_p06_washers",
        "hw_p06_sockets",
        "hw_p06_s6_blue",
        "hw_p06_s6_navy",
        "hw_p06_s6_label_gold",
        "hw_p06_s6_label_black",
        "hw_p06_s6_spline",
    ]

    meshes: dict[str, trimesh.Trimesh] = {}
    print("[STAGE 5 QA] Checking watertightness, winding & face counts...")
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

    p05 = meshes["p05_wrist_pitch_bracket"]
    p06 = meshes["p06_wrist_roll_carrier"]

    # Dimensional assertions
    assert abs(p05.extents[0] - 26.0) <= 0.3, f"p05 X {p05.extents[0]}"
    assert abs(p05.extents[1] - 34.6) <= 0.3, f"p05 Y {p05.extents[1]}"
    assert abs(p05.extents[2] - 46.7) <= 0.3, f"p05 Z {p05.extents[2]}"
    assert abs(p05.bounds[0][2] - 0.0) <= 0.05
    assert abs(p05.bounds[1][2] - 46.7) <= 0.2

    assert abs(p06.extents[0] - 34.5) <= 0.3, f"p06 X {p06.extents[0]}"
    assert abs(p06.extents[1] - 14.8) <= 0.3, f"p06 Y {p06.extents[1]}"
    assert abs(p06.extents[2] - 38.0) <= 0.3, f"p06 Z {p06.extents[2]}"
    assert abs(p06.bounds[0][2] - (-13.0)) <= 0.1
    assert abs(p06.bounds[1][2] - 25.0) <= 0.1
    print("  [PASS] Dimensional & Z-datum assertions: OK")

    # S5_SG90 fit inside P05 & S6_SG90 fit inside P06
    s5_box = trimesh.creation.box(extents=[22.40, 12.10, 12.00])
    s5_box.apply_translation([0.0, 0.0, 3.70 + 12.10 / 2.0])
    pts_s5 = trimesh.sample.volume_mesh(s5_box, 800)
    assert float(np.mean(p05.contains(pts_s5))) == 0.0, "S5_SG90 clashes with P05!"
    print("  [PASS] S5_SG90 fit inside P05 clevis: clash=0.00%")

    s6_box = trimesh.creation.box(extents=[22.40, 12.10, 22.60])
    s6_box.apply_translation([0.0, 0.0, 7.75 + 22.70 / 2.0])
    pts_s6 = trimesh.sample.volume_mesh(s6_box, 800)
    assert float(np.mean(p06.contains(pts_s6))) == 0.0, "S6_SG90 clashes with P06!"
    print("  [PASS] S6_SG90 fit inside P06 cradle rails: clash=0.00%")

    # P04 vs P05 roll sweep clearance at J4 = 0, 45, 90 deg (with 0.05 mm Z margin above Z=86)
    p04 = trimesh.load(str(V2_STL_DIR / "p04_forearm_housing.stl"), force="mesh")
    pts_p05_local = trimesh.sample.volume_mesh(p05, 1200)
    for ang_deg in (0.0, 45.0, 90.0):
        T = _rot_z_mat4(ang_deg, FOREARM_J3_TO_J4 + 0.05)
        pts_in_p04 = trimesh.transform_points(pts_p05_local, T)
        clash = float(np.mean(p04.contains(pts_in_p04)))
        assert clash == 0.0, f"P05 clashes with P04 at J4={ang_deg} deg! ratio={clash:.4f}"
        print(f"  [PASS] P04 vs P05 roll clearance @ J4={ang_deg:5.1f} deg: {clash*100:.2f}%")

    # P05 vs P06 wrist pitch sweep clearance at J5 = -90, 0, +84 (HOME), +90 deg
    s5_blue = meshes["hw_p05_s5_blue"]
    s5_navy = meshes["hw_p05_s5_navy"]
    pts_p06_local = trimesh.sample.volume_mesh(p06, 1200)
    for ang_deg in (-90.0, 0.0, 84.0, 90.0):
        T = _rot_y_mat4(ang_deg, WRIST_PITCH_J4_TO_J5)
        pts_in_p05 = trimesh.transform_points(pts_p06_local, T)
        c_p05 = float(np.mean(p05.contains(pts_in_p05)))
        c_s5b = float(np.mean(s5_blue.contains(pts_in_p05)))
        c_s5n = float(np.mean(s5_navy.contains(pts_in_p05)))
        assert c_p05 == 0.0 and c_s5b == 0.0 and c_s5n == 0.0, (
            f"P06 clashes in P05 at J5={ang_deg} deg! p05={c_p05}, s5b={c_s5b}, s5n={c_s5n}"
        )
        print(f"  [PASS] P05 & S5 vs P06 pitch clearance @ J5={ang_deg:+5.1f} deg: 0.00%")

    print("[STAGE 5 QA] ALL CHECKS PASSED!")


if __name__ == "__main__":
    run_stage5_qa()
