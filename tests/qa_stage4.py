"""Stage 4 Quality Assurance: P04 Forearm Housing, Inline S4_SG90, Ribbon Cable & P03 Sweep Fit."""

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
    PLA_DENSITY_KG_PER_M3,
    UPPER_ARM_C2C,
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


def run_stage4_qa() -> None:
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    hw_names = [
        "hw_p04_elbow_bushing",
        "hw_p04_bolts_dark",
        "hw_p04_bolts_nickel",
        "hw_p04_washers",
        "hw_p04_sockets",
        "hw_p04_wire_brown",
        "hw_p04_wire_red",
        "hw_p04_wire_orange",
        "hw_p04_s4_blue",
        "hw_p04_s4_navy",
        "hw_p04_s4_label_gold",
        "hw_p04_s4_label_black",
        "hw_p04_s4_spline",
        "hw_p04_s4_horn",
        "hw_p04_s4_bearing",
    ]

    print("[STAGE 4 QA] Checking watertightness, winding & face counts...")
    step_path = STEP_DIR / "p04_forearm_housing.step"
    stl_path = V2_STL_DIR / "p04_forearm_housing.stl"
    assert step_path.exists(), f"Missing STEP: {step_path}"
    assert stl_path.exists(), f"Missing STL: {stl_path}"

    p04 = trimesh.load(str(stl_path), force="mesh")
    assert p04.is_watertight, "p04_forearm_housing is NOT watertight!"
    assert p04.is_winding_consistent, "p04_forearm_housing has inconsistent winding!"
    assert 100 < len(p04.faces) < 150000, f"p04 face count out of bounds: {len(p04.faces)}"
    mass_g = (float(p04.volume) * 1e-9) * eff_density * 1000.0
    ext = [round(float(v), 2) for v in p04.extents]
    zb = [round(float(p04.bounds[0][2]), 2), round(float(p04.bounds[1][2]), 2)]
    print(
        f"  [PASS] {'p04_forearm_housing':24s} | faces={len(p04.faces):6d} | bbox={ext} mm | z={zb} | est PLA={mass_g:6.2f} g | watertight=OK"
    )

    hw_meshes: dict[str, trimesh.Trimesh] = {}
    for name in hw_names:
        hw_path = V2_STL_DIR / f"{name}.stl"
        assert hw_path.exists(), f"Missing hardware STL: {hw_path}"
        hm = trimesh.load(str(hw_path), force="mesh")
        assert hm.is_watertight, f"{name} is NOT watertight!"
        assert hm.is_winding_consistent, f"{name} winding inconsistent!"
        print(f"  [PASS] {name:24s} | faces={len(hm.faces):6d} | watertight=OK")
        hw_meshes[name] = hm

    # Dimensional assertions
    assert abs(p04.extents[0] - 36.0) <= 0.3, f"p04 X {p04.extents[0]}"
    assert abs(p04.extents[1] - 26.0) <= 0.3, f"p04 Y {p04.extents[1]}"
    assert abs(p04.extents[2] - 97.85) <= 0.3, f"p04 Z {p04.extents[2]}"
    assert abs(p04.bounds[0][2] - (-18.0)) <= 0.1, f"p04 zmin {p04.bounds[0][2]}"
    assert abs(p04.bounds[1][2] - 79.85) <= 0.2, f"p04 zmax {p04.bounds[1][2]}"
    print("  [PASS] Dimensional & Z-datum assertions: OK")

    # Verify all 8 cooling vents (4 -Y, 4 +Y) pierce cleanly through side walls
    for idx, vz in enumerate((36.0, 41.0, 46.0, 51.0), start=1):
        pts_pos_y = np.array([[0.0, y, vz] for y in np.linspace(9.5, 13.5, 11)])
        pts_neg_y = np.array([[0.0, y, vz] for y in np.linspace(-13.5, -9.5, 11)])
        assert not np.any(p04.contains(pts_pos_y)), f"Forearm vent #{idx} (+Y) at z={vz} blocked!"
        assert not np.any(p04.contains(pts_neg_y)), f"Forearm vent #{idx} (-Y) at z={vz} blocked!"
    print("  [PASS] All 8 forearm cooling vents (4 -Y, 4 +Y) pierced cleanly: OK")

    # Elbow bore check (Y=-14..+14 at (0, 0))
    bore_pts = np.array([[0.0, y, 0.0] for y in np.linspace(-14.0, 14.0, 29)])
    assert not np.any(p04.contains(bore_pts)), "Forearm Ø15.5 mm elbow bore blocked!"
    print("  [PASS] Ø15.5 mm elbow through-bore pierced cleanly: OK")

    # S4_SG90 cradle fit check (shrunk 0.05 mm inside blue housing)
    s4_box = trimesh.creation.box(extents=[22.40, 12.10, 22.60])
    s4_box.apply_translation([0.0, 0.0, 59.75 + 22.70 / 2.0])
    pts_s4 = trimesh.sample.volume_mesh(s4_box, 1000)
    s4_clash = float(np.mean(p04.contains(pts_s4)))
    assert s4_clash == 0.0, f"S4_SG90 clashes with p04_forearm_housing! ratio={s4_clash:.4f}"
    print(f"  [PASS] S4_SG90 cradle fit inside p04 rails: clash={s4_clash*100:.2f}%")

    # P03 vs P04 elbow sweep clearance at J3 = 0, +68 (HOME), -60 deg
    p03 = trimesh.load(str(V2_STL_DIR / "p03_upper_arm_truss.stl"), force="mesh")
    s3_body = trimesh.load(str(V2_STL_DIR / "hw_p03_s3_body.stl"), force="mesh")
    s3_horn = trimesh.load(str(V2_STL_DIR / "hw_p03_s3_horn.stl"), force="mesh")
    s3_spline = trimesh.load(str(V2_STL_DIR / "hw_p03_s3_spline.stl"), force="mesh")
    bushing = hw_meshes["hw_p04_elbow_bushing"]
    pts_p04_local = trimesh.sample.volume_mesh(p04, 1800)
    pts_bush_local = trimesh.sample.volume_mesh(bushing, 900)
    for ang_deg in (0.0, 68.0, -60.0):
        T = _rot_y_mat4(ang_deg, UPPER_ARM_C2C)
        pts_p04_in_p03 = trimesh.transform_points(pts_p04_local, T)
        pts_bush_in_p03 = trimesh.transform_points(pts_bush_local, T)
        clash = float(np.mean(p03.contains(pts_p04_in_p03)))
        c_s3_body = max(float(np.mean(s3_body.contains(pts_p04_in_p03))), float(np.mean(s3_body.contains(pts_bush_in_p03))))
        c_s3_horn = max(float(np.mean(s3_horn.contains(pts_p04_in_p03))), float(np.mean(s3_horn.contains(pts_bush_in_p03))))
        c_s3_spl = max(float(np.mean(s3_spline.contains(pts_p04_in_p03))), float(np.mean(s3_spline.contains(pts_bush_in_p03))))
        assert clash == 0.0, f"P04 clashes with P03 at J3={ang_deg} deg! ratio={clash:.4f}"
        assert c_s3_body == 0.0, f"P04/bushing clashes with S3 body at J3={ang_deg} deg! ratio={c_s3_body:.4f}"
        assert c_s3_horn == 0.0, f"P04/bushing clashes with S3 coupler at J3={ang_deg} deg! ratio={c_s3_horn:.4f}"
        assert c_s3_spl == 0.0, f"P04/bushing clashes with S3 spline at J3={ang_deg} deg! ratio={c_s3_spl:.4f}"
        print(
            f"  [PASS] Elbow sweep @ J3={ang_deg:+5.1f} deg: p03={clash*100:.2f}%, "
            f"s3_body={c_s3_body*100:.2f}%, s3_coupler={c_s3_horn*100:.2f}%, s3_spline={c_s3_spl*100:.2f}%"
        )

    print("[STAGE 4 QA] ALL CHECKS PASSED!")


if __name__ == "__main__":
    run_stage4_qa()
