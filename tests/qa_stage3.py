"""Stage 3 Quality Assurance: P03 Upper Arm Warren Truss, Elbow Fork, J3 Hub Hardware & P02 Clearance."""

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
    SHOULDER_PIVOT_Z,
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


def run_stage3_qa() -> None:
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    hw_names = [
        "hw_p03_hub_discs",
        "hw_p03_hub_rings",
        "hw_p03_brass_bushings",
        "hw_p03_shaft",
        "hw_p03_bolts_nickel",
        "hw_p03_bolts_dark",
        "hw_p03_washers",
        "hw_p03_sockets",
        "hw_p03_wire_brown",
        "hw_p03_wire_red",
        "hw_p03_wire_orange",
        "hw_p03_s3_body",
        "hw_p03_s3_trim",
        "hw_p03_s3_label_gold",
        "hw_p03_s3_label_black",
        "hw_p03_s3_spline",
        "hw_p03_s3_horn",
    ]

    print("[STAGE 3 QA] Checking watertightness, winding & face counts...")
    step_path = STEP_DIR / "p03_upper_arm_truss.step"
    stl_path = V2_STL_DIR / "p03_upper_arm_truss.stl"
    assert step_path.exists(), f"Missing STEP: {step_path}"
    assert stl_path.exists(), f"Missing STL: {stl_path}"

    p03 = trimesh.load(str(stl_path), force="mesh")
    assert p03.is_watertight, "p03_upper_arm_truss is NOT watertight!"
    assert p03.is_winding_consistent, "p03_upper_arm_truss has inconsistent winding!"
    assert 100 < len(p03.faces) < 150000, f"p03 face count out of bounds: {len(p03.faces)}"
    mass_g = (float(p03.volume) * 1e-9) * eff_density * 1000.0
    ext = [round(float(v), 2) for v in p03.extents]
    zb = [round(float(p03.bounds[0][2]), 2), round(float(p03.bounds[1][2]), 2)]
    print(
        f"  [PASS] {'p03_upper_arm_truss':24s} | faces={len(p03.faces):6d} | bbox={ext} mm | z={zb} | est PLA={mass_g:6.2f} g | watertight=OK"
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
    assert abs(p03.extents[0] - 36.0) <= 0.3, f"p03 X {p03.extents[0]}"
    assert abs(p03.extents[1] - 50.0) <= 0.3, f"p03 Y {p03.extents[1]}"
    assert abs(p03.extents[2] - 152.4) <= 0.5, f"p03 Z {p03.extents[2]}"
    assert abs(p03.bounds[0][2] - (-18.0)) <= 0.1, f"p03 zmin {p03.bounds[0][2]}"
    assert abs(p03.bounds[1][2] - 134.4) <= 0.2, f"p03 zmax {p03.bounds[1][2]}"
    print("  [PASS] Dimensional & Z-datum assertions: OK")

    # Centered 26.8 mm forearm yoke gap check (|Y| <= 13.0 mm, Z in [96.0, 134.0])
    yoke_box = trimesh.creation.box(extents=[36.0, 26.0, 38.0])
    yoke_box.apply_translation([0.0, 0.0, UPPER_ARM_C2C])
    yoke_pts = trimesh.sample.volume_mesh(yoke_box, 1200)
    yoke_clash = float(np.mean(p03.contains(yoke_pts)))
    assert yoke_clash == 0.0, f"P03 forearm yoke gap obstructed! clash={yoke_clash:.4f}"
    print(f"  [PASS] Centered 26.8 mm forearm yoke gap clearance: {yoke_clash*100:.2f}% overlap")

    # Coaxial J2 & J3 shaft bore checks
    j2_pts = np.array([[0.0, y, 0.0] for y in np.linspace(-8.0, 8.0, 21)])
    j3_pts = np.array([[0.0, y, UPPER_ARM_C2C] for y in np.linspace(-26.0, 26.0, 41)])
    assert not np.any(p03.contains(j2_pts)), "Coaxial J2 shaft bore (Z=0) blocked!"
    assert not np.any(p03.contains(j3_pts)), "Coaxial J3 shaft bore (Z=115) blocked!"
    print("  [PASS] Coaxial J2 (Z=0) & J3 (Z=115) shaft bores pierced cleanly: OK")

    # Verify all 6 Warren truss cutout bays are truly open thru-windows
    bay_centers = [(-5.0, 24.0), (6.0, 36.0), (-6.0, 46.0), (6.0, 56.0), (-6.0, 66.0), (5.0, 79.0)]
    bay_pts = np.array([[bx, 0.0, bz] for bx, bz in bay_centers])
    assert not np.any(p03.contains(bay_pts)), f"Warren truss cutout bay blocked! hits={p03.contains(bay_pts)}"
    print("  [PASS] All 6 Warren truss bays open thru-windows: OK")

    # S3_MG996R & coupler pocket fit inside P03
    s3_body = hw_meshes["hw_p03_s3_body"]
    s3_horn = hw_meshes["hw_p03_s3_horn"]
    s3_body_clash = float(np.mean(p03.contains(trimesh.sample.volume_mesh(s3_body, 1500))))
    s3_horn_clash = float(np.mean(p03.contains(trimesh.sample.volume_mesh(s3_horn, 800))))
    assert s3_body_clash == 0.0, f"S3_MG996R overlaps P03! clash={s3_body_clash:.4f}"
    assert s3_horn_clash == 0.0, f"S3 coupler overlaps P03! clash={s3_horn_clash:.4f}"
    print(
        f"  [PASS] S3_MG996R pocket & coupler fit in P03: body={s3_body_clash*100:.2f}%, coupler={s3_horn_clash*100:.2f}%"
    )

    # P03 + S3_MG996R vs P02 + S2_MG996R sweep clearance & S2 horn fit at J2 = 0, +28 (HOME), -45, +60 deg
    p02 = trimesh.load(str(V2_STL_DIR / "p02_turntable_shoulder.stl"), force="mesh")
    s2_body = trimesh.load(str(V2_STL_DIR / "hw_p02_s2_body.stl"), force="mesh")
    s2_horn = trimesh.load(str(V2_STL_DIR / "hw_p02_s2_horn.stl"), force="mesh")
    pts_p03_local = trimesh.sample.volume_mesh(p03, 1800)
    pts_s3_local = trimesh.sample.volume_mesh(s3_body, 1200)
    pts_s2_horn = trimesh.sample.volume_mesh(s2_horn, 800)
    for ang_deg in (0.0, 28.0, -45.0, 60.0):
        T = _rot_y_mat4(ang_deg, SHOULDER_PIVOT_Z)
        pts_p03_in_p02 = trimesh.transform_points(pts_p03_local, T)
        pts_s3_in_p02 = trimesh.transform_points(pts_s3_local, T)
        c_p03_p02 = float(np.mean(p02.contains(pts_p03_in_p02)))
        c_p03_s2 = float(np.mean(s2_body.contains(pts_p03_in_p02)))
        c_s3_p02 = float(np.mean(p02.contains(pts_s3_in_p02)))
        c_s3_s2 = float(np.mean(s2_body.contains(pts_s3_in_p02)))
        pts_horn_in_p03 = trimesh.transform_points(pts_s2_horn, np.linalg.inv(T))
        c_horn = float(np.mean(p03.contains(pts_horn_in_p03)))
        assert c_p03_p02 == 0.0 and c_p03_s2 == 0.0, f"P03 clashes with P02/S2 at J2={ang_deg}: {c_p03_p02}/{c_p03_s2}"
        assert c_s3_p02 == 0.0 and c_s3_s2 == 0.0, f"S3 clashes with P02/S2 at J2={ang_deg}: {c_s3_p02}/{c_s3_s2}"
        assert c_horn == 0.0, f"S2 horn clashes with P03 at J2={ang_deg}: {c_horn}"
        print(
            f"  [PASS] Sweep @ J2={ang_deg:+5.1f} deg: p03/p02={c_p03_p02*100:.2f}%, "
            f"p03/s2={c_p03_s2*100:.2f}%, s3/p02_s2={c_s3_p02*100:.2f}%/{c_s3_s2*100:.2f}%, s2_horn/p03={c_horn*100:.2f}%"
        )

    print("[STAGE 3 QA] ALL CHECKS PASSED!")


if __name__ == "__main__":
    run_stage3_qa()
