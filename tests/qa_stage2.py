"""Stage 2 Quality Assurance: P02 Turntable & A-Frame Shoulder, Coaxial Hub Hardware & Stack Fit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    BASE_HEIGHT_Z,
    EFFECTIVE_INFILL_FACTOR,
    PLA_DENSITY_KG_PER_M3,
    SHOULDER_PIVOT_Z,
    TURNTABLE_DIA,
)

STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
STEP_DIR = ROOT_DIR / "cad" / "export" / "step"


def run_stage2_qa() -> None:
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    hw_names = [
        "hw_p02_trim_ring",
        "hw_p02_hub_discs",
        "hw_p02_hub_rings",
        "hw_p02_brass_bushings",
        "hw_p02_shaft",
        "hw_p02_bolts_nickel",
        "hw_p02_bolts_dark",
        "hw_p02_washers",
        "hw_p02_sockets",
        "hw_p02_wire_brown",
        "hw_p02_wire_red",
        "hw_p02_wire_orange",
        "hw_p02_s2_body",
        "hw_p02_s2_trim",
        "hw_p02_s2_label_gold",
        "hw_p02_s2_label_black",
        "hw_p02_s2_spline",
        "hw_p02_s2_horn",
    ]

    print("[STAGE 2 QA] Checking watertightness, winding & face counts...")
    step_path = STEP_DIR / "p02_turntable_shoulder.step"
    stl_path = V2_STL_DIR / "p02_turntable_shoulder.stl"
    assert step_path.exists(), f"Missing STEP: {step_path}"
    assert stl_path.exists(), f"Missing STL: {stl_path}"

    p02 = trimesh.load(str(stl_path), force="mesh")
    assert p02.is_watertight, "p02_turntable_shoulder is NOT watertight!"
    assert p02.is_winding_consistent, "p02_turntable_shoulder has inconsistent winding!"
    assert 100 < len(p02.faces) < 150000, f"p02 face count out of bounds: {len(p02.faces)}"
    mass_g = (float(p02.volume) * 1e-9) * eff_density * 1000.0
    ext = [round(float(v), 2) for v in p02.extents]
    zb = [round(float(p02.bounds[0][2]), 2), round(float(p02.bounds[1][2]), 2)]
    print(
        f"  [PASS] {'p02_turntable_shoulder':24s} | faces={len(p02.faces):6d} | bbox={ext} mm | z={zb} | est PLA={mass_g:6.2f} g | watertight=OK"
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
    assert abs(p02.extents[0] - TURNTABLE_DIA) <= 0.3, f"p02 X {p02.extents[0]}"
    assert abs(p02.extents[1] - TURNTABLE_DIA) <= 0.3, f"p02 Y {p02.extents[1]}"
    assert abs(p02.extents[2] - 55.0) <= 0.2, f"p02 Z {p02.extents[2]}"
    assert abs(p02.bounds[0][2] - 0.0) <= 0.05, f"p02 zmin {p02.bounds[0][2]}"
    assert abs(p02.bounds[1][2] - 55.0) <= 0.05, f"p02 zmax {p02.bounds[1][2]}"
    print("  [PASS] Dimensional & Z-datum assertions: OK")

    # Centered 14.8 mm yoke gap check (|Y| <= 7.0 mm, Z in [16.0, 54.0] clear for P03)
    yoke_box = trimesh.creation.box(extents=[36.0, 14.0, 38.0])
    yoke_box.apply_translation([0.0, 0.0, 35.0])
    yoke_pts = trimesh.sample.volume_mesh(yoke_box, 1200)
    yoke_clash = float(np.mean(p02.contains(yoke_pts)))
    assert yoke_clash == 0.0, f"P02 yoke gap obstructed! clash={yoke_clash:.4f}"
    print(f"  [PASS] Centered 14.8 mm yoke gap clearance check: {yoke_clash*100:.2f}% overlap")

    # Coaxial J2 shaft bore check along Y in [-20, +20] at (0, y, 38.0)
    bore_pts = np.array([[0.0, y, SHOULDER_PIVOT_Z] for y in np.linspace(-20.0, 20.0, 41)])
    assert not np.any(p02.contains(bore_pts)), "Coaxial J2 shaft bore at Z=38 is blocked!"
    print("  [PASS] Coaxial J2 shaft bore (Y=-20..+20 at Z=38) pierced cleanly: OK")

    # S2_MG996R open-frame pocket fit & 4x flange hole checks
    s2_body = hw_meshes["hw_p02_s2_body"]
    pts_s2 = trimesh.sample.volume_mesh(s2_body, 1500)
    s2_p02_clash = float(np.mean(p02.contains(pts_s2)))
    assert s2_p02_clash == 0.0, f"S2_MG996R overlaps p02! clash={s2_p02_clash:.4f}"
    print(f"  [PASS] S2_MG996R open-frame pocket fit in p02: clash={s2_p02_clash*100:.2f}%")

    for hx, hz in ((-34.25, 33.0), (-34.25, 43.0), (14.25, 33.0), (14.25, 43.0)):
        h_pts = np.array([[hx, y, hz] for y in np.linspace(-18.5, -10.5, 17)])
        assert not np.any(p02.contains(h_pts)), f"S2 flange hole at ({hx}, {hz}) is blocked!"
    print("  [PASS] All 4 S2 flange mounting holes pierced cleanly: OK")

    # Stage 1 + Stage 2 stack clearance check (P02 & S2 mounted at Z = +50.0 mm)
    p01 = trimesh.load(str(V2_STL_DIR / "p01_base_housing.stl"), force="mesh")
    race = trimesh.load(str(V2_STL_DIR / "hw_p01_bearing_race.stl"), force="mesh")
    p02_stacked = p02.copy()
    p02_stacked.apply_translation([0.0, 0.0, BASE_HEIGHT_Z + 0.05])  # 0.05 mm Z margin at touching datum
    pts_stack = trimesh.sample.volume_mesh(p02_stacked, 1500)
    clash_p01 = float(np.mean(p01.contains(pts_stack)))
    clash_race = float(np.mean(race.contains(pts_stack)))
    s2_stacked = s2_body.copy()
    s2_stacked.apply_translation([0.0, 0.0, BASE_HEIGHT_Z + 0.05])
    clash_s2_p01 = float(np.mean(p01.contains(trimesh.sample.volume_mesh(s2_stacked, 1000))))
    assert clash_p01 == 0.0, f"P02 overlaps P01! ratio={clash_p01:.4f}"
    assert clash_race == 0.0, f"P02 overlaps bearing race! ratio={clash_race:.4f}"
    assert clash_s2_p01 == 0.0, f"S2_MG996R overlaps P01! ratio={clash_s2_p01:.4f}"
    print(
        f"  [PASS] Stage 1 + Stage 2 stack clearance: p01={clash_p01*100:.2f}%, "
        f"bearing_race={clash_race*100:.2f}%, s2_vs_p01={clash_s2_p01*100:.2f}%"
    )
    print("[STAGE 2 QA] ALL CHECKS PASSED!")


if __name__ == "__main__":
    run_stage2_qa()
