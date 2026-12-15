"""Stage 1 Quality Assurance: P01 Base Housing, P01b Bottom Plate, S1 MG996R & Hardware."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    BASE_BOTTOM_PLATE_T,
    BASE_HEIGHT_Z,
    EFFECTIVE_INFILL_FACTOR,
    MG996R_SPEC,
    PLA_DENSITY_KG_PER_M3,
)

STL_DIR = ROOT_DIR / "cad" / "export" / "stl"
V2_STL_DIR = STL_DIR / "v2"
STEP_DIR = ROOT_DIR / "cad" / "export" / "step"


def run_stage1_qa() -> None:
    eff_density = PLA_DENSITY_KG_PER_M3 * EFFECTIVE_INFILL_FACTOR
    printable_names = ["p01_base_housing", "p01b_base_bottom_plate"]
    hw_names = [
        "hw_p01_washers",
        "hw_p01_bolts",
        "hw_p01_sockets",
        "hw_p01_bearing_seat",
        "hw_p01_bearing_race",
    ]

    meshes: dict[str, trimesh.Trimesh] = {}
    print("[STAGE 1 QA] Checking watertightness, winding & face counts...")
    for name in printable_names:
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
            f"  [PASS] {name:24s} | faces={len(m.faces):6d} | bbox={ext} mm | z={zb} | est PLA={mass_g:6.2f} g | watertight=OK"
        )
        meshes[name] = m

    for name in hw_names:
        hw_path = V2_STL_DIR / f"{name}.stl"
        assert hw_path.exists(), f"Missing hardware STL: {hw_path}"
        hm = trimesh.load(str(hw_path), force="mesh")
        assert hm.is_watertight, f"{name} is NOT watertight!"
        assert hm.is_winding_consistent, f"{name} winding inconsistent!"
        print(f"  [PASS] {name:24s} | faces={len(hm.faces):6d} | watertight=OK")
        meshes[name] = hm

    # Dimensional assertions
    p01 = meshes["p01_base_housing"]
    p01b = meshes["p01b_base_bottom_plate"]
    assert abs(p01.extents[0] - 130.06) <= 0.5, f"p01 X {p01.extents[0]}"
    assert abs(p01.extents[1] - 96.40) <= 0.5, f"p01 Y {p01.extents[1]}"
    assert abs(p01.extents[2] - 45.00) <= 0.2, f"p01 Z {p01.extents[2]}"
    assert abs(p01.bounds[0][2] - BASE_BOTTOM_PLATE_T) <= 0.05
    assert abs(p01.bounds[1][2] - (BASE_HEIGHT_Z - 1.5)) <= 0.05

    assert abs(p01b.extents[0] - 129.80) <= 0.5, f"p01b X {p01b.extents[0]}"
    assert abs(p01b.extents[1] - 96.14) <= 0.5, f"p01b Y {p01b.extents[1]}"
    assert abs(p01b.extents[2] - BASE_BOTTOM_PLATE_T) <= 0.2, f"p01b Z {p01b.extents[2]}"
    assert abs(p01b.bounds[0][2] - 0.0) <= 0.05
    assert abs(p01b.bounds[1][2] - BASE_BOTTOM_PLATE_T) <= 0.05
    print("  [PASS] Dimensional & Z-datum assertions: OK")

    # Verify all 7 vent slots pierce cleanly through BOTH +Y and -Y walls
    for idx, vx in enumerate([i * 6.6 for i in range(-3, 4)], start=1):
        # Cast ray from outside +Y toward center at z=23.0; if pierced, first hit must be < Y=43 (inner rib or opposite wall)
        # Better: check no point along Y in [43, 50] at (vx, y, 23.0) is inside p01
        pts_pos_y = np.array([[vx, y, 23.0] for y in np.linspace(43.0, 50.0, 15)])
        pts_neg_y = np.array([[vx, y, 23.0] for y in np.linspace(-50.0, -43.0, 15)])
        assert not np.any(p01.contains(pts_pos_y)), f"Vent #{idx} (+Y) at x={vx} blocked!"
        assert not np.any(p01.contains(pts_neg_y)), f"Vent #{idx} (-Y) at x={vx} blocked!"
    print("  [PASS] All 14 cooling vents (7 +Y, 7 -Y) pierced cleanly: OK")

    # S1_MG996R servo clearance inside p01 & above p01b (pos=[0, 0, 46.5])
    s = MG996R_SPEC
    box = trimesh.creation.box(extents=[s.body_l - 0.1, s.body_w - 0.1, s.body_h - 0.1])
    box.apply_translation([-s.shaft_offset_x, 0.0, 46.5 - s.body_h / 2.0])
    pts_servo = trimesh.sample.volume_mesh(box, 1200)
    clash_p01 = float(np.mean(p01.contains(pts_servo)))
    clash_p01b = float(np.mean(p01b.contains(pts_servo)))
    assert clash_p01 == 0.0, f"S1_MG996R clashes with p01_base_housing! ratio={clash_p01:.4f}"
    assert clash_p01b == 0.0, f"S1_MG996R clashes with p01b_base_bottom_plate! ratio={clash_p01b:.4f}"
    print(f"  [PASS] S1_MG996R cavity fit: p01 clash={clash_p01*100:.2f}%, p01b clash={clash_p01b*100:.2f}%")

    # P01 & P01b non-overlap check (shrink p01b by 0.05 mm inside boundary so touching Z=3.5 interface isn't sampled)
    p01b_shrunk = p01b.copy()
    p01b_shrunk.apply_translation([0.0, 0.0, -0.05])
    pts_b = trimesh.sample.volume_mesh(p01b_shrunk, 800)
    clash_parts = float(np.mean(p01.contains(pts_b)))
    assert clash_parts == 0.0, f"p01 & p01b overlap! ratio={clash_parts:.4f}"
    print(f"  [PASS] p01 vs p01b overlap check: {clash_parts*100:.2f}%")
    print("[STAGE 1 QA] ALL CHECKS PASSED!")


if __name__ == "__main__":
    run_stage1_qa()
