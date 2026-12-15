"""P06: Flared wrist roll carrier housing inline S6_SG90 (links J5 pitch to J6 roll, v2)."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq

from cad.parameters import PRINT_CLEARANCE, SG90_SPEC

CARRIER_HALF_Y = 7.40  # 14.80 mm wide (fits cleanly inside P05's 15.60 mm gap)


def build_wrist_roll_carrier() -> cq.Workplane:
    """Build v2 P06 wrist roll carrier in wrist_roll_link frame (J5=0, J6=34.0 mm)."""
    w_y = 2.0 * CARRIER_HALF_Y  # 14.80 mm

    # 1. Lower J5 rounded ear (Ø26 mm, Z=-13..+13) + flared upper S6 cradle body (Z=0..25)
    j5_ear = (
        cq.Workplane("XZ")
        .workplane(offset=-CARRIER_HALF_Y)
        .center(0.0, 0.0)
        .circle(13.00)
        .extrude(w_y)
    )
    body_pts = [
        (-13.00, 0.0),
        (13.00, 0.0),
        (13.00, 4.0),
        (17.25, 8.5),
        (17.25, 25.0),
        (-17.25, 25.0),
        (-17.25, 8.5),
        (-13.00, 4.0),
    ]
    body = (
        cq.Workplane("XZ")
        .workplane(offset=-CARRIER_HALF_Y)
        .polyline(body_pts)
        .close()
        .extrude(w_y)
    )
    carrier = (
        j5_ear.union(body)
        .faces(">Y")
        .edges()
        .chamfer(0.45)
        .faces("<Y")
        .edges()
        .chamfer(0.45)
    )

    # 2. Coaxial J5 shaft through-bore (Ø6.60 mm)
    j5_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-CARRIER_HALF_Y - 1.5)
        .center(0.0, 0.0)
        .circle(3.30)
        .extrude(w_y + 3.0)
    )

    # 3. Open flush inline S6_SG90 cradle bay (X in [-11.45, +11.45], full Y open, Z=7.55..26.5)
    bay_half_x = SG90_SPEC.body_l / 2.0 + PRINT_CLEARANCE  # 11.45 mm
    s6_cradle_cut = (
        cq.Workplane("XY")
        .workplane(offset=7.55)
        .rect(2.0 * bay_half_x, w_y + 4.0)
        .extrude(19.0)
    )

    # 4. 4x Side S6 clamp bolt thru-holes (Ø2.60 mm @ X=+-14.40, Z=15.50)
    clamp_bolts = (
        cq.Workplane("XZ")
        .workplane(offset=-CARRIER_HALF_Y - 1.5)
        .pushPoints([(-14.40, 15.50), (14.40, 15.50)])
        .circle(1.30)
        .extrude(w_y + 3.0)
    )

    return carrier.cut(j5_bore).cut(s6_cradle_cut).cut(clamp_bolts)


def export_stage5() -> None:
    """Build and export Stage 5 (P05 + P06) STEP, STL, and hardware/servo meshes."""
    from cad.hardware import export_stage5_hardware
    from cad.parts.p05_wrist_pitch import build_wrist_pitch_bracket

    root = Path(__file__).resolve().parents[2]
    step_dir = root / "cad" / "export" / "step"
    stl_dir = root / "cad" / "export" / "stl"
    v2_stl_dir = stl_dir / "v2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    v2_stl_dir.mkdir(parents=True, exist_ok=True)

    p05 = build_wrist_pitch_bracket()
    p06 = build_wrist_roll_carrier()
    for name, wp in (("p05_wrist_pitch_bracket", p05), ("p06_wrist_roll_carrier", p06)):
        cq.exporters.export(wp, str(step_dir / f"{name}.step"))
        cq.exporters.export(wp, str(stl_dir / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
        cq.exporters.export(wp, str(v2_stl_dir / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
        print(f"  [CAD v2] Exported {name}: STEP + STL")

    export_stage5_hardware(v2_stl_dir)


if __name__ == "__main__":
    export_stage5()
