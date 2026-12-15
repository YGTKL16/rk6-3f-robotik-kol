"""P02: Ø95 mm turntable disc + symmetric tapered A-frame shoulder clevis (v2)."""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq

from cad.parameters import (
    SHOULDER_PIVOT_Z,
    SHOULDER_YOKE_GAP_Y,
    TURNTABLE_DIA,
    TURNTABLE_THICKNESS,
)

TURNTABLE_BOLT_PTS: list[tuple[float, float]] = [
    (32.91, 19.0),
    (-32.91, 19.0),
    (-32.91, -19.0),
    (32.91, -19.0),
]

CHEEK_INNER_Y = SHOULDER_YOKE_GAP_Y / 2.0  # 7.40 mm
CHEEK_OUTER_Y = 19.00
CHEEK_HUB_R = 17.00  # J2=38.0 -> top apex at Z=55.00 mm


def _build_cheek(y_start: float, y_end: float) -> cq.Workplane:
    """Build one symmetric tapered A-frame shoulder cheek spanning Y in [y_start, y_end]."""
    assert y_end > y_start
    z_base = 11.60
    z_shoulder = 14.00
    x_base = 27.50
    z_pivot = SHOULDER_PIVOT_Z  # 38.00

    # Exact tangent from (x_base, z_shoulder) to top arc centered at (0, z_pivot), R=17.0
    dx = x_base
    dz = z_shoulder - z_pivot
    dist = math.hypot(dx, dz)
    ang_c = math.atan2(dz, dx)
    alpha = math.acos(CHEEK_HUB_R / dist)
    ang_t = ang_c + alpha
    tx = CHEEK_HUB_R * math.cos(ang_t)
    tz = z_pivot + CHEEK_HUB_R * math.sin(ang_t)

    thickness = y_end - y_start
    # Workplane('XZ') with offset=-y_end sits at Y=+y_end; positive extrude goes along -Y to y_start
    cheek = (
        cq.Workplane("XZ")
        .workplane(offset=-y_end)
        .moveTo(-x_base, z_base)
        .lineTo(x_base, z_base)
        .lineTo(x_base, z_shoulder)
        .lineTo(tx, tz)
        .threePointArc((0.0, z_pivot + CHEEK_HUB_R), (-tx, tz))
        .lineTo(-x_base, z_shoulder)
        .close()
        .extrude(thickness)
    )
    return cheek.faces(">Y").edges().chamfer(0.50).faces("<Y").edges().chamfer(0.50)


def _build_cheek_neg_servo() -> cq.Workplane:
    """Build the -Y shoulder cheek (Y in [-19.0, -7.4]) with compact rear flange ear for S2_MG996R."""
    z_base = 11.60
    z_shoulder = 14.00
    x_front = 27.50
    z_pivot = SHOULDER_PIVOT_Z  # 38.00

    dx = x_front
    dz = z_shoulder - z_pivot
    dist = math.hypot(dx, dz)
    ang_c = math.atan2(dz, dx)
    alpha = math.acos(CHEEK_HUB_R / dist)
    ang_t = ang_c + alpha
    tx = CHEEK_HUB_R * math.cos(ang_t)
    tz = z_pivot + CHEEK_HUB_R * math.sin(ang_t)

    thickness = CHEEK_OUTER_Y - CHEEK_INNER_Y  # 11.60 mm
    cheek = (
        cq.Workplane("XZ")
        .workplane(offset=CHEEK_INNER_Y)  # Y = -7.40; extrude goes along -Y to -19.00
        .moveTo(-x_front, z_base)
        .lineTo(x_front, z_base)
        .lineTo(x_front, z_shoulder)
        .lineTo(tx, tz)
        .threePointArc((0.0, z_pivot + CHEEK_HUB_R), (-8.0, 53.0))
        .lineTo(-39.50, 49.00)
        .lineTo(-39.50, 28.50)
        .lineTo(-25.00, z_shoulder)
        .lineTo(-x_front, z_shoulder)
        .close()
        .extrude(thickness)
    )
    return cheek.faces(">Y").edges().chamfer(0.50).faces("<Y").edges().chamfer(0.50)


def build_turntable_shoulder() -> cq.Workplane:
    """Build v2 P02 turntable + A-frame shoulder in turntable_link frame (J1 at z=0, J2 at z=38 mm)."""
    r_disc = TURNTABLE_DIA / 2.0  # 47.5 mm

    # 1. Turntable disc (z=0..6.0 mm) with clean edge chamfers & concentric trim groove
    disc = (
        cq.Workplane("XY")
        .workplane(offset=0.0)
        .circle(r_disc)
        .extrude(TURNTABLE_THICKNESS)
        .faces(">Z")
        .edges()
        .chamfer(0.55)
        .faces("<Z")
        .edges()
        .chamfer(0.50)
    )
    trim_groove = (
        cq.Workplane("XY")
        .workplane(offset=TURNTABLE_THICKNESS - 0.35)
        .circle(45.80)
        .circle(44.70)
        .extrude(0.50)
    )
    disc = disc.cut(trim_groove)

    # 2. Shoulder base plinth (z=5.5..12.0 mm)
    plinth = (
        cq.Workplane("XY")
        .workplane(offset=5.50)
        .rect(56.0, 38.0)
        .extrude(6.50)
        .edges("|Z")
        .fillet(3.5)
        .faces(">Z")
        .edges()
        .chamfer(0.50)
    )

    # 3. Asymmetric shoulder cheeks: +Y coaxial bearing cheek & -Y open-frame S2_MG996R cheek
    cheek_neg = _build_cheek_neg_servo()
    cheek_pos = _build_cheek(CHEEK_INNER_Y, CHEEK_OUTER_Y)

    body = disc.union(plinth).union(cheek_neg).union(cheek_pos)

    # 4. Underside MG996R circular horn pocket + central spline bore + 4 horn screw holes
    horn_pocket = cq.Workplane("XY").workplane(offset=-0.20).circle(10.30).extrude(2.80)
    spline_bore = cq.Workplane("XY").workplane(offset=-0.50).circle(3.30).extrude(7.50)
    horn_holes = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .pushPoints([(7.0, 0.0), (-7.0, 0.0), (0.0, 7.0), (0.0, -7.0)])
        .circle(1.20)
        .extrude(7.00)
    )

    # 5. Four turntable perimeter M3 clearance thru-holes
    deck_holes = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .pushPoints(TURNTABLE_BOLT_PTS)
        .circle(1.70)
        .extrude(7.00)
    )

    # 6. Coaxial +Y J2 shaft bore (Ø6.3 mm along Y at Z=38.0 mm)
    j2_shaft_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-21.0)
        .center(0.0, SHOULDER_PIVOT_Z)
        .circle(3.15)
        .extrude(42.0)
    )

    # 7. Radial +Y horn clamp pilot holes (Ø2.4 mm at X=±7.09, Z=38.0)
    clamp_pos = (
        cq.Workplane("XZ")
        .workplane(offset=-20.5)  # Y = +20.5 -> +12.5
        .pushPoints([(-7.09, SHOULDER_PIVOT_Z), (7.09, SHOULDER_PIVOT_Z)])
        .circle(1.20)
        .extrude(8.0)
    )

    # 8. Integrated -Y open-frame S2_MG996R gearhead pocket, boss bore & 4x M3 tap holes
    s2_pocket = (
        cq.Workplane("XZ")
        .workplane(offset=10.30)  # Y = -10.30 -> -19.80 (leaves 2.90 mm inner cheek wall)
        .center(-10.0, SHOULDER_PIVOT_Z)
        .rect(41.10, 20.10)
        .extrude(9.50)
        .edges("|Y")
        .fillet(1.40)
    )
    s2_boss_bore = (
        cq.Workplane("XZ")
        .workplane(offset=7.00)  # Y = -7.00 -> -11.50
        .center(0.0, SHOULDER_PIVOT_Z)
        .circle(6.60)
        .extrude(4.50)
    )
    s2_flange_holes = (
        cq.Workplane("XZ")
        .workplane(offset=9.50)  # Y = -9.50 -> -19.80 (9.5 mm tap depth)
        .pushPoints([(-34.25, 33.0), (-34.25, 43.0), (14.25, 33.0), (14.25, 43.0)])
        .circle(1.45)
        .extrude(10.30)
    )

    # 9. Lower A-frame M3 structural bolt thru-holes (Ø3.2 mm at X=±17.25, Z=18.30)
    lower_holes = (
        cq.Workplane("XZ")
        .workplane(offset=-21.0)
        .pushPoints([(-17.25, 18.30), (17.25, 18.30)])
        .circle(1.60)
        .extrude(42.0)
    )

    # 10. Rear internal servo wire routing slot between cheeks (X=-17, |Y|<=3.0, clear of horn pocket)
    cable_slot = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .center(-17.0, 0.0)
        .slot2D(8.0, 6.0, 0.0)
        .extrude(13.0)
    )

    return (
        body.cut(horn_pocket)
        .cut(spline_bore)
        .cut(horn_holes)
        .cut(deck_holes)
        .cut(j2_shaft_bore)
        .cut(clamp_pos)
        .cut(s2_pocket)
        .cut(s2_boss_bore)
        .cut(s2_flange_holes)
        .cut(lower_holes)
        .cut(cable_slot)
    )


def export_stage2() -> None:
    """Build and export Stage 2 STEP, STL, and hardware meshes."""
    from cad.hardware import export_stage2_hardware

    root = Path(__file__).resolve().parents[2]
    step_dir = root / "cad" / "export" / "step"
    stl_dir = root / "cad" / "export" / "stl"
    v2_stl_dir = stl_dir / "v2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    v2_stl_dir.mkdir(parents=True, exist_ok=True)

    p02 = build_turntable_shoulder()
    cq.exporters.export(p02, str(step_dir / "p02_turntable_shoulder.step"))
    cq.exporters.export(p02, str(stl_dir / "p02_turntable_shoulder.stl"), tolerance=0.05, angularTolerance=0.14)
    cq.exporters.export(p02, str(v2_stl_dir / "p02_turntable_shoulder.stl"), tolerance=0.05, angularTolerance=0.14)
    print("  [CAD v2] Exported p02_turntable_shoulder: STEP + STL")

    export_stage2_hardware(v2_stl_dir)


if __name__ == "__main__":
    export_stage2()
