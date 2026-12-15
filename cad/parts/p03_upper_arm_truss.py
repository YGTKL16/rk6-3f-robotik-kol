"""P03: 152 mm (115 mm C2C) hourglass-waisted Warren truss upper arm & symmetric elbow fork (v2)."""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq

from cad.parameters import (
    UPPER_ARM_C2C,
    UPPER_ARM_HUB_DIA,
    UPPER_ARM_THICKNESS_Y,
)

ELBOW_GAP_HALF_Y = 13.40  # Total centered gap = 26.80 mm for 26.0 mm forearm
ELBOW_OUTER_Y = 25.00
ELBOW_HUB_R = 18.00       # J3=115.0 -> cheek apex Z=133.0 mm


def _build_strut(x0: float, z0: float, x1: float, z1: float, width: float, thickness_y: float) -> cq.Workplane:
    """Build a diagonal strut bar in the XZ plane extruded symmetrically across Y."""
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    ux, uz = dx / length, dz / length
    nx, nz = -uz * (width / 2.0), ux * (width / 2.0)
    # Extend ends by 2.0 mm so intersection into outer chords is watertight
    ex0, ez0 = x0 - ux * 2.0, z0 - uz * 2.0
    ex1, ez1 = x1 + ux * 2.0, z1 + uz * 2.0
    pts = [
        (ex0 + nx, ez0 + nz),
        (ex1 + nx, ez1 + nz),
        (ex1 - nx, ez1 - nz),
        (ex0 - nx, ez0 - nz),
    ]
    return (
        cq.Workplane("XZ")
        .workplane(offset=-thickness_y / 2.0)
        .polyline(pts)
        .close()
        .extrude(thickness_y)
    )


def _build_elbow_cheek(y_start: float, y_end: float) -> cq.Workplane:
    """Build one symmetric elbow fork cheek spanning Y in [y_start, y_end], Z in [93.8, 133.0]."""
    assert y_end > y_start
    thickness = y_end - y_start
    c2c = UPPER_ARM_C2C  # 115.0 mm
    cheek = (
        cq.Workplane("XZ")
        .workplane(offset=-y_end)
        .moveTo(-17.68, 93.80)
        .lineTo(17.68, 93.80)
        .lineTo(ELBOW_HUB_R, c2c)
        .threePointArc((0.0, c2c + ELBOW_HUB_R), (-ELBOW_HUB_R, c2c))
        .close()
        .extrude(thickness)
    )
    return cheek.faces(">Y").edges().chamfer(0.50).faces("<Y").edges().chamfer(0.50)


def build_upper_arm_truss() -> cq.Workplane:
    """Build v2 P03 upper arm Warren truss + elbow fork in upper_arm_link frame (J2=0, J3=115 mm)."""
    r_hub = UPPER_ARM_HUB_DIA / 2.0  # 18.0 mm
    c2c = UPPER_ARM_C2C              # 115.0 mm
    t_y = UPPER_ARM_THICKNESS_Y      # 14.0 mm (Y in [-7.0, +7.0])

    # 1. Lower J2 circular hub + symmetric hourglass-waisted beam (Z=0..94.2)
    hub_j2 = (
        cq.Workplane("XZ")
        .workplane(offset=-t_y / 2.0)
        .center(0.0, 0.0)
        .circle(r_hub)
        .extrude(t_y)
    )
    beam_pts = [
        (18.00, 0.0),
        (17.20, 12.0),
        (16.00, 26.0),
        (15.20, 52.0),
        (16.20, 76.0),
        (17.68, 86.0),
        (17.68, 94.2),
        (-17.68, 94.2),
        (-17.68, 86.0),
        (-16.20, 76.0),
        (-15.20, 52.0),
        (-16.00, 26.0),
        (-17.20, 12.0),
        (-18.00, 0.0),
    ]
    beam = (
        cq.Workplane("XZ")
        .workplane(offset=-t_y / 2.0)
        .polyline(beam_pts)
        .close()
        .extrude(t_y)
    )
    truss_solid = hub_j2.union(beam).faces(">Y").edges().chamfer(0.45).faces("<Y").edges().chamfer(0.45)

    # 2. Central waisted cutout window + 5 alternating 3.2 mm diagonal Warren struts -> 6 crisp bays
    window_pts = [
        (13.2, 19.4),
        (12.8, 26.0),
        (12.2, 52.0),
        (12.8, 76.0),
        (13.4, 84.6),
        (-13.4, 84.6),
        (-12.8, 76.0),
        (-12.2, 52.0),
        (-12.8, 26.0),
        (-13.2, 19.4),
    ]
    window_cut = (
        cq.Workplane("XZ")
        .workplane(offset=-t_y / 2.0 - 1.5)
        .polyline(window_pts)
        .close()
        .extrude(t_y + 3.0)
        .edges("|Y")
        .fillet(1.8)
    )
    truss_hollow = truss_solid.cut(window_cut)

    # Inset beam volume (within outer chords, never protruding past outer chamfered edges)
    strut_clip_pts = [
        (14.5, 18.0),
        (14.3, 26.0),
        (13.7, 52.0),
        (14.3, 76.0),
        (14.8, 86.0),
        (-14.8, 86.0),
        (-14.3, 76.0),
        (-13.7, 52.0),
        (-14.3, 26.0),
        (-14.5, 18.0),
    ]
    strut_clip = (
        cq.Workplane("XZ")
        .workplane(offset=-t_y / 2.0)
        .polyline(strut_clip_pts)
        .close()
        .extrude(t_y)
    )
    strut_segments = [
        (-13.8, 26.0, 13.8, 36.0),
        (13.8, 36.0, -13.8, 46.0),
        (-13.8, 46.0, 13.8, 56.0),
        (13.8, 56.0, -13.8, 66.0),
        (-13.8, 66.0, 13.8, 76.0),
    ]
    for x0, z0, x1, z1 in strut_segments:
        strut = _build_strut(x0, z0, x1, z1, width=3.2, thickness_y=t_y).intersect(strut_clip)
        truss_hollow = truss_hollow.union(strut)

    # 3. Flared elbow fork bridge (Z=85.3..94.2, flaring Y from +-7.0 to +-25.0)
    bridge_yz = [
        (-7.0, 85.30),
        (7.0, 85.30),
        (ELBOW_OUTER_Y, 90.80),
        (ELBOW_OUTER_Y, 94.20),
        (-ELBOW_OUTER_Y, 94.20),
        (-ELBOW_OUTER_Y, 90.80),
    ]
    bridge = (
        cq.Workplane("YZ")
        .workplane(offset=-17.68)
        .polyline(bridge_yz)
        .close()
        .extrude(35.36)
        .faces(">X")
        .edges()
        .chamfer(0.50)
        .faces("<X")
        .edges()
        .chamfer(0.50)
    )

    # 4. Asymmetric elbow fork cheeks leaving centered 26.8 mm forearm gap + -Y flange apron
    cheek_neg = _build_elbow_cheek(-ELBOW_OUTER_Y, -ELBOW_GAP_HALF_Y)
    cheek_pos = _build_elbow_cheek(ELBOW_GAP_HALF_Y, ELBOW_OUTER_Y)
    s3_apron = (
        cq.Workplane("XZ")
        .workplane(offset=16.30)  # Y = -16.30 -> -25.00
        .center(0.0, 86.00)
        .rect(24.80, 19.00)       # X in [-12.40, +12.40], Z in [76.50, 95.50]
        .extrude(8.70)
        .edges("|Y")
        .fillet(2.00)
        .faces("<Y")
        .edges()
        .chamfer(0.45)
        .faces(">Y")
        .edges()
        .chamfer(0.45)
    )

    # 5. Twin sculpted top crest ribs (Z=130.0..134.4, Y=+-19.20)
    crest_pos = (
        cq.Workplane("XY")
        .workplane(offset=130.0)
        .center(0.0, 19.20)
        .rect(9.70, 8.20)
        .extrude(4.40)
        .edges("|Z")
        .fillet(1.0)
        .faces(">Z")
        .edges()
        .chamfer(0.55)
    )
    crest_neg = (
        cq.Workplane("XY")
        .workplane(offset=130.0)
        .center(0.0, -19.20)
        .rect(9.70, 8.20)
        .extrude(4.40)
        .edges("|Z")
        .fillet(1.0)
        .faces(">Z")
        .edges()
        .chamfer(0.55)
    )

    arm_full = (
        truss_hollow.union(bridge)
        .union(cheek_neg)
        .union(s3_apron)
        .union(cheek_pos)
        .union(crest_pos)
        .union(crest_neg)
    )

    # 6. Functional 3D-printable bores, horn pocket, S3_MG996R open-frame pocket & wire pass-through
    j2_shaft_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-t_y / 2.0 - 1.5)
        .center(0.0, 0.0)
        .circle(3.15)
        .extrude(t_y + 3.0)
    )
    j2_horn_pocket = (
        cq.Workplane("XZ")
        .workplane(offset=t_y / 2.0 - 2.4)  # Y = -4.6 -> -7.6
        .center(0.0, 0.0)
        .circle(10.30)
        .extrude(3.0)
    )
    j2_horn_screws = (
        cq.Workplane("XZ")
        .workplane(offset=-t_y / 2.0 - 1.5)
        .pushPoints([(7.0, 0.0), (-7.0, 0.0), (0.0, 7.0), (0.0, -7.0)])
        .circle(1.20)
        .extrude(t_y + 3.0)
    )

    j3_shaft_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-ELBOW_OUTER_Y - 1.5)
        .center(0.0, c2c)
        .circle(3.15)
        .extrude(2.0 * ELBOW_OUTER_Y + 3.0)
    )
    j3_clamp_pos = (
        cq.Workplane("XZ")
        .workplane(offset=-26.0)  # Y = +26.0 -> +18.0
        .pushPoints([(-7.65, c2c), (7.65, c2c)])
        .circle(1.20)
        .extrude(8.0)
    )
    j3_lower_bolts_pos = (
        cq.Workplane("XZ")
        .workplane(offset=-ELBOW_OUTER_Y - 1.5)  # Y = +26.5 -> +13.0 (+Y cheek only)
        .pushPoints([(-11.00, 99.50), (11.00, 99.50)])
        .circle(1.50)
        .extrude(13.5)
    )
    s3_pocket = (
        cq.Workplane("XZ")
        .workplane(offset=16.30)  # Y = -16.30 -> -25.80 (leaves 2.90 mm inner cheek wall)
        .center(0.0, 105.00)
        .rect(20.10, 41.10)
        .extrude(9.50)
        .edges("|Y")
        .fillet(1.40)
    )
    s3_boss_bore = (
        cq.Workplane("XZ")
        .workplane(offset=13.00)  # Y = -13.00 -> -17.50
        .center(0.0, c2c)
        .circle(6.60)
        .extrude(4.50)
    )
    s3_flange_holes = (
        cq.Workplane("XZ")
        .workplane(offset=16.50)  # Y = -16.50 -> -25.80 (8.5 mm tap depth)
        .pushPoints([(-5.0, 80.75), (5.0, 80.75), (-5.0, 129.25), (5.0, 129.25)])
        .circle(1.45)
        .extrude(9.30)
    )
    wire_hole = (
        cq.Workplane("XY")
        .workplane(offset=83.0)
        .circle(3.50)
        .extrude(12.5)
    )

    return (
        arm_full.cut(j2_shaft_bore)
        .cut(j2_horn_pocket)
        .cut(j2_horn_screws)
        .cut(j3_shaft_bore)
        .cut(j3_clamp_pos)
        .cut(j3_lower_bolts_pos)
        .cut(s3_pocket)
        .cut(s3_boss_bore)
        .cut(s3_flange_holes)
        .cut(wire_hole)
    )


def export_stage3() -> None:
    """Build and export Stage 3 STEP, STL, and hardware meshes."""
    from cad.hardware import export_stage3_hardware

    root = Path(__file__).resolve().parents[2]
    step_dir = root / "cad" / "export" / "step"
    stl_dir = root / "cad" / "export" / "stl"
    v2_stl_dir = stl_dir / "v2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    v2_stl_dir.mkdir(parents=True, exist_ok=True)

    p03 = build_upper_arm_truss()
    cq.exporters.export(p03, str(step_dir / "p03_upper_arm_truss.step"))
    cq.exporters.export(p03, str(stl_dir / "p03_upper_arm_truss.stl"), tolerance=0.05, angularTolerance=0.14)
    cq.exporters.export(p03, str(v2_stl_dir / "p03_upper_arm_truss.stl"), tolerance=0.05, angularTolerance=0.14)
    print("  [CAD v2] Exported p03_upper_arm_truss: STEP + STL")

    export_stage3_hardware(v2_stl_dir)


if __name__ == "__main__":
    export_stage3()
