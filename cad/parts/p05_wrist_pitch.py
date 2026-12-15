"""P05: Compact chamfered wrist pitch U-clevis with oval weight-relief windows (v2)."""

from __future__ import annotations

import cadquery as cq

from cad.parameters import WRIST_PITCH_ARM_GAP_Y, WRIST_PITCH_J4_TO_J5

CLEVIS_HALF_Y = 17.30  # 34.60 mm total outer width
CLEVIS_GAP_HALF_Y = WRIST_PITCH_ARM_GAP_Y / 2.0  # 7.80 mm (15.60 mm gap)
CLEVIS_CHEEK_HALF_X = 12.70


def _build_cheek(y_start: float, y_end: float) -> cq.Workplane:
    """Build one symmetric chamfered wrist pitch cheek spanning Y in [y_start, y_end]."""
    assert y_end > y_start
    j5_z = WRIST_PITCH_J4_TO_J5  # 34.0 mm
    thickness = y_end - y_start
    cheek = (
        cq.Workplane("XZ")
        .workplane(offset=-y_end)
        .moveTo(-CLEVIS_CHEEK_HALF_X, 6.80)
        .lineTo(CLEVIS_CHEEK_HALF_X, 6.80)
        .lineTo(CLEVIS_CHEEK_HALF_X, j5_z)
        .threePointArc((0.0, j5_z + CLEVIS_CHEEK_HALF_X), (-CLEVIS_CHEEK_HALF_X, j5_z))
        .close()
        .extrude(thickness)
    )
    return cheek.faces(">Y").edges().chamfer(0.45).faces("<Y").edges().chamfer(0.45)


def build_wrist_pitch_bracket() -> cq.Workplane:
    """Build v2 P05 U-clevis in wrist_pitch_link frame (J4=0, J5=34.0 mm)."""
    j5_z = WRIST_PITCH_J4_TO_J5

    # 1. Base bridge (Z=0..7.10 mm, 26.0 x 34.6 mm)
    bridge = (
        cq.Workplane("XY")
        .workplane(offset=0.0)
        .rect(26.0, 2.0 * CLEVIS_HALF_Y)
        .extrude(7.10)
        .edges("|Z")
        .fillet(1.5)
        .faces(">Z")
        .edges()
        .chamfer(0.45)
        .faces("<Z")
        .edges()
        .chamfer(0.45)
    )

    # 2. Twin symmetric clevis cheeks (Y = +-7.80..+-17.30)
    cheek_neg = _build_cheek(-CLEVIS_HALF_Y, -CLEVIS_GAP_HALF_Y)
    cheek_pos = _build_cheek(CLEVIS_GAP_HALF_Y, CLEVIS_HALF_Y)
    clevis = bridge.union(cheek_neg).union(cheek_pos)

    # 3. Underside J4 ivory horn pocket (Ø16.4 mm, Z=0..1.80), spline bore & 4x M2 horn screw holes
    j4_horn_pocket = cq.Workplane("XY").workplane(offset=-0.20).circle(8.20).extrude(2.00)
    j4_spline_bore = cq.Workplane("XY").workplane(offset=-0.50).circle(2.60).extrude(8.00)
    j4_horn_screws = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .pushPoints([(6.0, 0.0), (-6.0, 0.0), (0.0, 6.0), (0.0, -6.0)])
        .circle(1.10)
        .extrude(8.00)
    )

    # Recessed S5_SG90 seating pocket in base bridge (Z=3.50..8.00, 1.70 mm floor above horn pocket)
    s5_pocket = (
        cq.Workplane("XY")
        .workplane(offset=3.50)
        .rect(22.90, 12.60)
        .extrude(4.50)
    )

    # 4. Twin oval weight-relief & S5 inspection windows
    oval_windows = (
        cq.Workplane("XZ")
        .workplane(offset=-19.0)
        .center(0.0, 14.0)
        .slot2D(15.6, 8.4, 0.0)
        .extrude(38.0)
    )

    # 5. Coaxial J5 shaft through-bore (Ø6.60 mm) & 4x horizontal clamp pilot holes
    j5_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-19.0)
        .center(0.0, j5_z)
        .circle(3.30)
        .extrude(38.0)
    )
    clamp_neg = (
        cq.Workplane("XZ")
        .workplane(offset=11.30)  # Y = -11.3 -> -18.3
        .pushPoints([(-7.00, j5_z), (7.00, j5_z)])
        .circle(0.90)
        .extrude(7.0)
    )
    clamp_pos = (
        cq.Workplane("XZ")
        .workplane(offset=-18.30)  # Y = +18.3 -> +11.3
        .pushPoints([(-7.00, j5_z), (7.00, j5_z)])
        .circle(0.90)
        .extrude(7.0)
    )

    return (
        clevis.cut(j4_horn_pocket)
        .cut(j4_spline_bore)
        .cut(j4_horn_screws)
        .cut(s5_pocket)
        .cut(oval_windows)
        .cut(j5_bore)
        .cut(clamp_neg)
        .cut(clamp_pos)
    )
