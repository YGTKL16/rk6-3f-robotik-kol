"""P04: Tapered forearm housing with Ø15.5 mm elbow bore, cooling vents & inline S4_SG90 cradle (v2)."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq

from cad.parameters import (
    FOREARM_ELBOW_BORE_DIA,
    FOREARM_HUB_DIA,
    PRINT_CLEARANCE,
    SG90_SPEC,
)

FOREARM_HUB_R = FOREARM_HUB_DIA / 2.0  # 18.00 mm
FOREARM_HALF_Y = 13.00                 # 26.00 mm wide (fits P03's 26.80 mm fork gap)
FOREARM_SHAFT_HALF_X = 13.00
FOREARM_TOP_Z = 79.85
SG90_BAY_Z0 = 59.55                    # 0.20 mm clearance beneath S4_SG90 at Z=59.75


def build_forearm_housing() -> cq.Workplane:
    """Build v2 P04 forearm housing in forearm_link frame (J3=0, J4=86.0 mm)."""
    w_y = 2.0 * FOREARM_HALF_Y  # 26.00 mm

    # 1. Outer tapered forearm body (Ø36 mm elbow hub -> 26x26 mm forearm shaft up to Z=79.85)
    elbow_hub = (
        cq.Workplane("XZ")
        .workplane(offset=-FOREARM_HALF_Y)
        .center(0.0, 0.0)
        .circle(FOREARM_HUB_R)
        .extrude(w_y)
    )
    shaft_pts = [
        (-FOREARM_HUB_R, 0.0),
        (FOREARM_HUB_R, 0.0),
        (FOREARM_HUB_R, 12.0),
        (FOREARM_SHAFT_HALF_X, 30.0),
        (FOREARM_SHAFT_HALF_X, FOREARM_TOP_Z),
        (-FOREARM_SHAFT_HALF_X, FOREARM_TOP_Z),
        (-FOREARM_SHAFT_HALF_X, 30.0),
        (-FOREARM_HUB_R, 12.0),
    ]
    shaft = (
        cq.Workplane("XZ")
        .workplane(offset=-FOREARM_HALF_Y)
        .polyline(shaft_pts)
        .close()
        .extrude(w_y)
    )
    forearm = (
        elbow_hub.union(shaft)
        .faces(">Y")
        .edges()
        .chamfer(0.55)
        .faces("<Y")
        .edges()
        .chamfer(0.55)
    )

    # 2. Iconic Ø15.5 mm elbow through-bore
    elbow_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-FOREARM_HALF_Y - 1.5)
        .center(0.0, 0.0)
        .circle(FOREARM_ELBOW_BORE_DIA / 2.0)
        .extrude(w_y + 3.0)
    )

    # 3. Open flush inline S4_SG90 cradle bay (X in [-11.45, +11.45], full Y open, Z >= 59.55)
    bay_half_x = SG90_SPEC.body_l / 2.0 + PRINT_CLEARANCE  # 11.45 mm
    sg90_cradle_cut = (
        cq.Workplane("XY")
        .workplane(offset=SG90_BAY_Z0)
        .rect(2.0 * bay_half_x, w_y + 4.0)
        .extrude(23.0)
    )

    # 4. Hollow internal cable cavity (Z=14.0..56.5, leaving 3.05 mm solid floor beneath S4_SG90)
    inner_cavity = (
        cq.Workplane("XY")
        .workplane(offset=14.0)
        .rect(17.0, 18.4)
        .extrude(42.5)
        .edges("|Z")
        .fillet(2.0)
    )
    cable_tunnel = (
        cq.Workplane("XY")
        .workplane(offset=6.5)
        .circle(3.0)
        .extrude(9.0)
    )

    # 5. Four slanted cooling vent slots on BOTH -Y and +Y walls
    vent_z_mids = (36.0, 41.0, 46.0, 51.0)
    body_cut = forearm.cut(elbow_bore).cut(sg90_cradle_cut).cut(inner_cavity).cut(cable_tunnel)
    for y_offset in (-15.5, 8.5):  # -15.5 -> Y=+15.5..+8.5; +8.5 -> Y=-8.5..-15.5
        for vz in vent_z_mids:
            slot = (
                cq.Workplane("XZ")
                .workplane(offset=y_offset)
                .center(0.0, vz)
                .slot2D(15.0, 1.9, 11.3)
                .extrude(7.0)
            )
            body_cut = body_cut.cut(slot)

    # 6. -Y Ribbon cable exit port into hollow cavity at Z=54.2 mm
    ribbon_port = (
        cq.Workplane("XZ")
        .workplane(offset=8.0)
        .center(0.0, 54.2)
        .slot2D(5.6, 2.5, 0.0)
        .extrude(7.0)
    )

    # 7. Side fastener thru-holes (4x elbow neck @ Z=21, 4x SG90 rail clamp @ Z=56)
    neck_bolts = (
        cq.Workplane("XZ")
        .workplane(offset=-FOREARM_HALF_Y - 1.5)
        .pushPoints([(-9.0, 21.0), (9.0, 21.0)])
        .circle(1.50)
        .extrude(w_y + 3.0)
    )
    clamp_bolts = (
        cq.Workplane("XZ")
        .workplane(offset=-FOREARM_HALF_Y - 1.5)
        .pushPoints([(-9.0, 56.0), (9.0, 56.0)])
        .circle(1.30)
        .extrude(w_y + 3.0)
    )

    return body_cut.cut(ribbon_port).cut(neck_bolts).cut(clamp_bolts)


def export_stage4() -> None:
    """Build and export Stage 4 STEP, STL, and hardware/servo meshes."""
    from cad.hardware import export_stage4_hardware

    root = Path(__file__).resolve().parents[2]
    step_dir = root / "cad" / "export" / "step"
    stl_dir = root / "cad" / "export" / "stl"
    v2_stl_dir = stl_dir / "v2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    v2_stl_dir.mkdir(parents=True, exist_ok=True)

    p04 = build_forearm_housing()
    cq.exporters.export(p04, str(step_dir / "p04_forearm_housing.step"))
    cq.exporters.export(p04, str(stl_dir / "p04_forearm_housing.stl"), tolerance=0.05, angularTolerance=0.14)
    cq.exporters.export(p04, str(v2_stl_dir / "p04_forearm_housing.stl"), tolerance=0.05, angularTolerance=0.14)
    print("  [CAD v2] Exported p04_forearm_housing: STEP + STL")

    export_stage4_hardware(v2_stl_dir)


if __name__ == "__main__":
    export_stage4()
