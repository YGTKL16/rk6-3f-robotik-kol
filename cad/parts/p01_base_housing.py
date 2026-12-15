"""P01: Symmetric chamfered octagonal 6-bolt base housing & bottom cover plate (v2)."""

from __future__ import annotations

import cadquery as cq

from cad.parameters import (
    BASE_BOTTOM_PLATE_T,
    BASE_HEIGHT_Z,
    M3_CLEAR_DIA,
    M3_TAP_DIA,
    MG996R_SPEC,
    PRINT_CLEARANCE,
)

# Outer octagonal footprint matching RK6-3F_Kinematik.html (130.06 x 96.40 mm)
BASE_OCT_HALF_X = 65.03
BASE_OCT_HALF_Y = 48.20
BASE_OCT_BEVEL = 24.0
BASE_OCT_CORNER_R = 8.0

BASE_WALL_T = 3.20
BASE_HOUSING_TOP_Z = 48.50
BASE_CBORE_Z = 45.55
BASE_CBORE_DIA = 6.70

# 6 symmetric M3 perimeter socket-bolt locations
BASE_BOLT_PTS: list[tuple[float, float]] = [
    (57.0, 0.0),
    (-57.0, 0.0),
    (38.0, 40.0),
    (38.0, -40.0),
    (-38.0, 40.0),
    (-38.0, -40.0),
]


def _oct_pts(hx: float, hy: float, bevel: float) -> list[tuple[float, float]]:
    """Return 8 CCW vertices of an XY-symmetric 45-degree chamfered rectangle."""
    return [
        (hx - bevel, hy),
        (-(hx - bevel), hy),
        (-hx, hy - bevel),
        (-hx, -(hy - bevel)),
        (-(hx - bevel), -hy),
        (hx - bevel, -hy),
        (hx, -(hy - bevel)),
        (hx, hy - bevel),
    ]


def _make_oct_prism(
    hx: float,
    hy: float,
    bevel: float,
    z0: float,
    height: float,
    corner_r: float,
    top_chamfer: float = 0.0,
    bot_chamfer: float = 0.0,
) -> cq.Workplane:
    """Extrude chamfered octagonal prism along +Z with optional top/bottom perimeter chamfers."""
    wp = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .polyline(_oct_pts(hx, hy, bevel))
        .close()
        .extrude(height)
        .edges("|Z")
        .fillet(corner_r)
    )
    if top_chamfer > 0.0:
        wp = wp.faces(">Z").edges().chamfer(top_chamfer)
    if bot_chamfer > 0.0:
        wp = wp.faces("<Z").edges().chamfer(bot_chamfer)
    return wp


def build_base_housing() -> cq.Workplane:
    """Build v2 P01 base housing in base_link frame (z=3.5..48.5 mm)."""
    z0 = BASE_BOTTOM_PLATE_T
    h = BASE_HOUSING_TOP_Z - z0  # 45.0 mm

    # 1. Outer sleek chamfered octagonal enclosure
    outer = _make_oct_prism(
        BASE_OCT_HALF_X,
        BASE_OCT_HALF_Y,
        BASE_OCT_BEVEL,
        z0=z0,
        height=h,
        corner_r=BASE_OCT_CORNER_R,
        top_chamfer=0.65,
        bot_chamfer=0.65,
    )

    # 2. Inner hollow cavity leaving 3.2 mm side walls & 4.0 mm solid top deck (z=44.5..48.5)
    cavity = _make_oct_prism(
        BASE_OCT_HALF_X - BASE_WALL_T,
        BASE_OCT_HALF_Y - BASE_WALL_T,
        22.67,
        z0=z0 - 0.5,
        height=h - 3.5,  # cuts up to z=44.5 mm
        corner_r=5.0,
    )
    shell = outer.cut(cavity)

    # 3. Six internal corner bolt bosses, clipped cleanly inside outer boundary
    bosses = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .pushPoints(BASE_BOLT_PTS)
        .circle(5.4)
        .extrude(h - 2.0)  # z=3.5..46.5 mm (stays below top chamfer)
        .intersect(outer)
    )
    shell = shell.union(bosses)

    # 4. Internal stiffening ribs & bottom-loaded MG996R servo cradle
    # S1 sits at pos=[0, 0, 46.5], rot=[0,0,0]: body X in [-30.35, +10.35], Z in [3.6, 46.5]
    # Ribs at X=-36.5 and X=+26.5 stay outside the vent span (X in [-23, +23])
    rib_half_y = BASE_OCT_HALF_Y - BASE_WALL_T + 0.4
    rib1 = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .center(-36.5, 0.0)
        .rect(3.0, 2.0 * rib_half_y)
        .extrude(h - 3.7)  # z=3.5..44.8
    )
    rib2 = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .center(26.5, 0.0)
        .rect(3.0, 2.0 * rib_half_y)
        .extrude(h - 3.7)
    )
    ribs = rib1.union(rib2).intersect(outer)

    # Cable pass-through arches under stiffening ribs (z=3.5..15.5 mm)
    arch1 = (
        cq.Workplane("YZ")
        .workplane(offset=-40.0)
        .center(-24.0, z0 + 5.5)
        .slot2D(16.0, 11.0, 0.0)
        .extrude(8.0)
    )
    arch2 = (
        cq.Workplane("YZ")
        .workplane(offset=22.0)
        .center(0.0, z0 + 5.5)
        .slot2D(16.0, 11.0, 0.0)
        .extrude(8.0)
    )
    ribs = ribs.cut(arch1).cut(arch2)
    shell = shell.union(ribs)

    # Solid MG996R mounting pedestal above flange (z=33.25..46.0 mm; flange is z=30.6..33.1)
    s = MG996R_SPEC
    cx = -s.shaft_offset_x  # -10.0 mm
    pedestal = (
        cq.Workplane("XY")
        .workplane(offset=33.25)
        .center(cx, 0.0)
        .rect(s.flange_l + 5.0, s.body_w + 2.0 * PRINT_CLEARANCE + 7.2)
        .extrude(12.75)  # z=33.25..46.0
        .edges("|Z")
        .fillet(2.0)
    )
    shell = shell.union(pedestal)

    # Blind internal servo pocket from bottom up to z=46.75 mm (+0.25 mm clearance over body_top=46.5)
    servo_pocket = (
        cq.Workplane("XY")
        .workplane(offset=z0 - 0.5)
        .center(cx, 0.0)
        .rect(s.body_l + 2.0 * PRINT_CLEARANCE, s.body_w + 2.0 * PRINT_CLEARANCE)
        .extrude(46.75 - (z0 - 0.5))
    )
    shell = shell.cut(servo_pocket)

    # Centered top-deck pass-through bore (Ø16 mm) for servo boss & output spline
    shaft_hole = (
        cq.Workplane("XY")
        .workplane(offset=44.0)
        .circle(8.0)
        .extrude(5.5)
    )
    shell = shell.cut(shaft_hole)

    # 4 blind M3 tap holes in pedestal (z=33.0..45.2, never piercing z=48.5 top deck)
    tap_pts = [
        (cx - s.hole_spacing_x / 2.0, -s.hole_spacing_y / 2.0),
        (cx - s.hole_spacing_x / 2.0, s.hole_spacing_y / 2.0),
        (cx + s.hole_spacing_x / 2.0, -s.hole_spacing_y / 2.0),
        (cx + s.hole_spacing_x / 2.0, s.hole_spacing_y / 2.0),
    ]
    tap_holes = (
        cq.Workplane("XY")
        .workplane(offset=32.8)
        .pushPoints(tap_pts)
        .circle(M3_TAP_DIA / 2.0)
        .extrude(12.4)  # z=32.8..45.2
    )
    shell = shell.cut(tap_holes)

    # 5. Six counterbored M3 perimeter fastener holes (cbore Ø6.7 mm down to z=45.55)
    cbore_cuts = (
        cq.Workplane("XY")
        .workplane(offset=BASE_CBORE_Z)
        .pushPoints(BASE_BOLT_PTS)
        .circle(BASE_CBORE_DIA / 2.0)
        .extrude(4.0)
    )
    thru_cuts = (
        cq.Workplane("XY")
        .workplane(offset=z0 - 0.5)
        .pushPoints(BASE_BOLT_PTS)
        .circle(M3_CLEAR_DIA / 2.0)
        .extrude(h + 1.5)
    )
    shell = shell.cut(cbore_cuts).cut(thru_cuts)

    # 6. Seven angled cooling vent slots on both +Y and -Y walls
    # Tilted ~72 deg from horizontal (+4.2 mm X shift from bottom z=16.2 to top z=29.8)
    vent_xs = [i * 6.6 for i in range(-3, 4)]
    for y_plane_offset in (-52.0, 42.0):  # Workplane('XZ') offset=-52 -> Y=+52..-42=+42; +42 -> Y=-42..-52
        for vx in vent_xs:
            slot = (
                cq.Workplane("XZ")
                .workplane(offset=y_plane_offset)
                .center(vx, 23.0)
                .slot2D(14.7, 2.3, 72.4)
                .extrude(10.0)
            )
            shell = shell.cut(slot)

    # 7. Rear (-X) bottom USB/servo wire exit notch (keeps side walls clean)
    wire_notch = (
        cq.Workplane("YZ")
        .workplane(offset=-66.5)
        .center(0.0, z0 + 3.0)
        .slot2D(15.0, 7.6, 0.0)
        .extrude(8.0)  # X=-66.5..-58.5
    )
    shell = shell.cut(wire_notch)

    return shell


def build_base_bottom_plate() -> cq.Workplane:
    """Build v2 P01b bolted bottom cover plate (z=0..3.5 mm) with M3 nut traps & foot recesses."""
    plate = _make_oct_prism(
        64.90,
        48.07,
        23.95,
        z0=0.0,
        height=BASE_BOTTOM_PLATE_T,
        corner_r=BASE_OCT_CORNER_R,
        top_chamfer=0.45,
        bot_chamfer=0.45,
    )

    thru_holes = (
        cq.Workplane("XY")
        .workplane(offset=-0.5)
        .pushPoints(BASE_BOLT_PTS)
        .circle(M3_CLEAR_DIA / 2.0)
        .extrude(BASE_BOTTOM_PLATE_T + 1.0)
    )
    # 6 underside M3 hex nut traps (5.6 mm AF -> 6.47 mm circumdiameter, 2.2 mm deep)
    nut_traps = (
        cq.Workplane("XY")
        .workplane(offset=-0.2)
        .pushPoints(BASE_BOLT_PTS)
        .polygon(6, 6.47)
        .extrude(2.4)
    )
    # 4 corner underside rubber-foot recesses
    feet_pts = [(-40.0, -24.0), (40.0, -24.0), (40.0, 24.0), (-40.0, 24.0)]
    feet = (
        cq.Workplane("XY")
        .workplane(offset=-0.2)
        .pushPoints(feet_pts)
        .circle(5.5)
        .extrude(1.0)
    )

    return plate.cut(thru_holes).cut(nut_traps).cut(feet)


def export_stage1() -> None:
    """Build and export Stage 1 STEP, STL, servo, and hardware meshes."""
    from pathlib import Path

    from cad.hardware import export_stage1_hardware
    from cad.servos import build_mg996r, build_mg996r_parts

    root = Path(__file__).resolve().parents[2]
    step_dir = root / "cad" / "export" / "step"
    stl_dir = root / "cad" / "export" / "stl"
    v2_stl_dir = stl_dir / "v2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    v2_stl_dir.mkdir(parents=True, exist_ok=True)

    p01 = build_base_housing()
    p01b = build_base_bottom_plate()
    for name, wp in (("p01_base_housing", p01), ("p01b_base_bottom_plate", p01b)):
        cq.exporters.export(wp, str(step_dir / f"{name}.step"))
        cq.exporters.export(wp, str(stl_dir / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
        cq.exporters.export(wp, str(v2_stl_dir / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
        print(f"  [CAD v2] Exported {name}: STEP + STL")

    # Ensure detailed MG996R subparts exist for Stage 1 assembly/renders
    mg_parts = build_mg996r_parts(include_horn=False)
    for sub, wp in mg_parts.items():
        cq.exporters.export(wp, str(stl_dir / f"servo_mg996r_{sub}.stl"), tolerance=0.05, angularTolerance=0.15)
    mg_full = build_mg996r(include_horn=True)
    cq.exporters.export(mg_full, str(step_dir / "servo_mg996r.step"))
    cq.exporters.export(mg_full, str(stl_dir / "servo_mg996r.stl"), tolerance=0.06, angularTolerance=0.18)

    export_stage1_hardware(v2_stl_dir, BASE_BOLT_PTS, BASE_CBORE_Z)


if __name__ == "__main__":
    export_stage1()
