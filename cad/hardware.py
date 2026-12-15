"""Parametric non-printed hardware & bearing components for RK6-3F v2 CAD."""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq


def build_m3_socket_bolt_parts(
    head_dia: float = 5.08,
    head_h: float = 1.90,
    washer_dia: float = 6.40,
    washer_h: float = 0.45,
    hex_af: float = 2.50,
    hex_depth: float = 1.05,
) -> dict[str, cq.Workplane]:
    """Build socket-head cap screw + washer subparts with origin at washer bottom (z=0).

    Args:
        head_dia: Outer cylindrical head diameter (mm).
        head_h: Socket head height above washer (mm).
        washer_dia: Flat washer outer diameter (mm).
        washer_h: Flat washer thickness (mm).
        hex_af: Hex socket across-flats size (mm).
        hex_depth: Hex socket recess depth from head top (mm).

    Returns:
        Dict with 'washer', 'head', and 'socket' solids extending along +Z.
    """
    washer_id = min(1.65, head_dia * 0.28)
    washer = (
        cq.Workplane("XY")
        .circle(washer_dia / 2.0)
        .circle(washer_id)
        .extrude(washer_h)
    )

    hex_circum_dia = hex_af / math.cos(math.pi / 6.0)
    chamfer_sz = min(0.30, max(0.05, (head_dia - hex_circum_dia) * 0.25), head_h * 0.25)

    head_outer = (
        cq.Workplane("XY")
        .workplane(offset=washer_h)
        .circle(head_dia / 2.0)
        .extrude(head_h)
        .faces(">Z")
        .chamfer(chamfer_sz)
    )

    safe_depth = min(hex_depth, head_h * 0.85)
    hex_cut = (
        cq.Workplane("XY")
        .workplane(offset=washer_h + head_h - safe_depth)
        .polygon(6, hex_circum_dia)
        .extrude(safe_depth + 0.5)
    )
    head = head_outer.cut(hex_cut)

    plug_h = min(0.25, safe_depth * 0.35)
    socket_plug = (
        cq.Workplane("XY")
        .workplane(offset=washer_h + head_h - safe_depth)
        .polygon(6, max(0.2, hex_circum_dia - 0.04))
        .extrude(plug_h)
    )

    return {
        "washer": washer,
        "head": head,
        "socket": socket_plug,
    }


def build_base_bearing_rings() -> dict[str, cq.Workplane]:
    """Build stepped central slewing bearing rings between P01 top deck (z=48.5) and P02 (z=50.0)."""
    bearing_seat = (
        cq.Workplane("XY")
        .workplane(offset=48.50)
        .circle(90.30 / 2.0)
        .circle(11.0)
        .extrude(1.07)
        .faces(">Z")
        .edges(cq.selectors.RadiusNthSelector(1))
        .chamfer(0.25)
    )

    bearing_race = (
        cq.Workplane("XY")
        .workplane(offset=49.57)
        .circle(88.90 / 2.0)
        .circle(11.0)
        .extrude(0.43)
        .faces(">Z")
        .edges(cq.selectors.RadiusNthSelector(1))
        .chamfer(0.15)
    )

    return {
        "bearing_seat": bearing_seat,
        "bearing_race": bearing_race,
    }


def _combine_translated(part: cq.Workplane, pts: list[tuple[float, float]], z_offset: float) -> cq.Workplane:
    """Place copies of a solid at each (x, y, z_offset) point and union cleanly."""
    result: cq.Workplane | None = None
    for x, y in pts:
        placed = part.translate((x, y, z_offset))
        result = placed if result is None else result.union(placed)
    assert result is not None
    return result


def export_stage1_hardware(
    out_dir: Path,
    bolt_pts: list[tuple[float, float]],
    cbore_floor_z: float = 45.55,
) -> dict[str, Path]:
    """Export Stage 1 cosmetic M3 fastener and bearing ring STLs for high-fidelity renders."""
    out_dir.mkdir(parents=True, exist_ok=True)

    bolt_sub = build_m3_socket_bolt_parts()
    rings = build_base_bearing_rings()

    solids = {
        "hw_p01_washers": _combine_translated(bolt_sub["washer"], bolt_pts, cbore_floor_z),
        "hw_p01_bolts": _combine_translated(bolt_sub["head"], bolt_pts, cbore_floor_z),
        "hw_p01_sockets": _combine_translated(bolt_sub["socket"], bolt_pts, cbore_floor_z),
        "hw_p01_bearing_seat": rings["bearing_seat"],
        "hw_p01_bearing_race": rings["bearing_race"],
    }

    paths: dict[str, Path] = {}
    for name, wp in solids.items():
        path = out_dir / f"{name}.stl"
        cq.exporters.export(wp, str(path), tolerance=0.05, angularTolerance=0.15)
        paths[name] = path
        print(f"  [HW] Exported {name}.stl")
    return paths
def _place_oriented(part: cq.Workplane, pos: tuple[float, float, float], axis: str = "+Z") -> cq.Workplane:
    """Orient a +Z-aligned subpart along '+Z', '-Y', or '+Y' and translate to pos."""
    if axis == "+Z":
        oriented = part
    elif axis == "-Y":
        oriented = part.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0)
    elif axis == "+Y":
        oriented = part.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
    else:
        raise ValueError(f"Unsupported axis orientation: {axis}")
    return oriented.translate(pos)


def _union_all(parts: list[cq.Workplane]) -> cq.Workplane:
    """Union a non-empty list of Workplane solids."""
    result = parts[0]
    for p in parts[1:]:
        result = result.union(p)
    return result


def _make_pos_y_annulus(
    cz: float,
    r_outer: float,
    r_inner: float,
    y_inner: float,
    y_outer: float,
    outer_chamfer: float = 0.0,
) -> cq.Workplane:
    """Build a +Y-side annular collar spanning +y_inner..+y_outer centered at (0, cz)."""
    depth = y_outer - y_inner
    ring = cq.Workplane("XY").circle(r_outer).circle(r_inner).extrude(depth)
    if outer_chamfer > 0.0:
        ring = ring.faces(">Z").edges(cq.selectors.RadiusNthSelector(1)).chamfer(outer_chamfer)
    return ring.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0).translate((0.0, y_inner, cz))


def build_mg996r_v2_parts(horn_mode: str = "disc") -> dict[str, cq.Workplane]:
    """Build detailed MG996R v2 subparts (shaft at origin +Z, gearhead top z=0, bulk toward -X)."""
    cx = -10.0

    # 1. Three-tier case + mounting flange ears + gearhead boss + strain-relief boot
    lower = (
        cq.Workplane("XY")
        .workplane(offset=-38.0)
        .center(cx, 0.0)
        .rect(39.9, 18.9)
        .extrude(7.5)
        .edges("|Z")
        .fillet(1.4)
        .faces("<Z")
        .edges()
        .chamfer(0.40)
    )
    mid = (
        cq.Workplane("XY")
        .workplane(offset=-30.8)
        .center(cx, 0.0)
        .rect(40.7, 19.7)
        .extrude(22.3)
        .edges("|Z")
        .fillet(1.6)
    )
    flange = (
        cq.Workplane("XY")
        .workplane(offset=-11.0)
        .center(cx, 0.0)
        .rect(54.0, 19.7)
        .extrude(2.5)
        .edges("|Z")
        .fillet(1.2)
    )
    flange_holes = (
        cq.Workplane("XY")
        .workplane(offset=-11.5)
        .pushPoints([(cx - 24.25, -5.0), (cx - 24.25, 5.0), (cx + 24.25, -5.0), (cx + 24.25, 5.0)])
        .circle(2.1)
        .extrude(3.5)
    )
    upper = (
        cq.Workplane("XY")
        .workplane(offset=-8.8)
        .center(cx, 0.0)
        .rect(40.3, 19.3)
        .extrude(8.8)
        .edges("|Z")
        .fillet(1.5)
        .faces(">Z")
        .edges()
        .chamfer(0.35)
    )
    boss_main = (
        cq.Workplane("XY")
        .workplane(offset=-0.3)
        .circle(6.0)
        .extrude(1.8)
        .faces(">Z")
        .chamfer(0.30)
    )
    boss_sec = (
        cq.Workplane("XY")
        .workplane(offset=-0.3)
        .center(-10.0, 0.0)
        .circle(5.7)
        .extrude(0.40)
        .faces(">Z")
        .chamfer(0.08)
    )
    boot = (
        cq.Workplane("XY")
        .workplane(offset=-35.2)
        .center(cx - 21.8, 0.0)
        .rect(4.6, 5.8)
        .extrude(4.4)
        .edges("|Z")
        .fillet(0.9)
    )
    body = (
        lower.union(mid)
        .union(upper)
        .union(flange.cut(flange_holes))
        .union(boss_main)
        .union(boss_sec)
        .union(boot)
    )

    # 2. Rear-cap 4x M2 corner screw pin details (metallic trim)
    trim = (
        cq.Workplane("XY")
        .workplane(offset=-38.25)
        .pushPoints([(cx - 17.2, -6.8), (cx - 17.2, 6.8), (cx + 17.2, -6.8), (cx + 17.2, 6.8)])
        .circle(1.2)
        .extrude(0.40)
    )

    # 3. Gold-bordered black TowerPro-style badges on +-Y faces and -Z rear cap
    lbl_side_g_neg = cq.Workplane("XY").workplane(offset=-26.5).center(cx, -9.85).rect(24.0, 0.14).extrude(12.0)
    lbl_side_g_pos = cq.Workplane("XY").workplane(offset=-26.5).center(cx, 9.85).rect(24.0, 0.14).extrude(12.0)
    lbl_side_hdr_neg = cq.Workplane("XY").workplane(offset=-18.4).center(cx, -9.98).rect(22.2, 0.08).extrude(2.8)
    lbl_side_hdr_pos = cq.Workplane("XY").workplane(offset=-18.4).center(cx, 9.98).rect(22.2, 0.08).extrude(2.8)
    lbl_rear_g = cq.Workplane("XY").workplane(offset=-38.12).center(cx, 0.0).rect(26.0, 11.4).extrude(0.14)
    lbl_rear_hdr = cq.Workplane("XY").workplane(offset=-38.24).center(cx + 5.5, 0.0).rect(8.5, 8.8).extrude(0.08)
    label_gold = _union_all(
        [lbl_side_g_neg, lbl_side_g_pos, lbl_side_hdr_neg, lbl_side_hdr_pos, lbl_rear_g, lbl_rear_hdr]
    )

    lbl_side_b_neg = cq.Workplane("XY").workplane(offset=-25.8).center(cx, -9.92).rect(22.6, 0.14).extrude(10.6)
    lbl_side_b_pos = cq.Workplane("XY").workplane(offset=-25.8).center(cx, 9.92).rect(22.6, 0.14).extrude(10.6)
    lbl_rear_b = cq.Workplane("XY").workplane(offset=-38.18).center(cx, 0.0).rect(24.6, 10.0).extrude(0.14)
    label_black = _union_all([lbl_side_b_neg, lbl_side_b_pos, lbl_rear_b])

    # 4. Brass output spline
    spline = (
        cq.Workplane("XY")
        .workplane(offset=1.0)
        .circle(2.95)
        .extrude(3.9)
        .faces(">Z")
        .chamfer(0.30)
    )

    # 5. Output horn ('disc' for J2 shoulder, 'coupler' collar for J3 elbow)
    if horn_mode == "disc":
        horn_disc = (
            cq.Workplane("XY")
            .workplane(offset=3.4)
            .circle(10.0)
            .extrude(2.2)
            .faces(">Z")
            .chamfer(0.20)
            .faces("<Z")
            .chamfer(0.20)
        )
        horn_collar = cq.Workplane("XY").workplane(offset=2.8).circle(4.1).extrude(2.8)
        horn_holes = (
            cq.Workplane("XY")
            .workplane(offset=3.0)
            .pushPoints([(7.0, 0.0), (-7.0, 0.0), (0.0, 7.0), (0.0, -7.0)])
            .circle(1.1)
            .extrude(3.0)
        )
        horn_bore = cq.Workplane("XY").workplane(offset=2.6).circle(3.1).extrude(3.4)
        horn = horn_disc.union(horn_collar).cut(horn_holes).cut(horn_bore)
    elif horn_mode == "coupler":
        horn = (
            cq.Workplane("XY")
            .workplane(offset=1.55)
            .circle(6.0)
            .circle(3.0)
            .extrude(1.55)
            .faces(">Z")
            .edges(cq.selectors.RadiusNthSelector(1))
            .chamfer(0.20)
            .faces("<Z")
            .edges(cq.selectors.RadiusNthSelector(1))
            .chamfer(0.20)
        )
    else:
        raise ValueError(f"Unsupported horn_mode: {horn_mode}")

    return {
        "body": body,
        "trim": trim,
        "label_gold": label_gold,
        "label_black": label_black,
        "spline": spline,
        "horn": horn,
    }


def _make_s2_wire(d_z: float) -> cq.Workplane:
    """Sweep one 1.24 mm OD wire from S2_MG996R boot smoothly into P02 turntable cable slot."""
    pts = [
        cq.Vector(-33.8, -43.55, 38.0 + d_z),
        cq.Vector(-39.5, -41.5, 34.0 + d_z * 0.8),
        cq.Vector(-40.5, -31.0, 23.0 + d_z * 0.6),
        cq.Vector(-33.0, -23.0, 15.0 + d_z * 0.4),
        cq.Vector(-29.8, -10.0, 14.2),
        cq.Vector(-22.5, 0.0, 13.8),
        cq.Vector(-17.0 + d_z, 0.0, 12.2),
        cq.Vector(-17.0 + d_z, 0.0, 5.5),
    ]
    edge = cq.Edge.makeSpline(pts)
    wire = cq.Wire.assembleEdges([edge])
    plane = cq.Plane(origin=pts[0], normal=edge.tangentAt(0.0))
    return cq.Workplane(plane).circle(0.62).sweep(wire, isFrenet=False)


def _make_s3_wire(d_x: float) -> cq.Workplane:
    """Sweep one 1.24 mm OD wire from S3_MG996R boot beneath P03 apron into bridge wire bore."""
    pts = [
        cq.Vector(d_x, -49.55, 81.2),
        cq.Vector(d_x, -48.5, 74.0),
        cq.Vector(d_x, -38.0, 69.5),
        cq.Vector(d_x, -22.0, 72.2),
        cq.Vector(d_x, -11.5, 79.0),
        cq.Vector(d_x, -4.0, 84.5),
        cq.Vector(d_x, 0.0, 88.0),
    ]
    edge = cq.Edge.makeSpline(pts)
    wire = cq.Wire.assembleEdges([edge])
    plane = cq.Plane(origin=pts[0], normal=edge.tangentAt(0.0))
    return cq.Workplane(plane).circle(0.62).sweep(wire, isFrenet=False)


def _make_symmetric_y_annulus(
    cz: float,
    r_outer: float,
    r_inner: float,
    y_inner: float,
    y_outer: float,
    outer_chamfer: float = 0.0,
) -> cq.Workplane:
    """Build twin annular collars mirrored across Y=0 at +y_inner..+y_outer and -y_outer..-y_inner."""
    depth = y_outer - y_inner
    ring = cq.Workplane("XY").circle(r_outer).circle(r_inner).extrude(depth)
    if outer_chamfer > 0.0:
        ring = ring.faces(">Z").edges(cq.selectors.RadiusNthSelector(1)).chamfer(outer_chamfer)
    pos_side = ring.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0).translate((0.0, y_inner, cz))
    neg_side = ring.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0).translate((0.0, -y_inner, cz))
    return pos_side.union(neg_side)


def export_stage2_hardware(out_dir: Path) -> dict[str, Path]:
    """Export Stage 2 turntable trim, +Y coaxial J2 hub, -Y open-frame S2_MG996R & 3-wire ribbon."""
    out_dir.mkdir(parents=True, exist_ok=True)
    j2_z = 38.0

    # 1. Turntable concentric inlay ring (z=5.95..6.10 mm)
    trim_ring = (
        cq.Workplane("XY")
        .workplane(offset=5.95)
        .circle(91.60 / 2.0)
        .circle(89.40 / 2.0)
        .extrude(0.15)
    )

    # 2. +Y-side coaxial J2 hub bearings & warm brass collar (servo occupies -Y side)
    hub_discs = _make_pos_y_annulus(j2_z, 27.80 / 2.0, 8.50 / 2.0, 19.00, 20.05, outer_chamfer=0.25)
    hub_rings = _make_pos_y_annulus(j2_z, 23.90 / 2.0, 21.12 / 2.0, 20.05, 20.28, outer_chamfer=0.0)
    brass_bushings = _make_pos_y_annulus(j2_z, 8.48 / 2.0, 4.70 / 2.0, 19.10, 20.70, outer_chamfer=0.25)

    # 3. Central dark-metal J2 drive shaft (Ø6.00 mm, Y = -5.60..+19.00) meeting S2 spline
    shaft = (
        cq.Workplane("XY")
        .circle(3.0)
        .extrude(24.60)
        .rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
        .translate((0.0, -5.60, j2_z))
    )

    # 4. Fastener specs & placements
    deck_bolt = build_m3_socket_bolt_parts(
        head_dia=4.80, head_h=1.90, washer_dia=6.04, washer_h=0.45, hex_af=2.36, hex_depth=1.05
    )
    pivot_bolt = build_m3_socket_bolt_parts(
        head_dia=5.90, head_h=2.12, washer_dia=7.20, washer_h=0.35, hex_af=2.66, hex_depth=1.15
    )
    clamp_bolt = build_m3_socket_bolt_parts(
        head_dia=3.16, head_h=1.14, washer_dia=3.86, washer_h=0.35, hex_af=1.42, hex_depth=0.65
    )
    lower_bolt = build_m3_socket_bolt_parts(
        head_dia=4.44, head_h=1.60, washer_dia=5.42, washer_h=0.35, hex_af=2.00, hex_depth=0.85
    )
    servo_flange_bolt = build_m3_socket_bolt_parts(
        head_dia=4.60, head_h=1.70, washer_dia=5.80, washer_h=0.40, hex_af=2.20, hex_depth=0.90
    )

    nickel_heads: list[cq.Workplane] = []
    dark_heads: list[cq.Workplane] = []
    washers: list[cq.Workplane] = []
    sockets: list[cq.Workplane] = []

    def _add_fasteners(spec_parts: dict[str, cq.Workplane], placements: list[tuple[tuple[float, float, float], str]], dark: bool = False) -> None:
        for pos, ax in placements:
            h = _place_oriented(spec_parts["head"], pos, ax)
            if dark:
                dark_heads.append(h)
            else:
                nickel_heads.append(h)
            washers.append(_place_oriented(spec_parts["washer"], pos, ax))
            sockets.append(_place_oriented(spec_parts["socket"], pos, ax))

    _add_fasteners(
        deck_bolt,
        [((x, y, 6.00), "+Z") for x in (32.91, -32.91) for y in (19.00, -19.00)],
        dark=False,
    )
    _add_fasteners(
        pivot_bolt,
        [((0.0, 20.70, j2_z), "+Y")],
        dark=False,
    )
    _add_fasteners(
        clamp_bolt,
        [((x, 20.05, j2_z), "+Y") for x in (-7.09, 7.09)],
        dark=False,
    )
    _add_fasteners(
        lower_bolt,
        [
            ((x, y, 18.30), ax)
            for x in (-17.25, 17.25)
            for y, ax in ((-19.00, "-Y"), (19.00, "+Y"))
        ],
        dark=True,
    )
    _add_fasteners(
        servo_flange_bolt,
        [((x, -21.55, z), "-Y") for x in (-34.25, 14.25) for z in (33.00, 43.00)],
        dark=False,
    )

    # 5. Open-frame S2_MG996R mounted into -Y cheek + 3-wire ribbon cable
    s2_sub = build_mg996r_v2_parts(horn_mode="disc")

    solids: dict[str, cq.Workplane] = {
        "hw_p02_trim_ring": trim_ring,
        "hw_p02_hub_discs": hub_discs,
        "hw_p02_hub_rings": hub_rings,
        "hw_p02_brass_bushings": brass_bushings,
        "hw_p02_shaft": shaft,
        "hw_p02_bolts_nickel": _union_all(nickel_heads),
        "hw_p02_bolts_dark": _union_all(dark_heads),
        "hw_p02_washers": _union_all(washers),
        "hw_p02_sockets": _union_all(sockets),
        "hw_p02_wire_brown": _make_s2_wire(-1.35),
        "hw_p02_wire_red": _make_s2_wire(0.0),
        "hw_p02_wire_orange": _make_s2_wire(1.35),
    }
    for key, wp in s2_sub.items():
        solids[f"hw_p02_s2_{key}"] = (
            wp.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0).translate((0.0, -10.55, j2_z))
        )

    paths: dict[str, Path] = {}
    for name, wp in solids.items():
        path = out_dir / f"{name}.stl"
        tol, ang = (0.15, 0.40) if "wire_" in name else (0.05, 0.15)
        cq.exporters.export(wp, str(path), tolerance=tol, angularTolerance=ang)
        paths[name] = path
        print(f"  [HW] Exported {name}.stl")
    return paths


def export_stage3_hardware(out_dir: Path) -> dict[str, Path]:
    """Export Stage 3 +Y coaxial J3 elbow hub, -Y open-frame S3_MG996R & 3-wire ribbon."""
    out_dir.mkdir(parents=True, exist_ok=True)
    j3_z = 115.0

    # 1. +Y-side coaxial J3 elbow hub bearings & warm brass collar
    hub_discs = _make_pos_y_annulus(j3_z, 30.00 / 2.0, 8.50 / 2.0, 25.00, 26.05, outer_chamfer=0.25)
    hub_rings = _make_pos_y_annulus(j3_z, 25.80 / 2.0, 22.80 / 2.0, 26.05, 26.27, outer_chamfer=0.0)
    brass_bushings = _make_pos_y_annulus(j3_z, 8.48 / 2.0, 4.70 / 2.0, 25.10, 26.70, outer_chamfer=0.25)

    # 2. Central dark-metal J3 drive shaft (Ø6.00 mm, Y = -11.60..+25.00) meeting S3 spline
    shaft = (
        cq.Workplane("XY")
        .circle(3.0)
        .extrude(36.60)
        .rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
        .translate((0.0, -11.60, j3_z))
    )

    # 3. Fastener specs & placements
    pivot_bolt = build_m3_socket_bolt_parts(
        head_dia=5.90, head_h=2.12, washer_dia=7.20, washer_h=0.35, hex_af=2.66, hex_depth=1.15
    )
    clamp_bolt = build_m3_socket_bolt_parts(
        head_dia=3.16, head_h=1.14, washer_dia=3.86, washer_h=0.35, hex_af=1.42, hex_depth=0.65
    )
    lower_bolt = build_m3_socket_bolt_parts(
        head_dia=3.92, head_h=1.41, washer_dia=4.78, washer_h=0.35, hex_af=1.76, hex_depth=0.75
    )
    servo_flange_bolt = build_m3_socket_bolt_parts(
        head_dia=4.60, head_h=1.70, washer_dia=5.80, washer_h=0.40, hex_af=2.20, hex_depth=0.90
    )

    nickel_heads: list[cq.Workplane] = []
    dark_heads: list[cq.Workplane] = []
    washers: list[cq.Workplane] = []
    sockets: list[cq.Workplane] = []

    def _add_fasteners(spec_parts: dict[str, cq.Workplane], placements: list[tuple[tuple[float, float, float], str]], dark: bool = False) -> None:
        for pos, ax in placements:
            h = _place_oriented(spec_parts["head"], pos, ax)
            if dark:
                dark_heads.append(h)
            else:
                nickel_heads.append(h)
            washers.append(_place_oriented(spec_parts["washer"], pos, ax))
            sockets.append(_place_oriented(spec_parts["socket"], pos, ax))

    _add_fasteners(
        pivot_bolt,
        [((0.0, 26.70, j3_z), "+Y")],
        dark=False,
    )
    _add_fasteners(
        clamp_bolt,
        [((x, 26.05, j3_z), "+Y") for x in (-7.65, 7.65)],
        dark=False,
    )
    _add_fasteners(
        lower_bolt,
        [((x, 25.00, 99.50), "+Y") for x in (-11.00, 11.00)],
        dark=True,
    )
    _add_fasteners(
        servo_flange_bolt,
        [((x, -27.55, z), "-Y") for x in (-5.00, 5.00) for z in (80.75, 129.25)],
        dark=False,
    )

    # 4. Open-frame S3_MG996R mounted vertically into -Y cheek + 3-wire ribbon cable
    s3_sub = build_mg996r_v2_parts(horn_mode="coupler")

    solids: dict[str, cq.Workplane] = {
        "hw_p03_hub_discs": hub_discs,
        "hw_p03_hub_rings": hub_rings,
        "hw_p03_brass_bushings": brass_bushings,
        "hw_p03_shaft": shaft,
        "hw_p03_bolts_nickel": _union_all(nickel_heads),
        "hw_p03_bolts_dark": _union_all(dark_heads),
        "hw_p03_washers": _union_all(washers),
        "hw_p03_sockets": _union_all(sockets),
        "hw_p03_wire_brown": _make_s3_wire(-1.35),
        "hw_p03_wire_red": _make_s3_wire(0.0),
        "hw_p03_wire_orange": _make_s3_wire(1.35),
    }
    for key, wp in s3_sub.items():
        solids[f"hw_p03_s3_{key}"] = (
            wp.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
            .rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -90.0)
            .translate((0.0, -16.55, j3_z))
        )

    paths: dict[str, Path] = {}
    for name, wp in solids.items():
        path = out_dir / f"{name}.stl"
        tol, ang = (0.15, 0.40) if "wire_" in name else (0.05, 0.15)
        cq.exporters.export(wp, str(path), tolerance=tol, angularTolerance=ang)
        paths[name] = path
        print(f"  [HW] Exported {name}.stl")
    return paths
def build_sg90_v2_parts(include_horn: bool = True, include_bearing: bool = False) -> dict[str, cq.Workplane]:
    """Build detailed centered v2 SG90 micro-servo subparts (body bottom at z=0, shaft +Z)."""
    blue = (
        cq.Workplane("XY")
        .workplane(offset=0.0)
        .rect(22.50, 12.20)
        .extrude(22.70)
        .edges("|Z")
        .fillet(0.80)
    )

    cap_bot = (
        cq.Workplane("XY")
        .workplane(offset=0.05)
        .rect(22.56, 12.30)
        .extrude(1.85)
        .edges("|Z")
        .fillet(0.80)
    )
    cap_top = (
        cq.Workplane("XY")
        .workplane(offset=19.25)
        .rect(22.64, 12.36)
        .extrude(3.40)
        .edges("|Z")
        .fillet(0.80)
        .faces(">Z")
        .edges()
        .chamfer(0.30)
    )
    navy = cap_bot.union(cap_top)

    # Twin gold-bordered SG90 side labels on -Y and +Y faces
    lbl_g_neg = cq.Workplane("XY").workplane(offset=5.55).center(0.0, -6.15).rect(15.80, 0.14).extrude(11.40)
    lbl_g_pos = cq.Workplane("XY").workplane(offset=5.55).center(0.0, 6.15).rect(15.80, 0.14).extrude(11.40)
    lbl_s_neg = cq.Workplane("XY").workplane(offset=7.00).center(0.0, -6.30).rect(14.80, 0.08).extrude(3.20)
    lbl_s_pos = cq.Workplane("XY").workplane(offset=7.00).center(0.0, 6.30).rect(14.80, 0.08).extrude(3.20)
    label_gold = _union_all([lbl_g_neg, lbl_g_pos, lbl_s_neg, lbl_s_pos])

    lbl_b_neg = cq.Workplane("XY").workplane(offset=5.95).center(0.0, -6.22).rect(14.96, 0.14).extrude(10.60)
    lbl_b_pos = cq.Workplane("XY").workplane(offset=5.95).center(0.0, 6.22).rect(14.96, 0.14).extrude(10.60)
    label_black = lbl_b_neg.union(lbl_b_pos)

    spline = (
        cq.Workplane("XY")
        .workplane(offset=22.65)
        .circle(2.40)
        .extrude(3.60)
        .faces(">Z")
        .chamfer(0.25)
    )

    parts: dict[str, cq.Workplane] = {
        "blue": blue,
        "navy": navy,
        "label_gold": label_gold,
        "label_black": label_black,
        "spline": spline,
    }

    if include_horn:
        parts["horn"] = (
            cq.Workplane("XY")
            .workplane(offset=24.05)
            .circle(8.00)
            .extrude(1.80)
            .faces(">Z")
            .chamfer(0.20)
            .faces("<Z")
            .chamfer(0.20)
        )
    if include_bearing:
        parts["bearing"] = (
            cq.Workplane("XY")
            .workplane(offset=25.85)
            .circle(10.00)
            .extrude(0.40)
            .faces(">Z")
            .chamfer(0.10)
        )
    return parts


def _make_forearm_wire(x_offset: float) -> cq.Workplane:
    """Sweep a single 1.24 mm OD servo ribbon wire smoothly from forearm port into S4_SG90."""
    pts = [
        cq.Vector(x_offset, -12.0, 54.2),
        cq.Vector(x_offset, -15.6, 55.4),
        cq.Vector(x_offset, -16.8, 58.6),
        cq.Vector(x_offset, -15.6, 61.5),
        cq.Vector(x_offset, -6.0, 61.8),
    ]
    edge = cq.Edge.makeSpline(pts)
    wire = cq.Wire.assembleEdges([edge])
    plane = cq.Plane(origin=pts[0], normal=edge.tangentAt(0.0))
    return cq.Workplane(plane).circle(0.62).sweep(wire, isFrenet=False)


def export_stage4_hardware(out_dir: Path) -> dict[str, Path]:
    """Export Stage 4 elbow bushing, fasteners, inline S4_SG90 & 3-wire ribbon cable."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Elbow bore brushed steel thrust bushing (OD=15.44, ID=6.40, Y=-13.35..+13.35)
    elbow_bushing = (
        cq.Workplane("XY")
        .circle(15.44 / 2.0)
        .circle(6.40 / 2.0)
        .extrude(26.70)
        .faces(">Z")
        .edges(cq.selectors.RadiusNthSelector(1))
        .chamfer(0.25)
        .faces("<Z")
        .edges(cq.selectors.RadiusNthSelector(1))
        .chamfer(0.25)
        .rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
        .translate((0.0, -13.35, 0.0))
    )

    # 2. Side fasteners
    dark_bolt = build_m3_socket_bolt_parts(
        head_dia=3.76, head_h=1.35, washer_dia=4.58, washer_h=0.35, hex_af=1.68, hex_depth=0.72
    )
    nickel_bolt = build_m3_socket_bolt_parts(
        head_dia=3.30, head_h=1.19, washer_dia=4.02, washer_h=0.35, hex_af=1.48, hex_depth=0.65
    )

    nickel_heads: list[cq.Workplane] = []
    dark_heads: list[cq.Workplane] = []
    washers: list[cq.Workplane] = []
    sockets: list[cq.Workplane] = []

    def _add_fasteners(spec_parts: dict[str, cq.Workplane], placements: list[tuple[tuple[float, float, float], str]], dark: bool = False) -> None:
        for pos, ax in placements:
            h = _place_oriented(spec_parts["head"], pos, ax)
            if dark:
                dark_heads.append(h)
            else:
                nickel_heads.append(h)
            washers.append(_place_oriented(spec_parts["washer"], pos, ax))
            sockets.append(_place_oriented(spec_parts["socket"], pos, ax))

    _add_fasteners(
        dark_bolt,
        [((x, y, 21.00), ax) for x in (-9.00, 9.00) for y, ax in ((-13.00, "-Y"), (13.00, "+Y"))],
        dark=True,
    )
    _add_fasteners(
        nickel_bolt,
        [((x, y, 56.00), ax) for x in (-9.00, 9.00) for y, ax in ((-13.00, "-Y"), (13.00, "+Y"))],
        dark=False,
    )

    # 3. Inline S4_SG90 seated at Z=59.75 (spline & J4 bearing flush at Z=86.00 mm)
    sg_sub = build_sg90_v2_parts(include_horn=True, include_bearing=True)

    solids: dict[str, cq.Workplane] = {
        "hw_p04_elbow_bushing": elbow_bushing,
        "hw_p04_bolts_dark": _union_all(dark_heads),
        "hw_p04_bolts_nickel": _union_all(nickel_heads),
        "hw_p04_washers": _union_all(washers),
        "hw_p04_sockets": _union_all(sockets),
        "hw_p04_wire_brown": _make_forearm_wire(-1.48),
        "hw_p04_wire_red": _make_forearm_wire(0.0),
        "hw_p04_wire_orange": _make_forearm_wire(1.48),
    }
    for key, wp in sg_sub.items():
        solids[f"hw_p04_s4_{key}"] = wp.translate((0.0, 0.0, 59.75))

    paths: dict[str, Path] = {}
    for name, wp in solids.items():
        path = out_dir / f"{name}.stl"
        tol, ang = (0.15, 0.40) if "wire_" in name else (0.05, 0.15)
        cq.exporters.export(wp, str(path), tolerance=tol, angularTolerance=ang)
        paths[name] = path
        print(f"  [HW] Exported {name}.stl")
    return paths


def export_stage5_hardware(out_dir: Path) -> dict[str, Path]:
    """Export Stage 5 (P05 wrist pitch + P06 wrist roll) servos, hubs, flange & fasteners."""
    out_dir.mkdir(parents=True, exist_ok=True)
    j5_z = 34.0

    # --- P05 Hardware (wrist_pitch_link frame: J4=0, J5=34.0) ---
    s5_blue = (
        cq.Workplane("XY")
        .workplane(offset=3.70)
        .rect(22.50, 12.20)
        .extrude(12.10)
        .edges("|Z")
        .fillet(0.80)
    )
    s5_navy = (
        cq.Workplane("XY")
        .workplane(offset=14.60)
        .rect(19.00, 12.30)
        .extrude(1.70)
        .edges("|Z")
        .fillet(0.80)
    )
    s5_caps_blue = _make_symmetric_y_annulus(j5_z, 21.00 / 2.0, 6.40 / 2.0, 17.30, 18.60, outer_chamfer=0.35)
    s5_brass_rings = _make_symmetric_y_annulus(j5_z, 9.60 / 2.0, 5.20 / 2.0, 18.60, 19.03, outer_chamfer=0.20)
    s5_shaft = (
        cq.Workplane("XY")
        .circle(3.18)
        .extrude(37.36)
        .rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
        .translate((0.0, -18.68, j5_z))
    )

    p05_pivot_bolt = build_m3_socket_bolt_parts(
        head_dia=4.88, head_h=1.76, washer_dia=5.95, washer_h=0.35, hex_af=2.20, hex_depth=0.95
    )
    p05_clamp_bolt = build_m3_socket_bolt_parts(
        head_dia=2.36, head_h=0.85, washer_dia=2.88, washer_h=0.35, hex_af=1.06, hex_depth=0.45
    )
    p05_nickel, p05_steel, p05_washers, p05_sockets = [], [], [], []
    for pos, ax in (((0.0, -19.03, j5_z), "-Y"), ((0.0, 19.03, j5_z), "+Y")):
        p05_nickel.append(_place_oriented(p05_pivot_bolt["head"], pos, ax))
        p05_washers.append(_place_oriented(p05_pivot_bolt["washer"], pos, ax))
        p05_sockets.append(_place_oriented(p05_pivot_bolt["socket"], pos, ax))
    for x in (-7.00, 7.00):
        for y, ax in ((-18.60, "-Y"), (18.60, "+Y")):
            p05_steel.append(_place_oriented(p05_clamp_bolt["head"], (x, y, j5_z), ax))
            p05_washers.append(_place_oriented(p05_clamp_bolt["washer"], (x, y, j5_z), ax))
            p05_sockets.append(_place_oriented(p05_clamp_bolt["socket"], (x, y, j5_z), ax))

    # --- P06 Hardware (wrist_roll_link frame: J5=0, J6=34.0) ---
    sg6_sub = build_sg90_v2_parts(include_horn=False, include_bearing=False)
    flange_cut = cq.Workplane("XY").workplane(offset=24.5).rect(22.90, 12.60).extrude(6.5)
    p06_flange = (
        cq.Workplane("XY")
        .workplane(offset=25.00)
        .circle(28.60 / 2.0)
        .extrude(5.23)
        .faces(">Z")
        .edges()
        .chamfer(0.35)
        .faces("<Z")
        .edges()
        .chamfer(0.35)
        .cut(flange_cut)
    )
    p06_bearing_ring = (
        cq.Workplane("XY")
        .workplane(offset=30.23)
        .circle(26.50 / 2.0)
        .circle(16.20 / 2.0)
        .extrude(1.27)
        .faces(">Z")
        .edges(cq.selectors.RadiusNthSelector(1))
        .chamfer(0.20)
    )
    p06_horn = (
        cq.Workplane("XY")
        .workplane(offset=31.50)
        .circle(16.00 / 2.0)
        .extrude(1.80)
        .faces(">Z")
        .edges()
        .chamfer(0.20)
        .faces("<Z")
        .edges()
        .chamfer(0.20)
    )
    p06_carrier_disc = (
        cq.Workplane("XY")
        .workplane(offset=33.30)
        .circle(22.50 / 2.0)
        .extrude(0.70)
        .faces(">Z")
        .edges()
        .chamfer(0.15)
    )

    p06_clamp_bolt = build_m3_socket_bolt_parts(
        head_dia=3.30, head_h=1.19, washer_dia=4.02, washer_h=0.35, hex_af=1.48, hex_depth=0.65
    )
    p06_nickel, p06_washers, p06_sockets = [], [], []
    for x in (-14.40, 14.40):
        for y, ax in ((-7.40, "-Y"), (7.40, "+Y")):
            p06_nickel.append(_place_oriented(p06_clamp_bolt["head"], (x, y, 15.50), ax))
            p06_washers.append(_place_oriented(p06_clamp_bolt["washer"], (x, y, 15.50), ax))
            p06_sockets.append(_place_oriented(p06_clamp_bolt["socket"], (x, y, 15.50), ax))

    solids: dict[str, cq.Workplane] = {
        "hw_p05_s5_blue": s5_blue,
        "hw_p05_s5_navy": s5_navy,
        "hw_p05_s5_caps_blue": s5_caps_blue,
        "hw_p05_s5_brass_rings": s5_brass_rings,
        "hw_p05_s5_shaft": s5_shaft,
        "hw_p05_bolts_nickel": _union_all(p05_nickel),
        "hw_p05_bolts_steel": _union_all(p05_steel),
        "hw_p05_washers": _union_all(p05_washers),
        "hw_p05_sockets": _union_all(p05_sockets),
        "hw_p06_flange": p06_flange,
        "hw_p06_bearing_ring": p06_bearing_ring,
        "hw_p06_horn": p06_horn,
        "hw_p06_carrier_disc": p06_carrier_disc,
        "hw_p06_bolts_nickel": _union_all(p06_nickel),
        "hw_p06_washers": _union_all(p06_washers),
        "hw_p06_sockets": _union_all(p06_sockets),
    }
    for key, wp in sg6_sub.items():
        solids[f"hw_p06_s6_{key}"] = wp.translate((0.0, 0.0, 7.75))

    paths: dict[str, Path] = {}
    for name, wp in solids.items():
        path = out_dir / f"{name}.stl"
        cq.exporters.export(wp, str(path), tolerance=0.05, angularTolerance=0.15)
        paths[name] = path
        print(f"  [HW] Exported {name}.stl")
    return paths


def export_stage6_hardware(out_dir: Path) -> dict[str, Path]:
    """Export Stage 6 gripper palm standoffs/nuts/pins, cam pins, S7_SG90 & rubber finger pads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    az_fingers = (0.0, 120.0, 240.0)
    az_posts = (60.0, 180.0, 300.0)

    # --- P07 Hardware (gripper_palm_link frame) ---
    standoff_list = []
    guide_list = []
    for az_deg in az_posts:
        az = math.radians(az_deg)
        px, py = 14.45 * math.cos(az), 14.45 * math.sin(az)
        gx, gy = 15.82 * math.cos(az), 15.82 * math.sin(az)
        standoff_list.append(
            cq.Workplane("XY").workplane(offset=14.00).center(px, py).circle(2.55).circle(1.60).extrude(5.60)
        )
        guide_list.append(
            cq.Workplane("XY")
            .workplane(offset=22.40)
            .center(gx, gy)
            .circle(1.39)
            .extrude(3.40)
            .faces(">Z")
            .edges()
            .chamfer(0.25)
        )

    hinge_pin_base = (
        cq.Workplane("XY")
        .circle(1.63)
        .extrude(21.30)
        .faces(">Z")
        .edges()
        .chamfer(0.25)
        .faces("<Z")
        .edges()
        .chamfer(0.25)
        .rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0)
        .translate((23.0, -10.65, 14.0))
    )

    hex_dia = 5.50 / math.cos(math.pi / 6.0)
    nut_proto = (
        cq.Workplane("XY")
        .polygon(6, hex_dia)
        .extrude(1.35)
        .faces(">Z")
        .edges()
        .chamfer(0.20)
        .cut(cq.Workplane("XY").workplane(offset=-0.2).circle(1.65).extrude(1.8))
    )
    nut_pair = (
        nut_proto.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90.0).translate((23.0, 9.25, 14.0))
    ).union(
        nut_proto.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0).translate((23.0, -9.25, 14.0))
    )

    hinge_pins = _union_all([hinge_pin_base.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), az) for az in az_fingers])
    brass_nuts = _union_all([nut_pair.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), az) for az in az_fingers])

    p07_bolt = build_m3_socket_bolt_parts(
        head_dia=3.92, head_h=1.90, washer_dia=4.93, washer_h=0.45, hex_af=1.92, hex_depth=0.95
    )
    p07_heads, p07_washers, p07_sockets = [], [], []
    for az_deg in az_posts:
        az = math.radians(az_deg)
        pos = (14.45 * math.cos(az), 14.45 * math.sin(az), 22.40)
        p07_heads.append(_place_oriented(p07_bolt["head"], pos, "+Z"))
        p07_washers.append(_place_oriented(p07_bolt["washer"], pos, "+Z"))
        p07_sockets.append(_place_oriented(p07_bolt["socket"], pos, "+Z"))

    sg7_sub = build_sg90_v2_parts(include_horn=False, include_bearing=False)

    # --- P08 Cam Hub Hardware (j_gripper_cam frame) ---
    cam_pins = _union_all(
        [
            cq.Workplane("XY")
            .workplane(offset=5.95)
            .center(11.80 * math.cos(math.radians(az)), 11.80 * math.sin(math.radians(az)))
            .circle(1.70)
            .extrude(0.70)
            .faces(">Z")
            .edges()
            .chamfer(0.20)
            for az in az_fingers
        ]
    )
    p08_bolt = build_m3_socket_bolt_parts(
        head_dia=4.70, head_h=1.90, washer_dia=5.92, washer_h=0.45, hex_af=2.30, hex_depth=1.05
    )

    # --- P09 Finger Hardware (j7_finger_1 local hinge frame) ---
    cam_roller = (
        cq.Workplane("XZ")
        .workplane(offset=-5.73)
        .center(-9.85, 11.92)
        .circle(1.09)
        .extrude(11.46)
        .faces(">Y")
        .edges()
        .chamfer(0.15)
        .faces("<Y")
        .edges()
        .chamfer(0.15)
    )

    slope = math.tan(math.radians(20.0))
    def _x_in(z: float) -> float:
        return 7.40 + (z - 44.0) * slope

    pad_pts = [
        (_x_in(39.8), 39.8),
        (_x_in(39.8) + 1.60, 39.8),
        (_x_in(48.0) + 1.60, 48.0),
        (_x_in(48.0), 48.0),
    ]
    grip_pad = (
        cq.Workplane("XZ")
        .workplane(offset=-5.32)
        .polyline(pad_pts)
        .close()
        .extrude(10.64)
        .faces(">Y")
        .edges()
        .chamfer(0.22)
        .faces("<Y")
        .edges()
        .chamfer(0.22)
    )

    teeth_list = []
    for tz in (41.8, 43.1, 44.4, 45.7, 47.0):
        tx = _x_in(tz) - 0.15
        bar = (
            cq.Workplane("XZ")
            .workplane(offset=-5.32)
            .center(tx, tz)
            .rect(0.75, 0.65)
            .extrude(10.64)
        )
        teeth_list.append(bar)

    solids: dict[str, cq.Workplane] = {
        "hw_p07_standoffs": _union_all(standoff_list),
        "hw_p07_guide_posts": _union_all(guide_list),
        "hw_p07_hinge_pins": hinge_pins,
        "hw_p07_brass_nuts": brass_nuts,
        "hw_p07_bolts_nickel": _union_all(p07_heads),
        "hw_p07_washers": _union_all(p07_washers),
        "hw_p07_sockets": _union_all(p07_sockets),
        "hw_p08_cam_pins": cam_pins,
        "hw_p08_bolt_nickel": _place_oriented(p08_bolt["head"], (0.0, 0.0, 6.00), "+Z"),
        "hw_p08_washer": _place_oriented(p08_bolt["washer"], (0.0, 0.0, 6.00), "+Z"),
        "hw_p08_socket": _place_oriented(p08_bolt["socket"], (0.0, 0.0, 6.00), "+Z"),
        "hw_p09_cam_roller": cam_roller,
        "hw_p09_grip_pad": grip_pad,
        "hw_p09_grip_teeth": _union_all(teeth_list),
    }
    for key, wp in sg7_sub.items():
        solids[f"hw_p07_s7_{key}"] = wp.translate((0.0, 0.0, 0.05))

    paths: dict[str, Path] = {}
    for name, wp in solids.items():
        path = out_dir / f"{name}.stl"
        cq.exporters.export(wp, str(path), tolerance=0.05, angularTolerance=0.15)
        paths[name] = path
        print(f"  [HW] Exported {name}.stl")
    return paths
