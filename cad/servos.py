"""Detailed parametric CadQuery models for MG996R and SG90 servos.

Origin convention for both servos:
- Origin (0, 0, 0) is on the output shaft axis at the top face of the main
  rectangular housing.
- Output spline points along +Z.
- Body extends downward along -Z and bulk of body extends toward -X
  (body center is at x = -shaft_offset_x).
"""

from __future__ import annotations

import cadquery as cq
from cad.parameters import MG996R_SPEC, SG90_SPEC


def build_mg996r_parts(include_horn: bool = True) -> dict[str, cq.Workplane]:
    """Build detailed MG996R subcomponents for multi-material rendering & CAD."""
    s = MG996R_SPEC
    cx = -s.shaft_offset_x
    flange_z_mid = -s.body_h + s.flange_z_from_bot + s.flange_t / 2.0

    # 1. Main 3-tier housing + mounting ears with 4 screw holes
    lower_h = 8.0
    mid_h = s.body_h - lower_h - 10.5
    upper_h = 10.5

    lower = (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h)
        .center(cx, 0.0)
        .rect(s.body_l - 0.8, s.body_w - 0.8)
        .extrude(lower_h)
        .edges("|Z")
        .fillet(1.4)
    )
    mid = (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h + lower_h - 0.5)
        .center(cx, 0.0)
        .rect(s.body_l, s.body_w)
        .extrude(mid_h + 0.5)
        .edges("|Z")
        .fillet(1.6)
    )
    upper = (
        cq.Workplane("XY")
        .workplane(offset=-upper_h - 0.5)
        .center(cx, 0.0)
        .rect(s.body_l - 0.3, s.body_w - 0.3)
        .extrude(upper_h + 0.5)
        .edges("|Z")
        .fillet(1.5)
    )
    # Shoulder boss around output shaft
    boss = (
        cq.Workplane("XY")
        .workplane(offset=-0.5)
        .circle(6.4)
        .extrude(2.0)
        .faces(">Z")
        .chamfer(0.5)
    )
    # Mounting flange with 4 mounting holes
    flange = (
        cq.Workplane("XY")
        .workplane(offset=flange_z_mid - s.flange_t / 2.0)
        .center(cx, 0.0)
        .rect(s.flange_l, s.body_w)
        .extrude(s.flange_t)
        .edges("|Z")
        .fillet(1.2)
    )
    body = lower.union(mid).union(upper).union(boss).union(flange)

    # Cut 4 mounting holes in flange
    hole_pts = [
        (cx - s.hole_spacing_x / 2.0, -s.hole_spacing_y / 2.0),
        (cx - s.hole_spacing_x / 2.0, s.hole_spacing_y / 2.0),
        (cx + s.hole_spacing_x / 2.0, -s.hole_spacing_y / 2.0),
        (cx + s.hole_spacing_x / 2.0, s.hole_spacing_y / 2.0),
    ]
    holes = (
        cq.Workplane("XY")
        .workplane(offset=flange_z_mid - s.flange_t)
        .pushPoints(hole_pts)
        .circle(s.hole_dia / 2.0)
        .extrude(s.flange_t * 2.5)
    )
    body = body.cut(holes)

    # Wire strain-relief boot on -X end
    boot = (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h + 4.5)
        .center(cx - s.body_l / 2.0 - 2.2, 0.0)
        .rect(5.0, 6.4)
        .extrude(5.2)
        .edges("|Z")
        .fillet(1.2)
    )

    # 2. Brass output spline
    spline = (
        cq.Workplane("XY")
        .workplane(offset=1.0)
        .circle(s.shaft_dia / 2.0)
        .extrude(s.shaft_h + 0.5)
        .faces(">Z")
        .chamfer(0.4)
    )

    # 3. Side label plate (gold/yellow MG996R badge detail)
    label = (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h + 10.5)
        .center(cx, -s.body_w / 2.0 - 0.15)
        .rect(24.0, 0.4)
        .extrude(13.0)
    )

    parts: dict[str, cq.Workplane] = {
        "body": body.union(boot),
        "spline": spline,
        "label": label,
    }

    if include_horn:
        horn_disc = (
            cq.Workplane("XY")
            .workplane(offset=s.shaft_h - 0.6)
            .circle(s.horn_dia / 2.0)
            .extrude(s.horn_t)
            .faces(">Z")
            .chamfer(0.3)
        )
        # Central hub boss on horn + 4 bolt holes
        horn_hub = (
            cq.Workplane("XY")
            .workplane(offset=s.shaft_h - 1.2)
            .circle(4.5)
            .extrude(s.horn_t + 1.0)
        )
        horn_holes = (
            cq.Workplane("XY")
            .workplane(offset=s.shaft_h - 1.5)
            .pushPoints([(7.0, 0.0), (-7.0, 0.0), (0.0, 7.0), (0.0, -7.0)])
            .circle(1.1)
            .extrude(s.horn_t + 2.5)
        )
        parts["horn"] = horn_disc.union(horn_hub).cut(horn_holes)

    return parts


def build_mg996r(include_horn: bool = True) -> cq.Workplane:
    """Return unified MG996R solid (for STL export & clearance validation)."""
    parts = build_mg996r_parts(include_horn=include_horn)
    out = parts["body"].union(parts["spline"]).union(parts["label"])
    if "horn" in parts:
        out = out.union(parts["horn"])
    return out


def build_mg996r_cavity_envelope(clearance: float = 0.20) -> cq.Workplane:
    """Return simplified rectangular keepout volume for boolean pocket cuts."""
    s = MG996R_SPEC
    cx = -s.shaft_offset_x
    return (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h - clearance)
        .center(cx, 0.0)
        .rect(s.body_l + 2.0 * clearance, s.body_w + 2.0 * clearance)
        .extrude(s.body_h + 2.0 * clearance)
    )


def build_sg90_parts(include_horn: bool = True) -> dict[str, cq.Workplane]:
    """Build detailed SG90 micro-servo subcomponents."""
    s = SG90_SPEC
    cx = -s.shaft_offset_x
    flange_z_mid = -s.body_h + s.flange_z_from_bot + s.flange_t / 2.0

    # Translucent blue housing
    main_box = (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h)
        .center(cx, 0.0)
        .rect(s.body_l, s.body_w)
        .extrude(s.body_h)
        .edges("|Z")
        .fillet(0.9)
    )
    dome_main = (
        cq.Workplane("XY")
        .workplane(offset=-0.3)
        .circle(s.body_w / 2.0)
        .extrude(4.3)
        .faces(">Z")
        .chamfer(0.4)
    )
    dome_aux = (
        cq.Workplane("XY")
        .workplane(offset=-0.3)
        .center(-5.8, 0.0)
        .circle(2.5)
        .extrude(4.1)
    )
    flange = (
        cq.Workplane("XY")
        .workplane(offset=flange_z_mid - s.flange_t / 2.0)
        .center(cx, 0.0)
        .rect(s.flange_l, s.body_w)
        .extrude(s.flange_t)
        .edges("|Z")
        .fillet(0.8)
    )
    tab_holes = (
        cq.Workplane("XY")
        .workplane(offset=flange_z_mid - s.flange_t)
        .pushPoints([(cx - s.hole_spacing_x / 2.0, 0.0), (cx + s.hole_spacing_x / 2.0, 0.0)])
        .circle(s.hole_dia / 2.0)
        .extrude(s.flange_t * 2.5)
    )
    boot = (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h + 2.5)
        .center(cx - s.body_l / 2.0 - 1.5, 0.0)
        .rect(3.4, 4.4)
        .extrude(3.6)
        .edges("|Z")
        .fillet(0.8)
    )
    body = main_box.union(dome_main).union(dome_aux).union(flange).cut(tab_holes).union(boot)

    # White nylon gear spline
    spline = (
        cq.Workplane("XY")
        .workplane(offset=3.8)
        .circle(s.shaft_dia / 2.0)
        .extrude(s.shaft_h + 0.2)
    )

    parts: dict[str, cq.Workplane] = {
        "body": body,
        "spline": spline,
    }

    if include_horn:
        # Single-arm white nylon servo horn along +X
        horn_hub = (
            cq.Workplane("XY")
            .workplane(offset=5.6)
            .circle(3.6)
            .extrude(s.horn_t + 0.6)
        )
        horn_arm = (
            cq.Workplane("XY")
            .workplane(offset=5.6)
            .center(7.0, 0.0)
            .rect(14.0, 4.4)
            .extrude(s.horn_t)
            .edges("|Z")
            .fillet(1.4)
        )
        horn_holes = (
            cq.Workplane("XY")
            .workplane(offset=5.2)
            .pushPoints([(7.0, 0.0), (10.0, 0.0), (12.5, 0.0)])
            .circle(0.75)
            .extrude(s.horn_t + 1.5)
        )
        parts["horn"] = horn_hub.union(horn_arm).cut(horn_holes)

    return parts


def build_sg90(include_horn: bool = True) -> cq.Workplane:
    """Return unified SG90 solid (for STL export & clearance validation)."""
    parts = build_sg90_parts(include_horn=include_horn)
    out = parts["body"].union(parts["spline"])
    if "horn" in parts:
        out = out.union(parts["horn"])
    return out


def build_sg90_cavity_envelope(clearance: float = 0.20) -> cq.Workplane:
    """Return simplified rectangular keepout volume for SG90 pockets."""
    s = SG90_SPEC
    cx = -s.shaft_offset_x
    return (
        cq.Workplane("XY")
        .workplane(offset=-s.body_h - clearance)
        .center(cx, 0.0)
        .rect(s.body_l + 2.0 * clearance, s.body_w + 2.0 * clearance)
        .extrude(s.body_h + 4.0 + clearance)
    )
