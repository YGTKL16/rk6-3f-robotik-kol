"""P07: Sculpted 120-deg 3-spoke gripper palm base & S7 retaining cap (v2)."""

from __future__ import annotations

import math

import cadquery as cq

from cad.parameters import (
    FINGER_AZIMUTHS_DEG,
    FINGER_HINGE_RADIUS,
    FINGER_HINGE_Z,
    FINGER_WIDTH_Y,
    M3_CLEAR_DIA,
    PALM_CAP_T,
    PALM_HEIGHT_Z,
    PRINT_CLEARANCE,
    SG90_SPEC,
)


def _rotate_z(wp: cq.Workplane, deg: float) -> cq.Workplane:
    return wp.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), deg)


def build_gripper_palm_base() -> cq.Workplane:
    """Build v2 P07 gripper palm base in gripper_palm_link frame (J6=0, hinges at R=23, Z=14)."""
    h_z = PALM_HEIGHT_Z  # 14.0 mm
    slot_w = FINGER_WIDTH_Y + 0.70  # 11.70 mm (0.35 mm per-side finger clearance)
    clevis_w = 18.50                # Y_local in [-9.25, +9.25]

    # 1. Central cylindrical core (OD=38 mm, Z=0..14 mm)
    palm = (
        cq.Workplane("XY")
        .workplane(offset=0.0)
        .circle(19.0)
        .extrude(h_z)
        .faces(">Z")
        .edges()
        .chamfer(0.45)
        .faces("<Z")
        .edges()
        .chamfer(0.45)
    )

    # 2. Three radial finger hinge clevises at 0, 120, 240 deg
    for az_deg in FINGER_AZIMUTHS_DEG:
        spoke = _rotate_z(
            cq.Workplane("XY")
            .workplane(offset=0.0)
            .center(19.25, 0.0)
            .rect(18.50, clevis_w)
            .extrude(h_z)
            .edges("|Z")
            .fillet(1.2)
            .faces("<Z")
            .edges()
            .chamfer(0.45),
            az_deg,
        )
        ear_crown = _rotate_z(
            cq.Workplane("XZ")
            .workplane(offset=-clevis_w / 2.0)
            .center(FINGER_HINGE_RADIUS, FINGER_HINGE_Z)
            .circle(5.50)
            .extrude(clevis_w)
            .faces(">Y")
            .edges()
            .chamfer(0.35)
            .faces("<Y")
            .edges()
            .chamfer(0.35),
            az_deg,
        )
        palm = palm.union(spoke).union(ear_crown)

    # 3. Centered internal S7_SG90 housing pocket (0.20 mm clearance around 22.5 x 12.2 mm)
    s = SG90_SPEC
    sg90_pocket = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .rect(s.body_l + 2.0 * PRINT_CLEARANCE, s.body_w + 2.0 * PRINT_CLEARANCE)
        .extrude(15.5)
    )
    palm = palm.cut(sg90_pocket)

    # 4. Three finger clevis slots (clearing R=5.5 hinge boss & 35 deg closed inward sweep down to X=11.5)
    for az_deg in FINGER_AZIMUTHS_DEG:
        ear_slot = _rotate_z(
            cq.Workplane("XY")
            .workplane(offset=7.20)
            .center(21.00, 0.0)
            .rect(19.0, slot_w)
            .extrude(14.0),
            az_deg,
        )
        hinge_bore = _rotate_z(
            cq.Workplane("XZ")
            .workplane(offset=-clevis_w / 2.0 - 1.5)
            .center(FINGER_HINGE_RADIUS, FINGER_HINGE_Z)
            .circle(M3_CLEAR_DIA / 2.0)
            .extrude(clevis_w + 3.0),
            az_deg,
        )
        palm = palm.cut(ear_slot).cut(hinge_bore)

    # 5. Standoff M3 tap holes (60, 180, 300 deg) & underside J6 mounting holes (0, 120, 240 deg)
    standoff_pts = [
        (14.45 * math.cos(math.radians(az)), 14.45 * math.sin(math.radians(az)))
        for az in (60.0, 180.0, 300.0)
    ]
    mount_pts = [
        (14.45 * math.cos(math.radians(az)), 14.45 * math.sin(math.radians(az)))
        for az in FINGER_AZIMUTHS_DEG
    ]
    standoff_holes = (
        cq.Workplane("XY")
        .workplane(offset=0.0)
        .pushPoints(standoff_pts)
        .circle(1.50)
        .extrude(14.5)
    )
    j6_mount_holes = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .pushPoints(mount_pts)
        .circle(1.10)
        .extrude(7.0)
    )
    return palm.cut(standoff_holes).cut(j6_mount_holes)


def build_gripper_palm_cap() -> cq.Workplane:
    """Build v2 P07b retaining collar (OD=35 mm, Z=0..2.8 mm; mounted at Z_palm=19.6 mm)."""
    t = PALM_CAP_T  # 2.80 mm
    cap = (
        cq.Workplane("XY")
        .workplane(offset=0.0)
        .circle(17.50)
        .extrude(t)
        .faces(">Z")
        .edges()
        .chamfer(0.35)
        .faces("<Z")
        .edges()
        .chamfer(0.35)
    )
    s = SG90_SPEC
    sg90_window = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .rect(s.body_l + 2.0 * PRINT_CLEARANCE, s.body_w + 2.0 * PRINT_CLEARANCE)
        .extrude(t + 1.0)
    )
    bolt_pts = [
        (14.45 * math.cos(math.radians(az)), 14.45 * math.sin(math.radians(az)))
        for az in (60.0, 180.0, 300.0)
    ]
    bolt_holes = (
        cq.Workplane("XY")
        .workplane(offset=-0.50)
        .pushPoints(bolt_pts)
        .circle(M3_CLEAR_DIA / 2.0)
        .extrude(t + 1.0)
    )
    return cap.cut(sg90_window).cut(bolt_holes)
