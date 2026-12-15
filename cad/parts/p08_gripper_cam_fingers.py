"""P08 & P09: Central 3-lobe synchronized cam hub and skeletonized curved finger jaw (v2)."""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq

from cad.parameters import (
    CAM_HUB_DIA,
    CAM_HUB_H,
    FINGER_AZIMUTHS_DEG,
    FINGER_WIDTH_Y,
    M3_CLEAR_DIA,
)


def build_central_cam_hub() -> cq.Workplane:
    """Build v2 P08 3-lobe synchronized cam hub in j_gripper_cam frame (Z in [-3.2, 6.0] mm)."""
    r_cam = CAM_HUB_DIA / 2.0  # 12.0 mm
    h = CAM_HUB_H              # 6.0 mm

    # 1. Lower spline coupling collar (Z=-3.20..+0.20)
    collar = (
        cq.Workplane("XY")
        .workplane(offset=-3.20)
        .circle(8.00)
        .extrude(3.40)
        .faces("<Z")
        .edges()
        .chamfer(0.30)
    )

    # 2. Main cam disc + 3 rounded radial lobes at 0, 120, 240 deg (R_max ~ 17.4 mm)
    disc = cq.Workplane("XY").workplane(offset=0.0).circle(r_cam).extrude(h)
    cam_body = disc
    for az_deg in FINGER_AZIMUTHS_DEG:
        lobe = (
            cq.Workplane("XY")
            .workplane(offset=0.0)
            .center(11.70, 0.0)
            .rect(11.40, 7.40)
            .extrude(h)
            .edges("|Z")
            .fillet(3.40)
            .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), az_deg)
        )
        cam_body = cam_body.union(lobe)

    cam_body = cam_body.faces(">Z").edges().chamfer(0.35)
    hub = collar.union(cam_body)

    # 3. Central S7 spline socket, central M3 screw thru-bore & 3x brass pin sockets
    spline_bore = cq.Workplane("XY").workplane(offset=-3.50).circle(2.55).extrude(5.70)
    center_bolt = cq.Workplane("XY").workplane(offset=-3.50).circle(M3_CLEAR_DIA / 2.0).extrude(10.0)
    pin_pts = [
        (11.80 * math.cos(math.radians(az)), 11.80 * math.sin(math.radians(az)))
        for az in FINGER_AZIMUTHS_DEG
    ]
    pin_sockets = (
        cq.Workplane("XY")
        .workplane(offset=3.00)
        .pushPoints(pin_pts)
        .circle(1.70)
        .extrude(3.50)
    )
    return hub.cut(spline_bore).cut(center_bolt).cut(pin_sockets)


def build_finger_jaw() -> cq.Workplane:
    """Build v2 P09 skeletonized curved finger jaw in j7_finger_1 local hinge frame."""
    w_y = FINGER_WIDTH_Y  # 11.00 mm (Y in [-5.50, +5.50])
    slope = math.tan(math.radians(20.0))

    x_seat_bot = 7.40 + (39.8 - 44.0) * slope + 1.35
    x_seat_top = 7.40 + (48.0 - 44.0) * slope + 1.35

    profile_xz = [
        (-3.5, -4.0),
        (-11.8, 10.0),
        (-11.8, 13.5),
        (-8.5, 14.5),
        (1.8, 9.5),
        (6.8, 21.0),
        (8.6, 33.0),
        (x_seat_bot, 39.8),
        (x_seat_top, 48.0),
        (13.8, 48.0),
        (16.4, 39.0),
        (16.7, 25.0),
        (13.8, 12.0),
        (5.4, 0.0),
        (3.5, -4.5),
    ]
    body = (
        cq.Workplane("XZ")
        .workplane(offset=-w_y / 2.0)
        .polyline(profile_xz)
        .close()
        .extrude(w_y)
    )
    hinge_boss = (
        cq.Workplane("XZ")
        .workplane(offset=-w_y / 2.0)
        .center(0.0, 0.0)
        .circle(5.50)
        .extrude(w_y)
    )
    finger = (
        hinge_boss.union(body)
        .faces(">Y")
        .edges()
        .chamfer(0.38)
        .faces("<Y")
        .edges()
        .chamfer(0.38)
    )

    # Skeletonized mid-shank weight-relief window
    shank_window = (
        cq.Workplane("XZ")
        .workplane(offset=-w_y / 2.0 - 1.5)
        .center(11.4, 28.0)
        .slot2D(10.0, 3.0, 82.0)
        .extrude(w_y + 3.0)
    )
    hinge_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-w_y / 2.0 - 1.5)
        .center(0.0, 0.0)
        .circle(M3_CLEAR_DIA / 2.0)
        .extrude(w_y + 3.0)
    )
    roller_bore = (
        cq.Workplane("XZ")
        .workplane(offset=-w_y / 2.0 - 1.5)
        .center(-9.85, 11.92)
        .circle(1.15)
        .extrude(w_y + 3.0)
    )

    return finger.cut(shank_window).cut(hinge_bore).cut(roller_bore)


def export_stage6() -> None:
    """Build and export Stage 6 (P07, P07b, P08, P09) STEP, STL, and hardware/pad meshes."""
    from cad.hardware import export_stage6_hardware
    from cad.parts.p07_gripper_palm import build_gripper_palm_base, build_gripper_palm_cap

    root = Path(__file__).resolve().parents[2]
    step_dir = root / "cad" / "export" / "step"
    stl_dir = root / "cad" / "export" / "stl"
    v2_stl_dir = stl_dir / "v2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    v2_stl_dir.mkdir(parents=True, exist_ok=True)

    parts = {
        "p07_gripper_palm_base": build_gripper_palm_base(),
        "p07b_gripper_palm_cap": build_gripper_palm_cap(),
        "p08_central_cam_hub": build_central_cam_hub(),
        "p09_finger_jaw": build_finger_jaw(),
    }
    for name, wp in parts.items():
        cq.exporters.export(wp, str(step_dir / f"{name}.step"))
        cq.exporters.export(wp, str(stl_dir / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
        cq.exporters.export(wp, str(v2_stl_dir / f"{name}.stl"), tolerance=0.05, angularTolerance=0.14)
        print(f"  [CAD v2] Exported {name}: STEP + STL")

    export_stage6_hardware(v2_stl_dir)


if __name__ == "__main__":
    export_stage6()
