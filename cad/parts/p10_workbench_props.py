"""P10: 3D-printable calibration workbench props (cube, cylinder, puck)."""

from __future__ import annotations

import cadquery as cq


def build_prop_cube(size_mm: float = 32.0) -> cq.Workplane:
    """Build 32 mm calibration pick-and-place cube centered at origin."""
    return (
        cq.Workplane("XY")
        .workplane(offset=-size_mm / 2.0)
        .rect(size_mm, size_mm)
        .extrude(size_mm)
        .edges()
        .chamfer(1.2)
    )


def build_prop_cylinder(dia_mm: float = 34.0, height_mm: float = 44.0) -> cq.Workplane:
    """Build Ø34x44 mm cylindrical target centered at origin."""
    return (
        cq.Workplane("XY")
        .workplane(offset=-height_mm / 2.0)
        .circle(dia_mm / 2.0)
        .extrude(height_mm)
        .edges()
        .chamfer(1.0)
    )


def build_prop_puck(dia_mm: float = 36.0, height_mm: float = 28.0) -> cq.Workplane:
    """Build Ø36x28 mm chamfered calibration puck centered at origin."""
    return (
        cq.Workplane("XY")
        .workplane(offset=-height_mm / 2.0)
        .circle(dia_mm / 2.0)
        .extrude(height_mm)
        .edges()
        .chamfer(2.0)
    )
