"""Single source of truth for RK6-3F dimensions, tolerances, servo specs, and kinematics."""

from __future__ import annotations

import math
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Manufacturing & 3D Printing Parameters (all linear dims in mm)
# ---------------------------------------------------------------------------
PRINT_CLEARANCE = 0.20          # Per-side fit clearance for 3D-printed cavities
SHAFT_CLEARANCE = 0.25          # Clearance for bores and pivot shafts
MIN_WALL_THICKNESS = 2.40       # Minimum structural PLA wall thickness
PLA_DENSITY_KG_PER_M3 = 1240.0  # Standard PLA filament density (100% effective or scaled by infill)
EFFECTIVE_INFILL_FACTOR = 0.55  # Realistic printed effective density factor (~35% infill + 4 perimeters)

# M3 / M4 fastener specs (mm)
M3_CLEAR_DIA = 3.4
M3_TAP_DIA = 2.7
M3_HEAD_DIA = 5.8
M4_CLEAR_DIA = 4.4
M4_HEAD_DIA = 7.4


# ---------------------------------------------------------------------------
# Servo Specifications (Detailed Parametric Models)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ServoSpec:
    name: str
    body_l: float           # Length along mounting axis (mm)
    body_w: float           # Width (mm)
    body_h: float           # Total body height excluding spline (mm)
    flange_l: float         # Mounting ear total length (mm)
    flange_t: float         # Mounting ear thickness (mm)
    flange_z_from_bot: float  # Bottom of mounting flange from body bottom (mm)
    shaft_offset_x: float   # Spline axis offset from body center along X/length (mm)
    shaft_dia: float        # Output spline diameter (mm)
    shaft_h: float          # Spline protrusion above body top (mm)
    horn_dia: float         # Horn outer diameter or span (mm)
    horn_t: float           # Horn thickness (mm)
    hole_spacing_x: float   # Mounting hole spacing along length (mm)
    hole_spacing_y: float   # Mounting hole spacing along width (mm)
    hole_dia: float         # Mounting screw hole dia (mm)
    mass_kg: float          # Actual servo mass (kg)
    stall_torque_nm: float  # Stall torque at 6V (N*m)


MG996R_SPEC = ServoSpec(
    name="MG996R",
    body_l=40.7,
    body_w=19.7,
    body_h=42.9,
    flange_l=54.0,
    flange_t=2.5,
    flange_z_from_bot=27.0,
    shaft_offset_x=10.0,
    shaft_dia=5.9,
    shaft_h=4.0,
    horn_dia=20.0,
    horn_t=2.2,
    hole_spacing_x=48.5,
    hole_spacing_y=10.0,
    hole_dia=4.2,
    mass_kg=0.055,
    stall_torque_nm=1.08,
)

SG90_SPEC = ServoSpec(
    name="SG90",
    body_l=22.5,
    body_w=12.2,
    body_h=22.7,
    flange_l=32.2,
    flange_t=2.5,
    flange_z_from_bot=15.9,
    shaft_offset_x=5.4,
    shaft_dia=4.8,
    shaft_h=3.6,
    horn_dia=16.0,
    horn_t=1.8,
    hole_spacing_x=27.5,
    hole_spacing_y=0.0,
    hole_dia=2.2,
    mass_kg=0.009,
    stall_torque_nm=0.18,
)


# ---------------------------------------------------------------------------
# Reference-Matched Structural Dimensions (mm)
# ---------------------------------------------------------------------------
# P01: Base Housing (Photo 1 middle part: ~130 x 95 mm hexagonal enclosure)
BASE_LENGTH_X = 130.0
BASE_WIDTH_Y = 96.0
BASE_HEIGHT_Z = 50.0
BASE_BOTTOM_PLATE_T = 3.5
BASE_WALL_T = 3.2
BASE_CHAMFER_R = 8.0

# P02: Turntable & Shoulder (Photo 3 & 1 top part: ~95 mm disc + 68x46 upright)
TURNTABLE_DIA = 95.0
TURNTABLE_THICKNESS = 6.0
SHOULDER_BLOCK_W_X = 56.0
SHOULDER_BLOCK_D_Y = 38.0
SHOULDER_PIVOT_Z = 38.0        # J2 height above J1 (Z_world = 50 + 38 = 88 mm)
SHOULDER_TOP_Z = 56.0
SHOULDER_YOKE_GAP_Y = 14.8     # Space for sleek upper arm hub (14.0 mm + 0.8 mm clearance)

# P03: Upper Arm Warren Truss (Photo 1 bottom part: ~150 mm overall, 115 mm C2C)
UPPER_ARM_C2C = 115.0          # J2 to J3 distance along +Z
UPPER_ARM_HUB_DIA = 36.0       # Total length = 115 + 36 = 151 mm
UPPER_ARM_THICKNESS_Y = 14.0   # Sleek 14 mm truss matching Photo 1
UPPER_ARM_RIB_T = 3.0

# P04: Forearm Housing (Photo 2 left part: ~98-102 mm overall, Ø15.5 mm elbow bore)
FOREARM_HUB_DIA = 36.0
FOREARM_ELBOW_BORE_DIA = 15.5
FOREARM_J3_TO_J4 = 86.0        # J3 to J4 origin
FOREARM_BODY_W = 26.0
FOREARM_BODY_H = 26.0

# P05: Wrist Pitch Clevis (Photo 2 middle-right: ~40 mm)
WRIST_PITCH_J4_TO_J5 = 34.0
WRIST_PITCH_WIDTH_Y = 24.0
WRIST_PITCH_ARM_GAP_Y = 15.6

# P06: Wrist Roll Carrier
WRIST_ROLL_J5_TO_J6 = 34.0
WRIST_ROLL_HUB_DIA = 26.0

# P07-P09: 120° 3-Finger Synchronized Gripper (sleek Y-star palm)
PALM_DIA = 56.0
PALM_HEIGHT_Z = 14.0
PALM_CAP_Z = 19.60             # v2 p07b_gripper_palm_cap seat Z in gripper_palm_link frame
PALM_CAP_T = 2.8
FINGER_HINGE_RADIUS = 23.0     # Radial distance from palm Z axis to finger hinge
FINGER_HINGE_Z = 14.0          # Hinge height in palm frame
FINGER_AZIMUTHS_DEG = (0.0, 120.0, 240.0)
FINGER_LENGTH_Z = 48.0         # Finger height from hinge
FINGER_PAD_LOCAL_X = 9.5       # Radial outward offset of pad contact face at 0 deg
FINGER_PAD_LOCAL_Z = 45.0      # Pad center Z above hinge
FINGER_PAD_ANGLE_DEG = 20.0    # Inner pad tilt so pad is vertical at ~20 deg closed grasp
FINGER_WIDTH_Y = 11.0
FINGER_LIMIT_MIN_DEG = 0.0
FINGER_LIMIT_MAX_DEG = 36.0
CAM_HUB_DIA = 24.0
CAM_HUB_H = 6.0
TCP_Z_IN_PALM = 58.0           # Center between fingertips at grasp pose (~20 deg)


# ---------------------------------------------------------------------------
# Kinematic Chain Definition (SI meters for URDF / USD / Kinematics)
# ---------------------------------------------------------------------------
# Each joint connects parent_link -> child_link at xyz_mm in parent frame.
ARM_JOINTS = [
    {
        "name": "j1_waist_yaw",
        "parent": "base_link",
        "child": "turntable_link",
        "xyz_mm": (0.0, 0.0, BASE_HEIGHT_Z),
        "axis": (0.0, 0.0, 1.0),
        "limit_deg": (-170.0, 170.0),
        "home_deg": 0.0,
        "servo": "MG996R",
        "max_effort": 8.0,
        "max_vel_rad": 3.2,
        "stiffness": 320.0,
        "damping": 32.0,
    },
    {
        "name": "j2_shoulder_pitch",
        "parent": "turntable_link",
        "child": "upper_arm_link",
        "xyz_mm": (0.0, 0.0, SHOULDER_PIVOT_Z),
        "axis": (0.0, 1.0, 0.0),
        "limit_deg": (-95.0, 95.0),
        "home_deg": 28.0,
        "servo": "MG996R",
        "max_effort": 10.0,
        "max_vel_rad": 2.8,
        "stiffness": 380.0,
        "damping": 38.0,
    },
    {
        "name": "j3_elbow_pitch",
        "parent": "upper_arm_link",
        "child": "forearm_link",
        "xyz_mm": (0.0, 0.0, UPPER_ARM_C2C),
        "axis": (0.0, 1.0, 0.0),
        "limit_deg": (-130.0, 130.0),
        "home_deg": 68.0,
        "servo": "MG996R",
        "max_effort": 8.0,
        "max_vel_rad": 3.0,
        "stiffness": 320.0,
        "damping": 32.0,
    },
    {
        "name": "j4_forearm_roll",
        "parent": "forearm_link",
        "child": "wrist_pitch_link",
        "xyz_mm": (0.0, 0.0, FOREARM_J3_TO_J4),
        "axis": (0.0, 0.0, 1.0),
        "limit_deg": (-170.0, 170.0),
        "home_deg": 0.0,
        "servo": "SG90",
        "max_effort": 4.0,
        "max_vel_rad": 4.0,
        "stiffness": 180.0,
        "damping": 18.0,
    },
    {
        "name": "j5_wrist_pitch",
        "parent": "wrist_pitch_link",
        "child": "wrist_roll_link",
        "xyz_mm": (0.0, 0.0, WRIST_PITCH_J4_TO_J5),
        "axis": (0.0, 1.0, 0.0),
        "limit_deg": (-110.0, 110.0),
        "home_deg": 84.0,
        "servo": "SG90",
        "max_effort": 4.0,
        "max_vel_rad": 4.0,
        "stiffness": 180.0,
        "damping": 18.0,
    },
    {
        "name": "j6_wrist_roll",
        "parent": "wrist_roll_link",
        "child": "gripper_palm_link",
        "xyz_mm": (0.0, 0.0, WRIST_ROLL_J5_TO_J6),
        "axis": (0.0, 0.0, 1.0),
        "limit_deg": (-180.0, 180.0),
        "home_deg": 0.0,
        "servo": "SG90",
        "max_effort": 3.0,
        "max_vel_rad": 4.5,
        "stiffness": 140.0,
        "damping": 14.0,
    },
]


def get_finger_joints() -> list[dict]:
    """Return 3 symmetric 120-deg finger joint definitions in gripper_palm_link frame."""
    joints = []
    for idx, az_deg in enumerate(FINGER_AZIMUTHS_DEG, start=1):
        az = math.radians(az_deg)
        x = FINGER_HINGE_RADIUS * math.cos(az)
        y = FINGER_HINGE_RADIUS * math.sin(az)
        # Axis (sin(phi), -cos(phi), 0) gives inward tilt for positive rotation (+theta)
        ax_x = round(math.sin(az), 8)
        ax_y = round(-math.cos(az), 8)
        joints.append({
            "name": f"j7_finger_{idx}",
            "parent": "gripper_palm_link",
            "child": f"finger_{idx}_link",
            "azimuth_deg": az_deg,
            "xyz_mm": (round(x, 6), round(y, 6), FINGER_HINGE_Z),
            "rpy_rad": (0.0, 0.0, round(az, 8)),
            "axis_in_palm": (ax_x, ax_y, 0.0),
            "axis_in_child": (0.0, -1.0, 0.0),  # Local Y_f is tangent; -Y_f tilts +Z toward -X_f (center)
            "limit_deg": (FINGER_LIMIT_MIN_DEG, FINGER_LIMIT_MAX_DEG),
            "home_deg": 4.0,
            "max_effort": 1.6,
            "max_vel_rad": 3.0,
            "stiffness": 70.0,
            "damping": 14.0,
        })
    return joints


CAM_HUB_JOINT = {
    "name": "j_gripper_cam",
    "parent": "gripper_palm_link",
    "child": "cam_hub_link",
    "xyz_mm": (0.0, 0.0, 25.5),
    "axis": (0.0, 0.0, 1.0),
    "limit_deg": (0.0, 90.0),
    "home_deg": 10.0,
    "max_effort": 0.5,
    "max_vel_rad": 5.0,
    "stiffness": 30.0,
    "damping": 3.0,
}

HOME_ARM_DEG = [j["home_deg"] for j in ARM_JOINTS]
HOME_GRIP_DEG = 4.0


# ---------------------------------------------------------------------------
# Workbench & Pick-and-Place Scene Layout (meters, world Z-up, base at 0,0,0)
# ---------------------------------------------------------------------------
WORKBENCH_SIZE_M = (0.72, 0.72, 0.030)
WORKBENCH_CENTER_M = (0.12, 0.0, -0.015)

PICK_PAD_POS_M = (0.170, -0.085, 0.002)
PLACE_TRAY_POS_M = (0.170, 0.095, 0.002)

WORKBENCH_PROPS = [
    {
        "name": "cube_red",
        "shape": "cube",
        "size_mm": (32.0, 32.0, 32.0),
        "pick_pos_m": (0.175, -0.085, 0.016),
        "place_pos_m": (0.175, 0.085, 0.016),
        "mass_kg": 0.028,
        "color_rgb": (0.86, 0.18, 0.16),
        "stl_name": "p10a_prop_cube.stl",
    },
    {
        "name": "cyl_blue",
        "shape": "cylinder",
        "size_mm": (34.0, 34.0, 44.0),
        "pick_pos_m": (0.140, -0.115, 0.022),
        "place_pos_m": (0.140, 0.115, 0.022),
        "mass_kg": 0.032,
        "color_rgb": (0.15, 0.45, 0.88),
        "stl_name": "p10b_prop_cylinder.stl",
    },
    {
        "name": "puck_yellow",
        "shape": "puck",
        "size_mm": (36.0, 36.0, 28.0),
        "pick_pos_m": (0.195, -0.045, 0.014),
        "place_pos_m": (0.195, 0.055, 0.014),
        "mass_kg": 0.024,
        "color_rgb": (0.93, 0.74, 0.12),
        "stl_name": "p10c_prop_puck.stl",
    },
]

# Material palette (linear-ish sRGB 0..1)
COLORS = {
    "pla_black": (0.09, 0.095, 0.11, 1.0),
    "pla_dark_gray": (0.16, 0.17, 0.19, 1.0),
    "mg996r_body": (0.12, 0.13, 0.15, 1.0),
    "mg996r_label": (0.78, 0.62, 0.15, 1.0),
    "brass_spline": (0.78, 0.62, 0.24, 1.0),
    "alu_horn": (0.76, 0.78, 0.82, 1.0),
    "sg90_blue": (0.08, 0.40, 0.88, 0.80),
    "nylon_white": (0.92, 0.94, 0.96, 1.0),
    "rubber_pad": (0.14, 0.16, 0.19, 1.0),
    "steel_bolt": (0.65, 0.68, 0.72, 1.0),
}

UDP_TELEMETRY_PORT = 9900
UDP_COMMAND_PORT = 9901
UDP_DASHBOARD_PORT = 9902
