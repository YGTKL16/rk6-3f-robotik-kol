"""Live UDP bridge & verified RH-to-UE5 kinematic driver for RK6-3F in UE 5.8."""

from __future__ import annotations

import json
import math
import socket
from typing import Any

import unreal

UDP_PORT = 9900

JOINT_AXES_LOCAL = {
    "j1_waist_yaw": (0.0, 0.0, 1.0),
    "j2_shoulder_pitch": (0.0, 1.0, 0.0),
    "j3_elbow_pitch": (0.0, 1.0, 0.0),
    "j4_forearm_roll": (0.0, 0.0, 1.0),
    "j5_wrist_pitch": (0.0, 1.0, 0.0),
    "j6_wrist_roll": (0.0, 0.0, 1.0),
    "j_gripper_cam": (0.0, 0.0, 1.0),
    "j7_finger_1": (0.0, -1.0, 0.0),
    "j7_finger_2": (0.0, -1.0, 0.0),
    "j7_finger_3": (0.0, -1.0, 0.0),
}

_BRIDGE_STATE: dict[str, Any] = {
    "sock": None,
    "tick_handle": None,
    "pivots": {},
    "props": {},
    "reach_target": None,
    "last_seq": -1,
}


def pos_m_to_ue_cm(pos_m: list[float] | tuple[float, float, float]) -> unreal.Vector:
    """Convert RH Z-up meters (x, y, z) to UE5 LH Z-up cm (x*100, -y*100, z*100)."""
    return unreal.Vector(float(pos_m[0]) * 100.0, -float(pos_m[1]) * 100.0, float(pos_m[2]) * 100.0)


def quat_rh_xyzw_to_ue_rotator(qx: float, qy: float, qz: float, qw: float) -> unreal.Rotator:
    """Convert RH quaternion (x,y,z,w) to UE5 LH rotator via Y-mirror conjugation."""
    return unreal.Quat(-float(qx), float(qy), -float(qz), float(qw)).rotator()


def axis_angle_rh_to_ue_rotator(axis: tuple[float, float, float], deg: float) -> unreal.Rotator:
    """Convert RH axis-angle rotation (degrees) into UE5 LH FRotator."""
    half = math.radians(float(deg)) * 0.5
    s = math.sin(half)
    c = math.cos(half)
    n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2) or 1.0
    qx = (axis[0] / n) * s
    qy = (axis[1] / n) * s
    qz = (axis[2] / n) * s
    return quat_rh_xyzw_to_ue_rotator(qx, qy, qz, c)


def _find_scene_actors() -> tuple[dict[str, unreal.Actor], dict[str, unreal.Actor]]:
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    all_actors = sub.get_all_level_actors()
    pivots: dict[str, unreal.Actor] = {}
    props: dict[str, unreal.Actor] = {}
    for act in all_actors:
        label = act.get_actor_label()
        if label.startswith("Pivot_"):
            jname = label[len("Pivot_"):]
            pivots[jname] = act
        elif label.startswith("RK6_Prop_"):
            pname = label[len("RK6_Prop_"):]
            props[pname] = act
    return pivots, props


def apply_pose_deg(joints_deg: dict[str, float], pivots: dict[str, unreal.Actor] | None = None) -> None:
    """Apply joint angles (deg) to all RK6 pivot actors in UE5."""
    if pivots is None:
        if not _BRIDGE_STATE["pivots"]:
            _BRIDGE_STATE["pivots"], _BRIDGE_STATE["props"] = _find_scene_actors()
        pivots = _BRIDGE_STATE["pivots"]

    for jname, axis in JOINT_AXES_LOCAL.items():
        act = pivots.get(jname)
        if act is None or jname not in joints_deg:
            continue
        deg = float(joints_deg[jname])
        rot = axis_angle_rh_to_ue_rotator(axis, deg)
        # Finger pivots have fixed 120-deg parent azimuth on FingerMount_i, so Pivot_j7_finger_i uses pure local hinge rotation
        act.set_actor_relative_rotation(rot, False, False)


def apply_props_state(props_data: dict[str, dict[str, Any]], props: dict[str, unreal.Actor] | None = None) -> None:
    """Update dynamic prop actor transforms from telemetry packet."""
    if props is None:
        props = _BRIDGE_STATE["props"]
    for pname, pinfo in props_data.items():
        act = props.get(pname)
        if act is None:
            continue
        pos = pos_m_to_ue_cm(pinfo["pos_m"])
        q = pinfo.get("quat_xyzw", [0.0, 0.0, 0.0, 1.0])
        rot = quat_rh_xyzw_to_ue_rotator(q[0], q[1], q[2], q[3])
        act.set_actor_location_and_rotation(pos, rot, False, False)


def _ensure_reach_target_actor() -> unreal.Actor | None:
    """Find or spawn a small movable green sphere actor for Stage 1 live reach tracking."""
    try:
        sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for act in sub.get_all_level_actors():
            if act.get_actor_label() == "RK6_ReachTarget":
                act.set_actor_scale3d(unreal.Vector(0.024, 0.024, 0.024))
                return act

        act = sub.spawn_actor_from_class(
            unreal.StaticMeshActor,
            unreal.Vector(0.0, 0.0, -500.0),
            unreal.Rotator(0.0, 0.0, 0.0),
        )
        if act is None:
            return None
        act.set_actor_label("RK6_ReachTarget")
        smc = act.get_editor_property("static_mesh_component")
        sphere_mesh = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Sphere") or unreal.load_asset(
            "/Engine/BasicShapes/Sphere.Sphere"
        )
        if sphere_mesh is not None:
            smc.set_static_mesh(sphere_mesh)
        smc.set_mobility(unreal.ComponentMobility.MOVABLE)
        smc.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        try:
            smc.set_cast_shadow(False)
        except Exception:
            pass
        act.set_actor_scale3d(unreal.Vector(0.024, 0.024, 0.024))

        mat_applied = False
        try:
            base_mat = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/BasicShapeMaterial") or unreal.load_asset(
                "/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"
            )
            if base_mat is not None:
                mid = smc.create_dynamic_material_instance(0, base_mat)
                if mid is not None:
                    mid.set_vector_parameter_value("Color", unreal.LinearColor(0.08, 0.95, 0.35, 1.0))
                    mat_applied = True
        except Exception:
            pass
        if not mat_applied:
            try:
                fallback_mat = unreal.EditorAssetLibrary.load_asset(
                    "/Game/RK6/Meshes/env_place_tray/env_place_tray/Materials/env_place_tray_mat"
                )
                if fallback_mat is not None:
                    smc.set_material(0, fallback_mat)
            except Exception:
                pass

        act.set_actor_hidden_in_game(True)
        try:
            act.set_is_temporarily_hidden_in_editor(True)
        except Exception:
            pass
        unreal.log("[RK6 Bridge] Spawned live RK6_ReachTarget sphere actor.")
        return act
    except Exception as exc:
        unreal.log_warning(f"[RK6 Bridge] Could not initialize RK6_ReachTarget actor: {exc}")
        return None


def apply_reach_target(target_m: list[float] | tuple[float, float, float] | None) -> None:
    """Move/show or hide the UE5 RK6_ReachTarget sphere actor based on telemetry."""
    act = _BRIDGE_STATE.get("reach_target")
    if act is None:
        act = _ensure_reach_target_actor()
        _BRIDGE_STATE["reach_target"] = act
        if act is None:
            return

    if target_m is not None and len(target_m) == 3:
        act.set_actor_location(pos_m_to_ue_cm(target_m), False, False)
        act.set_actor_hidden_in_game(False)
        try:
            act.set_is_temporarily_hidden_in_editor(False)
        except Exception:
            pass
    else:
        act.set_actor_location(unreal.Vector(0.0, 0.0, -500.0), False, False)
        act.set_actor_hidden_in_game(True)
        try:
            act.set_is_temporarily_hidden_in_editor(True)
        except Exception:
            pass


def _tick_callback(delta_seconds: float) -> None:
    sock = _BRIDGE_STATE["sock"]
    if sock is None:
        return
    latest = None
    while True:
        try:
            data, _ = sock.recvfrom(65535)
            latest = json.loads(data.decode("utf-8"))
        except BlockingIOError:
            break
        except Exception:
            break
    if latest is None:
        return
    seq = int(latest.get("seq", 0))
    if seq == _BRIDGE_STATE["last_seq"]:
        return
    _BRIDGE_STATE["last_seq"] = seq
    if "joints_deg" in latest:
        apply_pose_deg(latest["joints_deg"])
    if "props" in latest:
        apply_props_state(latest["props"])
    apply_reach_target(latest.get("reach_target_m"))


def start_bridge(port: int = UDP_PORT) -> None:
    """Start non-blocking UDP receiver in UE5 Slate post-tick."""
    stop_bridge()
    pivots, props = _find_scene_actors()
    _BRIDGE_STATE["pivots"] = pivots
    _BRIDGE_STATE["props"] = props
    _BRIDGE_STATE["reach_target"] = _ensure_reach_target_actor()
    _BRIDGE_STATE["last_seq"] = -1

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.setblocking(False)
    _BRIDGE_STATE["sock"] = sock
    _BRIDGE_STATE["tick_handle"] = unreal.register_slate_post_tick_callback(_tick_callback)
    unreal.log(f"[RK6 Bridge] Started UDP listener on 127.0.0.1:{port} (pivots={len(pivots)}, props={len(props)})")


def frame_camera() -> None:
    """Point UE5 perspective viewport camera cleanly at the desktop RK6-3F robot & props."""
    try:
        ed_sub = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
        ed_sub.set_level_viewport_camera_info(
            unreal.Vector(56.0, 40.0, 30.0),
            unreal.Rotator(roll=0.0, pitch=-22.0, yaw=-142.0),
        )
        unreal.log("[RK6 Bridge] Viewport camera framed on RK6-3F workbench.")
    except Exception as exc:
        unreal.log_warning(f"[RK6 Bridge] Could not frame camera: {exc}")


def stop_bridge() -> None:
    if _BRIDGE_STATE["tick_handle"] is not None:
        unreal.unregister_slate_post_tick_callback(_BRIDGE_STATE["tick_handle"])
        _BRIDGE_STATE["tick_handle"] = None
    if _BRIDGE_STATE["sock"] is not None:
        _BRIDGE_STATE["sock"].close()
        _BRIDGE_STATE["sock"] = None
    unreal.log("[RK6 Bridge] Stopped UDP listener")
