"""UE5 Editor startup hook: adds Python path, auto-frames camera, starts UDP bridge, resets sim."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import unreal

PY_DIR = Path(__file__).resolve().parent
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import ue5_live_bridge  # noqa: E402, F401

_STARTUP_STATE = {"ticks": 0, "handle": None}


def _send_reset_to_isaac() -> None:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(b'{"cmd":"reset"}', ("127.0.0.1", 9901))
        sock.close()
        unreal.log("[RK6] Sent startup reset sync to Isaac Sim (UDP 9901).")
    except Exception:
        pass


def _on_startup_tick(delta_seconds: float) -> None:
    _STARTUP_STATE["ticks"] += 1
    if _STARTUP_STATE["ticks"] < 5:
        return
    if _STARTUP_STATE["handle"] is not None:
        unreal.unregister_slate_post_tick_callback(_STARTUP_STATE["handle"])
        _STARTUP_STATE["handle"] = None
    try:
        ed_sub = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
        world = ed_sub.get_editor_world()
        if world and "RK6_Workbench_Twin" in world.get_name():
            ue5_live_bridge.frame_camera()
            ue5_live_bridge.start_bridge()
            _send_reset_to_isaac()
    except Exception as exc:
        unreal.log_warning(f"[RK6] Startup callback warning: {exc}")


if unreal.is_editor():
    _STARTUP_STATE["handle"] = unreal.register_slate_post_tick_callback(_on_startup_tick)

unreal.log("[RK6] init_unreal loaded. Call ue5_live_bridge.frame_camera() / start_bridge() anytime.")
