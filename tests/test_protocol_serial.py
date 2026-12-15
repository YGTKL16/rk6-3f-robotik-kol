"""Tests for UDP JSON telemetry/command protocol and Arduino/ESP32 serial bridge."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import ARM_JOINTS, HOME_ARM_DEG
from control.protocol import UdpCommandClient, UdpJsonPublisher, UdpJsonReceiver
from control.serial_bridge import ArduinoSerialBridge


def test_udp_roundtrip() -> None:
    rx_ue5 = UdpJsonReceiver(host="127.0.0.1", port=19900)
    rx_web = UdpJsonReceiver(host="127.0.0.1", port=19902)
    tx = UdpJsonPublisher(host="127.0.0.1", port=19900, extra_ports=[19902])
    try:
        joints = {j["name"]: float(v) for j, v in zip(ARM_JOINTS, HOME_ARM_DEG)}
        joints["j7_finger_1"] = 18.5
        tx.publish_state(
            joints_deg=joints,
            tcp_pos_m=[0.173, 0.0, 0.075],
            mode="demo",
            phase="GRASP",
            props={"cube_red": {"pos_m": [0.175, -0.085, 0.016], "quat_xyzw": [0, 0, 0, 1]}},
        )
        time.sleep(0.01)
        pkt = rx_ue5.poll_latest()
        pkt_web = rx_web.poll_latest()
        assert pkt is not None and pkt_web is not None, "Did not receive fan-out UDP packets"
        assert pkt["mode"] == "demo" and pkt_web["seq"] == pkt["seq"]
        assert pkt["phase"] == "GRASP"
        assert abs(pkt["joints_deg"]["j2_shoulder_pitch"] - 28.0) < 1e-6
        assert pkt["props"]["cube_red"]["pos_m"][0] == 0.175
    finally:
        tx.close()
        rx_ue5.close()
        rx_web.close()

    cmd_rx = UdpJsonReceiver(host="127.0.0.1", port=19901)
    cmd_tx = UdpCommandClient(host="127.0.0.1", port=19901)
    try:
        cmd_tx.send({"cmd": "set_mode", "mode": "manual"})
        time.sleep(0.01)
        pkt = cmd_rx.poll_latest()
        assert pkt is not None and pkt["cmd"] == "set_mode" and pkt["mode"] == "manual"
    finally:
        cmd_tx.close()
        cmd_rx.close()
    print("  [PROTO] UDP telemetry & command loopback: PASSED")


def test_serial_bridge_loopback() -> None:
    bridge = ArduinoSerialBridge(port=None)
    cases = [
        (HOME_ARM_DEG, 4.0),
        ([0.0, -45.0, 60.0, 30.0, -30.0, 90.0], 22.0),
        ([-85.0, 85.0, -85.0, -85.0, 85.0, -85.0], 35.0),
    ]
    for arm_deg, grip_deg in cases:
        frame = bridge.encode_frame(arm_deg, grip_deg)
        assert frame.startswith("S,") and frame.endswith("\n")
        dec_arm, dec_grip = bridge.decode_frame(frame)
        for a, d in zip(arm_deg, dec_arm):
            assert abs(a - d) <= 1.0, f"Serial arm quantization err: {a} vs {d}"
        assert abs(grip_deg - dec_grip) <= 0.5, f"Serial grip err: {grip_deg} vs {dec_grip}"
    print("  [SERIAL] Arduino/ESP32 PWM encode/decode loopback: PASSED")


if __name__ == "__main__":
    print("[TEST] Running Protocol & Serial Bridge verification...")
    test_udp_roundtrip()
    test_serial_bridge_loopback()
    print("[TEST] ALL PROTOCOL & SERIAL TESTS PASSED!")
