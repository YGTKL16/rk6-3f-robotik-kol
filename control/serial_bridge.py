"""Arduino / ESP32 PWM-degree serial hardware bridge for RK6-3F servos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from cad.parameters import ARM_JOINTS, FINGER_LIMIT_MAX_DEG


@dataclass
class ServoChannelConfig:
    neutral_pwm_deg: float = 90.0
    direction: float = 1.0
    trim_deg: float = 0.0
    min_pwm_deg: float = 0.0
    max_pwm_deg: float = 180.0


class ArduinoSerialBridge:
    """Maps RK6-3F joint angles to Arduino/ESP32 serial frames & parses feedback."""

    def __init__(self, port: str | None = None, baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate
        self.serial_conn = None
        self.channels = [
            ServoChannelConfig(neutral_pwm_deg=90.0, direction=1.0),   # J1 MG996R
            ServoChannelConfig(neutral_pwm_deg=90.0, direction=1.0),   # J2 MG996R
            ServoChannelConfig(neutral_pwm_deg=90.0, direction=1.0),   # J3 MG996R
            ServoChannelConfig(neutral_pwm_deg=90.0, direction=1.0),   # J4 SG90
            ServoChannelConfig(neutral_pwm_deg=90.0, direction=1.0),   # J5 SG90
            ServoChannelConfig(neutral_pwm_deg=90.0, direction=1.0),   # J6 SG90
            ServoChannelConfig(neutral_pwm_deg=15.0, direction=3.5),   # S7 Gripper SG90 (0..36 deg -> 15..141 PWM deg)
        ]
        if port:
            self.connect(port, baudrate)

    def connect(self, port: str, baudrate: int = 115200) -> bool:
        try:
            import serial  # type: ignore
            self.serial_conn = serial.Serial(port, baudrate, timeout=0.02)
            return True
        except Exception:
            self.serial_conn = None
            return False

    def encode_frame(self, arm_deg: Sequence[float], grip_deg: float) -> str:
        """Encode [j1..j6, grip] into 'S,p1,p2,p3,p4,p5,p6,pg\\n' (integer 0..180 deg)."""
        vals: list[int] = []
        for idx in range(6):
            cfg = self.channels[idx]
            raw = float(arm_deg[idx]) * cfg.direction + cfg.neutral_pwm_deg + cfg.trim_deg
            clamped = int(round(max(cfg.min_pwm_deg, min(cfg.max_pwm_deg, raw))))
            vals.append(clamped)
        g_cfg = self.channels[6]
        g_clamped_joint = max(0.0, min(FINGER_LIMIT_MAX_DEG, float(grip_deg)))
        g_pwm = g_clamped_joint * g_cfg.direction + g_cfg.neutral_pwm_deg + g_cfg.trim_deg
        vals.append(int(round(max(g_cfg.min_pwm_deg, min(g_cfg.max_pwm_deg, g_pwm)))))
        return "S," + ",".join(str(v) for v in vals) + "\n"

    def decode_frame(self, line: str) -> tuple[list[float], float]:
        """Decode 'S,p1..p6,pg' back to (arm_deg[6], grip_deg)."""
        parts = line.strip().split(",")
        if len(parts) != 8 or parts[0] != "S":
            raise ValueError(f"Invalid RK6 serial frame: {line!r}")
        pwms = [float(x) for x in parts[1:]]
        arm_deg: list[float] = []
        for idx in range(6):
            cfg = self.channels[idx]
            lo, hi = ARM_JOINTS[idx]["limit_deg"]
            j = (pwms[idx] - cfg.neutral_pwm_deg - cfg.trim_deg) / cfg.direction
            arm_deg.append(max(lo, min(hi, j)))
        g_cfg = self.channels[6]
        g = (pwms[6] - g_cfg.neutral_pwm_deg - g_cfg.trim_deg) / g_cfg.direction
        return arm_deg, max(0.0, min(FINGER_LIMIT_MAX_DEG, g))

    def send_pose(self, arm_deg: Sequence[float], grip_deg: float) -> str:
        frame = self.encode_frame(arm_deg, grip_deg)
        if self.serial_conn is not None:
            self.serial_conn.write(frame.encode("ascii"))
        return frame

    def close(self) -> None:
        if self.serial_conn is not None:
            self.serial_conn.close()
            self.serial_conn = None
