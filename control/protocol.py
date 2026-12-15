"""Non-blocking UDP JSON telemetry & command protocol for Isaac Sim <-> UE5 <-> Dashboard."""

from __future__ import annotations

import json
import socket
import time
from typing import Any

from cad.parameters import UDP_COMMAND_PORT, UDP_TELEMETRY_PORT


class UdpJsonPublisher:
    """Non-blocking UDP JSON state publisher (60 Hz telemetry) with multi-port fan-out."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = UDP_TELEMETRY_PORT,
        extra_ports: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        self.addrs = [(host, port)]
        for ep in (extra_ports or ()):
            if ep != port:
                self.addrs.append((host, int(ep)))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.seq = 0

    def publish_state(
        self,
        joints_deg: dict[str, float],
        tcp_pos_m: list[float],
        mode: str,
        phase: str,
        props: dict[str, dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.seq += 1
        payload = {
            "seq": self.seq,
            "ts": time.time(),
            "mode": mode,
            "phase": phase,
            "joints_deg": joints_deg,
            "tcp_pos_m": tcp_pos_m,
            "props": props or {},
        }
        if extra:
            payload.update(extra)
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        for addr in self.addrs:
            try:
                self.sock.sendto(data, addr)
            except OSError:
                pass

    def close(self) -> None:
        self.sock.close()


class UdpJsonReceiver:
    """Non-blocking UDP JSON receiver that drains buffer and returns newest packet."""

    def __init__(self, host: str = "127.0.0.1", port: int = UDP_TELEMETRY_PORT) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.last_packet: dict[str, Any] | None = None

    def poll_latest(self) -> dict[str, Any] | None:
        latest = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
                latest = json.loads(data.decode("utf-8"))
            except BlockingIOError:
                break
            except (OSError, json.JSONDecodeError):
                break
        if latest is not None:
            self.last_packet = latest
        return latest

    def close(self) -> None:
        self.sock.close()


class UdpCommandClient:
    """Sends control commands (mode, manual joints, IK target, reset) to twin on port 9901."""

    def __init__(self, host: str = "127.0.0.1", port: int = UDP_COMMAND_PORT) -> None:
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, cmd: dict[str, Any]) -> None:
        data = json.dumps(cmd, separators=(",", ":")).encode("utf-8")
        try:
            self.sock.sendto(data, self.addr)
        except OSError:
            pass

    def close(self) -> None:
        self.sock.close()
