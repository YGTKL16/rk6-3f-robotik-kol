"""Zero-dependency Web Control Dashboard + Standalone Kinematic Driver for RK6-3F."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    FINGER_LIMIT_MAX_DEG,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    UDP_COMMAND_PORT,
    UDP_DASHBOARD_PORT,
    UDP_TELEMETRY_PORT,
    WORKBENCH_PROPS,
)
from control.kinematics import RK6Kinematics, downward_grasp_rot
from control.pick_and_place import PickAndPlaceStateMachine
from control.protocol import UdpCommandClient, UdpJsonPublisher, UdpJsonReceiver
from control.serial_bridge import ArduinoSerialBridge
from rl.policy import SmoothActionFilter, build_observation, load_policy

HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RK6-3F Digital Twin Control</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#2f81f7; --ok:#3fb950; --warn:#d29922; }
  * { box-sizing: border-box; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
  body { margin:0; padding:20px; background:var(--bg); color:var(--text); }
  h1 { margin:0 0 6px 0; font-size:1.35rem; }
  .sub { color:var(--muted); font-size:0.88rem; margin-bottom:18px; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap:16px; max-width:1280px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .card h2 { margin:0 0 12px 0; font-size:1.0rem; color:#9ecbff; }
  .row { display:flex; align-items:center; gap:10px; margin-bottom:9px; }
  .row label { width:135px; font-size:0.85rem; color:var(--muted); }
  .row input[type=range] { flex:1; accent-color:var(--accent); }
  .val { width:58px; text-align:right; font-family:monospace; font-size:0.86rem; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
  button { background:#21262d; color:var(--text); border:1px solid var(--border); padding:8px 13px; border-radius:8px; cursor:pointer; font-size:0.85rem; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  .stat { font-family:monospace; font-size:0.84rem; background:#0d1117; border:1px solid var(--border); padding:10px; border-radius:8px; line-height:1.5; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:600; background:#1f6feb33; color:#79c0ff; }
  input[type=number] { width:84px; background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 7px; font-family:monospace; }
</style>
</head>
<body>
  <h1>RK6-3F 6-Eksen + 3 Parmak Dijital İkiz Kontrol Paneli</h1>
  <div class="sub">Isaac Sim 6.2 &amp; Unreal Engine 5.8 Canlı Köprü (UDP 9900 / 9901)</div>
  <div class="grid">
    <div class="card">
      <h2>Eklem Kontrolü (J1–J6 + 3 Parmak)</h2>
      <div class="btns">
        <button class="primary" onclick="sendCmd({cmd:'set_mode', mode:'demo'})">Pick &amp; Place Başlat</button>
        <button onclick="sendCmd({cmd:'set_mode', mode:'policy_reach'})">AI Smooth Takip (Stage 1)</button>
        <button onclick="sendCmd({cmd:'set_mode', mode:'policy_pick'})">AI Dinamik Pick &amp; Place (Stage 2)</button>
        <button onclick="sendCmd({cmd:'set_mode', mode:'manual'})">Manuel Mod</button>
        <button onclick="resetHome()">Home / Reset</button>
      </div>
      <div id="sliders"></div>
    </div>
    <div class="card">
      <h2>Ters Kinematik (IK) Hedefi</h2>
      <div class="row"><label>Hedef X (m)</label><input id="ikx" type="number" step="0.005" value="0.175" /></div>
      <div class="row"><label>Hedef Y (m)</label><input id="iky" type="number" step="0.005" value="-0.085" /></div>
      <div class="row"><label>Hedef Z (m)</label><input id="ikz" type="number" step="0.005" value="0.045" /></div>
      <div class="btns">
        <button class="primary" onclick="sendIK()">Hedefe Git (IK)</button>
        <button onclick="setQuickIK(0.175, -0.085, 0.020)">Pick Üstü</button>
        <button onclick="setQuickIK(0.175, 0.085, 0.030)">Place Üstü</button>
      </div>
      <h2>Canlı Telemetri</h2>
      <div class="stat" id="telemetry">Bağlantı bekleniyor...</div>
      <h2 style="margin-top:14px;">Arduino / ESP32 Seri Çerçeve</h2>
      <div class="stat" id="serialFrame">S,90,118,158,90,174,90,29</div>
    </div>
  </div>
<script>
const JOINTS = __JOINTS_JSON__;
const HOME_ARM = __HOME_ARM_JSON__;
let manualTimers = null;

function initSliders() {
  const box = document.getElementById('sliders');
  JOINTS.forEach((j, idx) => {
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML = `<label>${j.name}</label>
      <input type="range" id="sl_${idx}" min="${j.min}" max="${j.max}" step="0.5" value="${HOME_ARM[idx]}" oninput="onSlider(${idx})"/>
      <span class="val" id="vl_${idx}">${HOME_ARM[idx].toFixed(1)}°</span>`;
    box.appendChild(row);
  });
  const grow = document.createElement('div');
  grow.className = 'row';
  grow.innerHTML = `<label>j7_gripper_3f</label>
    <input type="range" id="sl_grip" min="0" max="__GRIP_MAX__" step="0.5" value="4" oninput="onSlider(-1)"/>
    <span class="val" id="vl_grip">4.0°</span>`;
  box.appendChild(grow);
}

function onSlider(idx) {
  const arm = JOINTS.map((_, i) => parseFloat(document.getElementById('sl_'+i).value));
  const grip = parseFloat(document.getElementById('sl_grip').value);
  arm.forEach((v, i) => document.getElementById('vl_'+i).textContent = v.toFixed(1)+'°');
  document.getElementById('vl_grip').textContent = grip.toFixed(1)+'°';
  sendCmd({cmd:'set_joints', arm_deg: arm, grip_deg: grip});
}

function resetHome() {
  JOINTS.forEach((_, i) => {
    document.getElementById('sl_'+i).value = HOME_ARM[i];
    document.getElementById('vl_'+i).textContent = HOME_ARM[i].toFixed(1)+'°';
  });
  document.getElementById('sl_grip').value = 4.0;
  document.getElementById('vl_grip').textContent = '4.0°';
  sendCmd({cmd:'reset'});
}

function setQuickIK(x, y, z) {
  document.getElementById('ikx').value = x;
  document.getElementById('iky').value = y;
  document.getElementById('ikz').value = z;
  sendIK();
}

function sendIK() {
  const pos_m = [
    parseFloat(document.getElementById('ikx').value),
    parseFloat(document.getElementById('iky').value),
    parseFloat(document.getElementById('ikz').value),
  ];
  sendCmd({cmd:'set_ik', pos_m});
}

async function sendCmd(obj) {
  await fetch('/api/command', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(obj)});
}

async function poll() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const t = d.telemetry || {};
    const tcp = t.tcp_pos_m ? t.tcp_pos_m.map(x => (x*1000).toFixed(1)+' mm').join(', ') : '-';
    document.getElementById('telemetry').innerHTML =
      `<span class="badge">${t.mode || 'idle'}</span> Faz: <b>${t.phase || '-'}</b><br/>` +
      `Seq: ${t.seq || 0} | Kaynak: ${d.source}<br/>` +
      `TCP (mm): [${tcp}]<br/>` +
      `Parmak: ${(t.joints_deg && t.joints_deg.j7_finger_1 !== undefined) ? t.joints_deg.j7_finger_1.toFixed(1)+'°' : '-'}`;
    document.getElementById('serialFrame').textContent = d.serial_frame || '-';
  } catch (e) {}
}

initSliders();
setInterval(poll, 120);
</script>
</body>
</html>
"""


class TwinDashboardBackend:
    """Bridges Web UI <-> Isaac Sim UDP (9902) OR standalone kinematic driver -> UE5 (9900)."""

    def __init__(
        self,
        standalone: bool = False,
        port_pub: int = UDP_TELEMETRY_PORT,
        port_sub: int = UDP_DASHBOARD_PORT,
        port_cmd: int = UDP_COMMAND_PORT,
    ) -> None:
        self.standalone = standalone
        self.kin = RK6Kinematics()
        self.sm = PickAndPlaceStateMachine(hz=60.0, loop=True)
        self.serial = ArduinoSerialBridge(port=None)
        self.cmd_tx = UdpCommandClient(port=port_cmd)
        self.rx = None if standalone else UdpJsonReceiver(port=port_sub)
        self.pub = UdpJsonPublisher(port=port_pub) if standalone else None

        self.lock = threading.Lock()
        self.mode = "demo"
        self.arm_deg = np.array(HOME_ARM_DEG, dtype=float)
        self.grip_deg = float(HOME_GRIP_DEG)
        self.phase = "HOME"
        self.policy_model = self.policy_norm = None
        self.policy_filter = SmoothActionFilter()
        self._policy_step = 0
        self._reach_target: np.ndarray | None = None
        self._active_reach_target: list[float] | None = None
        self._prev_q7 = np.radians(list(HOME_ARM_DEG) + [HOME_GRIP_DEG]).astype(np.float32)
        ckpt_path = ROOT_DIR / "rl" / "checkpoints" / "rk6_smooth_policy.pt"
        if standalone and ckpt_path.exists():
            try:
                self.policy_model, self.policy_norm, _ = load_policy(ckpt_path, device="cpu")
            except Exception as exc:
                print(f"[WEB] Policy preload skipped: {exc}")
        self.latest_telemetry: dict[str, Any] = {
            "seq": 0,
            "mode": "idle",
            "phase": "INIT",
            "joints_deg": {j["name"]: v for j, v in zip(ARM_JOINTS, HOME_ARM_DEG)},
            "tcp_pos_m": [0.1733, 0.0, 0.0755],
        }
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def handle_command(self, cmd: dict[str, Any]) -> None:
        if not self.standalone:
            self.cmd_tx.send(cmd)
        with self.lock:
            ctype = cmd.get("cmd")
            if ctype == "set_mode" and cmd.get("mode") in ("demo", "manual", "ik", "policy_reach", "policy_pick"):
                self.mode = cmd["mode"]
                if self.mode in ("policy_reach", "policy_pick"):
                    q_cur = np.radians(list(self.arm_deg) + [self.grip_deg]).astype(np.float32)
                    self.policy_filter.reset(q_cur)
                    self._prev_q7[:] = q_cur
                    self._policy_step = 0
            elif ctype == "set_reach_target" and "pos_m" in cmd:
                self._reach_target = np.asarray(cmd["pos_m"], dtype=np.float32)
                self.mode = "policy_reach"
            elif ctype == "set_joints":
                self.mode = "manual"
                if "arm_deg" in cmd and len(cmd["arm_deg"]) == 6:
                    self.arm_deg = self.kin.clamp_deg(cmd["arm_deg"])
                if "grip_deg" in cmd:
                    self.grip_deg = float(max(0.0, min(FINGER_LIMIT_MAX_DEG, cmd["grip_deg"])))
                self.phase = "MANUAL"
            elif ctype == "set_ik" and "pos_m" in cmd:
                self.mode = "ik"
                pos = cmd["pos_m"]
                yaw = math.atan2(pos[1], pos[0]) if abs(pos[0]) + abs(pos[1]) > 1e-4 else 0.0
                q_sol, _, _, _ = self.kin.inverse_kinematics_deg(pos, target_rot=downward_grasp_rot(yaw), q_init_deg=self.arm_deg)
                self.arm_deg = q_sol
                self.phase = "IK_TARGET"
            elif ctype == "reset":
                self.sm.reset(0)
                self.arm_deg = np.array(HOME_ARM_DEG, dtype=float)
                self.grip_deg = float(HOME_GRIP_DEG)
                self.phase = "HOME"

    def _loop(self) -> None:
        dt = 1.0 / 60.0
        while self._running:
            t0 = time.time()
            if self.standalone and self.pub is not None:
                with self.lock:
                    if self.mode != "policy_reach":
                        self._active_reach_target = None
                    if self.mode == "demo":
                        st = self.sm.step()
                        self.arm_deg = st.arm_deg
                        self.grip_deg = st.grip_deg
                        self.phase = f"{st.phase}:{st.target_prop}"
                    elif self.mode in ("policy_reach", "policy_pick") and self.policy_model is not None:
                        import torch

                        if self._policy_step % 2 == 0:
                            q_cur = np.radians(list(self.arm_deg) + [self.grip_deg]).astype(np.float32)
                            qd_cur = (q_cur - self._prev_q7) * 30.0
                            self._prev_q7[:] = q_cur
                            fk_now = self.kin.forward_kinematics(q_cur[:6])
                            if self.mode == "policy_reach":
                                if self._reach_target is not None:
                                    t_pos = self._reach_target
                                else:
                                    t_sec = self._policy_step / 60.0
                                    t_pos = (
                                        np.array([0.165, 0.0, 0.095], dtype=np.float32)
                                        + np.array([0.032, 0.068, 0.032], dtype=np.float32)
                                        * np.sin(np.array([0.65, 0.90, 0.75], dtype=np.float32) * t_sec)
                                    ).astype(np.float32)
                                self._active_reach_target = [round(float(v), 5) for v in t_pos]
                                obs_v = build_observation(
                                    q_cur, qd_cur, self.policy_filter.a_filt,
                                    fk_now["tcp_pos"], fk_now["tcp_rot"],
                                    t_pos, np.zeros(3, dtype=np.float32), 0.0,
                                )
                                self.phase = "AI_REACH"
                            else:
                                self._active_reach_target = None
                                c_pos = np.array(WORKBENCH_PROPS[0]["pick_pos_m"], dtype=np.float32)
                                g_pos = np.array(WORKBENCH_PROPS[0]["place_pos_m"], dtype=np.float32)
                                obs_v = build_observation(
                                    q_cur, qd_cur, self.policy_filter.a_filt,
                                    fk_now["tcp_pos"], fk_now["tcp_rot"],
                                    c_pos, g_pos, 1.0,
                                )
                                self.phase = "AI_PICK_PLACE"
                            obs_n = torch.from_numpy(self.policy_norm.normalize(obs_v)).unsqueeze(0)
                            act_t, _, _ = self.policy_model.act(obs_n, deterministic=True)
                            q_tgt7, _, _ = self.policy_filter.step(act_t.squeeze(0).numpy())
                            self.arm_deg = np.degrees(q_tgt7[:6])
                            self.grip_deg = float(np.degrees(q_tgt7[6]))
                        self._policy_step += 1
                    fk = self.kin.forward_kinematics_deg(self.arm_deg)
                    joints = {j["name"]: round(float(v), 3) for j, v in zip(ARM_JOINTS, self.arm_deg)}
                    joints["j_gripper_cam"] = round(min(90.0, self.grip_deg * 2.5), 3)
                    for i in range(1, 4):
                        joints[f"j7_finger_{i}"] = round(self.grip_deg, 3)
                    props_dict = {
                        p["name"]: {"pos_m": list(p["pick_pos_m"]), "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                        for p in WORKBENCH_PROPS
                    }
                    # Animate picked prop in standalone mode during LIFT/CARRY/PLACE_DESCEND
                    if ":" in self.phase:
                        ph_name, target = self.phase.split(":", 1)
                        if ph_name in ("LIFT", "CARRY", "PLACE_DESCEND"):
                            props_dict[target]["pos_m"] = [round(float(v), 5) for v in fk["tcp_pos"]]
                        elif ph_name in ("RELEASE", "RETRACT", "HOME"):
                            for p in WORKBENCH_PROPS:
                                if p["name"] == target:
                                    props_dict[target]["pos_m"] = list(p["place_pos_m"])

                    self.pub.publish_state(
                        joints_deg=joints,
                        tcp_pos_m=[round(float(v), 5) for v in fk["tcp_pos"]],
                        mode=self.mode,
                        phase=self.phase,
                        props=props_dict,
                        extra={"reach_target_m": self._active_reach_target},
                    )
                    self.latest_telemetry = {
                        "seq": self.pub.seq,
                        "mode": self.mode,
                        "phase": self.phase,
                        "joints_deg": joints,
                        "tcp_pos_m": [round(float(v), 5) for v in fk["tcp_pos"]],
                    }
            elif self.rx is not None:
                pkt = self.rx.poll_latest()
                if pkt is not None:
                    with self.lock:
                        self.latest_telemetry = pkt
            elapsed = time.time() - t0
            time.sleep(max(0.002, dt - elapsed))

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            tel = dict(self.latest_telemetry)
            jmap = tel.get("joints_deg", {})
            arm_vals = [float(jmap.get(j["name"], v)) for j, v in zip(ARM_JOINTS, HOME_ARM_DEG)]
            grip_val = float(jmap.get("j7_finger_1", HOME_GRIP_DEG))
            return {
                "source": "standalone-kinematic" if self.standalone else "isaac-udp",
                "telemetry": tel,
                "serial_frame": self.serial.encode_frame(arm_vals, grip_val).strip(),
            }

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        if self.rx:
            self.rx.close()
        if self.pub:
            self.pub.close()
        self.cmd_tx.close()


def render_html() -> bytes:
    joints_meta = [{"name": j["name"], "min": j["limit_deg"][0], "max": j["limit_deg"][1]} for j in ARM_JOINTS]
    html = (
        HTML_PAGE.replace("__JOINTS_JSON__", json.dumps(joints_meta))
        .replace("__HOME_ARM_JSON__", json.dumps(HOME_ARM_DEG))
        .replace("__GRIP_MAX__", str(FINGER_LIMIT_MAX_DEG))
    )
    return html.encode("utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="RK6-3F Web Control Dashboard")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--standalone", action="store_true", help="Run built-in kinematic driver streaming to UE5 without Isaac Sim")
    args = p.parse_args()

    backend = TwinDashboardBackend(standalone=args.standalone)
    html_bytes = render_html()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/index"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_bytes)
            elif self.path == "/api/state":
                body = json.dumps(backend.get_snapshot()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/command":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                cmd = json.loads(raw.decode("utf-8"))
                backend.handle_command(cmd)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[WEB] RK6-3F Dashboard listening on http://127.0.0.1:{args.port} (standalone={args.standalone})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
        srv.server_close()


if __name__ == "__main__":
    main()
