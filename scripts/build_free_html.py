#!/usr/bin/env python3
"""Build standalone 100%-offline free-motion 3D studio HTML for RK6-3F."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    CAM_HUB_JOINT,
    FINGER_AZIMUTHS_DEG,
    FINGER_HINGE_RADIUS,
    FINGER_HINGE_Z,
    FINGER_LIMIT_MAX_DEG,
    FINGER_LIMIT_MIN_DEG,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    PICK_PAD_POS_M,
    PLACE_TRAY_POS_M,
    TCP_Z_IN_PALM,
    WORKBENCH_CENTER_M,
    WORKBENCH_PROPS,
    WORKBENCH_SIZE_M,
)

DEFAULT_THREE_BUNDLE = Path(
    "/home/ygtkula/.gemini/antigravity-cli/brain/a4682f58-197c-4ae1-95e8-a8b368074dea/scratch/three_bundle/three_bundle.min.js"
)
UE5_GLB_DIR = ROOT_DIR / "assets" / "meshes" / "ue5"
DEFAULT_OUT = ROOT_DIR / "RK6-3F_Serbest_Studio.html"

GLB_KEYS = [
    "base_link",
    "turntable_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_pitch_link",
    "wrist_roll_link",
    "gripper_palm_link",
    "cam_hub_link",
    "finger_link",
    "p10a_prop_cube",
    "p10b_prop_cylinder",
    "p10c_prop_puck",
]

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RK6-3F · Tam Serbest 3D Hareket Stüdyosu</title>
<style>
  :root {
    --panel-bg: #111921;
    --panel-card: #18232d;
    --panel-border: #2a3a47;
    --text: #ebf2f6;
    --muted: #8ea5b4;
    --accent: #22c59b;
    --accent-dim: #145e4b;
    --warn: #f59e0b;
    --cyan: #38bdf8;
    --studio-bg: radial-gradient(ellipse at 48% 36%, #ffffff 0%, #e9eef2 62%, #d4dfe6 100%);
  }
  body.dark-studio {
    --studio-bg: radial-gradient(ellipse at 48% 36%, #24323f 0%, #141c24 68%, #0c1218 100%);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font: 13.5px/1.42 Inter, system-ui, -apple-system, sans-serif;
    background: var(--panel-bg);
    color: var(--text);
    overflow: hidden;
  }
  main {
    display: grid;
    grid-template-columns: 1fr clamp(345px, 28vw, 415px);
    height: 100svh;
    min-height: 600px;
  }
  #studio {
    position: relative;
    background: var(--studio-bg);
    overflow: hidden;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
    touch-action: none;
  }
  header {
    position: absolute;
    left: 22px;
    top: 18px;
    pointer-events: none;
    color: #14222b;
  }
  body.dark-studio header { color: #e8f1f5; }
  header h1 {
    margin: 0;
    font-size: clamp(22px, 2.5vw, 34px);
    letter-spacing: -0.04em;
    font-weight: 760;
    line-height: 1.05;
  }
  header p {
    margin: 4px 0 0;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.03em;
    opacity: 0.72;
  }
  #camBar {
    position: absolute;
    right: 18px;
    top: 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    justify-content: flex-end;
    max-width: 65%;
  }
  .pill {
    cursor: pointer;
    background: rgba(255, 255, 255, 0.88);
    color: #15232b;
    border: 1px solid rgba(25, 50, 62, 0.14);
    padding: 6px 10px;
    border-radius: 7px;
    font: 600 12px/1.2 system-ui, sans-serif;
    backdrop-filter: blur(6px);
    transition: all 0.12s ease;
  }
  body.dark-studio .pill {
    background: rgba(22, 33, 43, 0.85);
    color: #e6f0f5;
    border-color: rgba(145, 190, 210, 0.22);
  }
  .pill:hover { border-color: var(--accent); color: #0f765c; }
  body.dark-studio .pill:hover { color: var(--accent); }
  .pill.on {
    background: var(--accent);
    color: #09221b;
    border-color: var(--accent);
  }
  #hud {
    position: absolute;
    left: 20px;
    bottom: 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px 12px;
    align-items: center;
    max-width: calc(100% - 40px);
    background: rgba(255, 255, 255, 0.92);
    color: #16242c;
    border: 1px solid rgba(25, 50, 62, 0.12);
    border-radius: 10px;
    padding: 8px 12px;
    font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace;
    box-shadow: 0 6px 20px rgba(15, 32, 42, 0.10);
    backdrop-filter: blur(8px);
    pointer-events: none;
  }
  body.dark-studio #hud {
    background: rgba(17, 25, 33, 0.90);
    color: #e6f1f6;
    border-color: rgba(120, 165, 190, 0.2);
  }
  #hud b {
    font-family: system-ui, sans-serif;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #0e7c61;
    margin-right: 4px;
  }
  body.dark-studio #hud b { color: var(--accent); }
  #hudTag {
    background: #0e7c611c;
    color: #0b664f;
    padding: 2px 8px;
    border-radius: 999px;
    font-family: system-ui, sans-serif;
    font-size: 11.5px;
    font-weight: 700;
  }
  body.dark-studio #hudTag { background: #22c59b26; color: #5eead4; }
  #kbdHint {
    position: absolute;
    left: 20px;
    bottom: 58px;
    right: auto;
    font-size: 11px;
    font-weight: 600;
    color: #354954;
    background: rgba(255, 255, 255, 0.80);
    border: 1px solid rgba(25, 50, 62, 0.10);
    padding: 6px 10px;
    border-radius: 8px;
    pointer-events: none;
  }
  body.dark-studio #kbdHint {
    color: #a5bac6;
    background: rgba(17, 25, 33, 0.82);
    border-color: rgba(120, 165, 190, 0.16);
  }
  aside {
    background: var(--panel-bg);
    border-left: 1px solid var(--panel-border);
    display: flex;
    flex-direction: column;
    height: 100%;
    overflow: hidden;
  }
  .tabs {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    border-bottom: 1px solid var(--panel-border);
    background: #0c1319;
  }
  .tab {
    border: 0;
    background: transparent;
    color: var(--muted);
    padding: 12px 6px;
    font: 700 12.5px system-ui, sans-serif;
    cursor: pointer;
    border-bottom: 2px solid transparent;
    transition: all 0.14s ease;
  }
  .tab.active {
    color: #fff;
    border-bottom-color: var(--accent);
    background: #141f29;
  }
  .tabBody {
    flex: 1;
    overflow-y: auto;
    padding: 14px 16px 20px;
  }
  .pane { display: none; }
  .pane.active { display: block; }
  .card {
    background: var(--panel-card);
    border: 1px solid var(--panel-border);
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 12px;
  }
  .card h3 {
    margin: 0 0 10px;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #93c5fd;
  }
  .seg {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    margin-bottom: 8px;
  }
  .btn {
    border: 1px solid #2e4150;
    background: #202f3b;
    color: #e6f0f5;
    padding: 7px 8px;
    border-radius: 7px;
    font: 600 12px/1.25 system-ui, sans-serif;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .btn:hover { border-color: var(--accent); color: #fff; }
  .btn.active, .btn.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #08241d;
    font-weight: 700;
  }
  .btn.danger { background: #3b1e24; border-color: #7f2938; color: #fecdd3; }
  .btn.danger:hover { background: #991b1b; border-color: #ef4444; color: #fff; }
  .btnRow { display: flex; flex-wrap: wrap; gap: 6px; }
  .btnRow .btn { flex: 1 1 auto; }
  .srow {
    display: grid;
    grid-template-columns: 106px 1fr 68px;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }
  .srow:last-child { margin-bottom: 0; }
  .srow label {
    font-size: 12px;
    color: #cfe0ea;
    cursor: pointer;
    user-select: none;
  }
  .srow label b {
    font-family: ui-monospace, monospace;
    font-size: 11px;
    color: var(--muted);
    margin-right: 4px;
  }
  .srow input[type=range] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
    margin: 0;
  }
  .srow output, .srow input[type=number] {
    font: 600 12px ui-monospace, monospace;
    color: #a7f3d0;
    text-align: right;
  }
  .srow input[type=number] {
    background: #0e151b;
    border: 1px solid #2b3c49;
    border-radius: 6px;
    padding: 3px 5px;
    width: 68px;
    -moz-appearance: textfield;
    appearance: textfield;
  }
  .srow input[type=number]::-webkit-inner-spin-button,
  .srow input[type=number]::-webkit-outer-spin-button {
    -webkit-appearance: none;
    margin: 0;
  }
  .chk {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: #d6e4ec;
    cursor: pointer;
    margin-top: 6px;
  }
  .chk input { accent-color: var(--accent); cursor: pointer; }
  .wpList {
    max-height: 170px;
    overflow-y: auto;
    border: 1px solid #263643;
    border-radius: 7px;
    background: #0e151b;
    padding: 6px;
    margin: 8px 0;
    font-family: ui-monospace, monospace;
    font-size: 11.5px;
  }
  .wpItem {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 4px 6px;
    border-radius: 5px;
    border-bottom: 1px solid #1b2731;
  }
  .wpItem:last-child { border-bottom: 0; }
  .wpItem button {
    border: 0;
    background: #223240;
    color: #cde3ef;
    padding: 2px 6px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 11px;
  }
  .wpItem button:hover { background: var(--accent); color: #08241d; }
  .monoBox {
    font: 600 11.5px/1.45 ui-monospace, monospace;
    background: #0b1116;
    border: 1px solid #253440;
    border-radius: 7px;
    padding: 8px 10px;
    color: #7dd3fc;
    word-break: break-all;
  }
  .smallNote { font-size: 11.5px; color: var(--muted); margin: 6px 0 0; }
  @media (max-width: 900px) {
    body { overflow: auto; }
    main { grid-template-columns: 1fr; grid-template-rows: 58svh auto; height: auto; }
    #studio { min-height: 360px; }
    #kbdHint { display: none; }
  }
</style>
</head>
<body>
<main>
  <section id="studio">
    <header>
      <h1>RK6-3F Serbest Studio</h1>
      <p>6 Eksen + 120° 3-Parmak · Canlı Jacobian IK &amp; 3B Gizmo</p>
    </header>
    <div id="camBar">
      <button class="pill on" data-cam="iso">Perspektif</button>
      <button class="pill" data-cam="top">Üstten</button>
      <button class="pill" data-cam="side">Yan</button>
      <button class="pill" data-cam="grip">Tutucu</button>
      <button class="pill" id="btnDome">Çalışma Alanı</button>
      <button class="pill on" id="btnTrail">İz Çizgisi</button>
      <button class="pill" id="btnTheme">Koyu Stüdyo</button>
    </div>
    <div id="hud">
      <span id="hudTag">SERBEST KONUM</span>
      <span><b>TCP mm</b><span id="hudX">173.3</span>, <span id="hudY">0.0</span>, <span id="hudZ">85.0</span></span>
      <span><b>RPY°</b><span id="hudRPY">0, 180, 0</span></span>
      <span><b>Kavrama</b><span id="hudGrip">4.0°</span></span>
      <span><b>IK</b><span id="hudErr">0.0 mm</span></span>
    </div>
    <div id="kbdHint">WASD/QE: 3B Uçuş · G: Taşı · R: Döndür · H: Gizmo · Space: Kavra/Bırak</div>
  </section>

  <aside>
    <div class="tabs">
      <button class="tab active" data-tab="ik">Serbest &amp; IK</button>
      <button class="tab" data-tab="joints">Eklemler (J1–J7)</button>
      <button class="tab" data-tab="motion">Rota &amp; Demo</button>
    </div>
    <div class="tabBody">
      <!-- TAB 1: FREE IK & GIZMO -->
      <div class="pane active" id="pane-ik">
        <div class="card">
          <h3>Yönelim &amp; Gizmo Modu</h3>
          <div class="seg" id="orientBtns">
            <button class="btn active" data-orient="free_pos">Serbest Konum</button>
            <button class="btn" data-orient="down">Aşağı Dik</button>
            <button class="btn" data-orient="free_6dof">Tam 6-DOF</button>
          </div>
          <div class="seg" id="gizmoBtns">
            <button class="btn active" data-gizmo="translate">Taşı (G)</button>
            <button class="btn" data-gizmo="rotate">Döndür (R)</button>
            <button class="btn" data-gizmo="hide">Gizle (H)</button>
          </div>
          <label class="chk"><input type="checkbox" id="chkTableFloor" checked /> Masa Koruması (Z &ge; 15 mm)</label>
          <label class="chk"><input type="checkbox" id="chkFreeLimits" /> 360° Eklem Limitlerini Serbest Bırak (±180°)</label>
        </div>

        <div class="card">
          <h3>Hedef Konum (mm)</h3>
          <div class="srow">
            <label><b>X</b>İleri / Geri</label>
            <input type="range" id="rngX" min="-280" max="280" step="0.5" value="173.3" />
            <input type="number" id="numX" min="-350" max="350" step="1" value="173.3" />
          </div>
          <div class="srow">
            <label><b>Y</b>Sol / Sağ</label>
            <input type="range" id="rngY" min="-280" max="280" step="0.5" value="0" />
            <input type="number" id="numY" min="-350" max="350" step="1" value="0" />
          </div>
          <div class="srow">
            <label><b>Z</b>Yukarı / Aşağı</label>
            <input type="range" id="rngZ" min="-80" max="420" step="0.5" value="85" />
            <input type="number" id="numZ" min="-150" max="450" step="1" value="85" />
          </div>
        </div>

        <div class="card" id="rpyCard" style="display:none;">
          <h3>Tam 6-DOF Bilek Yönelimi (°)</h3>
          <div class="srow">
            <label><b>Roll</b>Yatış</label>
            <input type="range" id="rngRoll" min="-180" max="180" step="1" value="0" />
            <output id="outRoll">0°</output>
          </div>
          <div class="srow">
            <label><b>Pitch</b>Eğim</label>
            <input type="range" id="rngPitch" min="-180" max="180" step="1" value="180" />
            <output id="outPitch">180°</output>
          </div>
          <div class="srow">
            <label><b>Yaw</b>Yön</label>
            <input type="range" id="rngYaw" min="-180" max="180" step="1" value="0" />
            <output id="outYaw">0°</output>
          </div>
        </div>

        <div class="card">
          <h3>3-Parmak Tutucu &amp; Hızlı Pozlar</h3>
          <div class="srow">
            <label><b>J7</b>3 Parmak</label>
            <input type="range" id="rngGripIK" min="0" max="36" step="0.5" value="4" />
            <output id="outGripIK">4.0°</output>
          </div>
          <div class="btnRow" style="margin-bottom:8px;">
            <button class="btn" id="btnGripClose">Kavra (19.5°)</button>
            <button class="btn" id="btnGripOpen">Aç (2.0°)</button>
            <button class="btn" id="btnResetProps">Objeleri Sıfırla</button>
          </div>
          <div class="btnRow">
            <button class="btn" data-pose="home">Home</button>
            <button class="btn" data-pose="zero">Dik 0°</button>
            <button class="btn" data-pose="pick">Pick Üstü</button>
            <button class="btn" data-pose="place">Place Üstü</button>
          </div>
        </div>
      </div>

      <!-- TAB 2: DIRECT JOINTS -->
      <div class="pane" id="pane-joints">
        <div class="card">
          <h3>Doğrudan Eklem Kontrolü (J1–J7)</h3>
          <div id="jointSliders"></div>
          <p class="smallNote">İpucu: Bir eklem etiketine tıklarsan ilgili eklemi 0°/home değerine çeker.</p>
        </div>
        <div class="card">
          <h3>Hareket Dinamiği</h3>
          <div class="srow">
            <label><b>EMA</b>Yumuşaklık</label>
            <input type="range" id="rngSmooth" min="4" max="32" step="1" value="14" />
            <output id="outSmooth">14</output>
          </div>
          <div class="btnRow" style="margin-top:8px;">
            <button class="btn" id="btnZeroAll">Tüm Eklemler 0°</button>
            <button class="btn" id="btnHomeAll">Home Pozu</button>
          </div>
        </div>
      </div>

      <!-- TAB 3: WAYPOINTS, DEMOS & BRIDGE -->
      <div class="pane" id="pane-motion">
        <div class="card">
          <h3>Hazır Pürüzsüz Demolar</h3>
          <div class="btnRow" style="margin-bottom:8px;">
            <button class="btn primary" id="btnDemoLiss">▶ 3D Lissajous</button>
            <button class="btn" id="btnDemoPick">▶ 3-Obje Pick &amp; Place</button>
          </div>
          <div class="btnRow">
            <button class="btn" id="btnDemoOrbit">▶ 360° Serbest Dans</button>
            <button class="btn danger" id="btnDemoStop">■ Durdur</button>
          </div>
        </div>

        <div class="card">
          <h3>Özel Waypoint Rota Stüdyosu</h3>
          <div class="btnRow">
            <button class="btn" id="btnWpAdd">+ Mevcut Pozu Ekle</button>
            <button class="btn primary" id="btnWpPlay">▶ Quintic Oynat</button>
            <button class="btn" id="btnWpClear">Temizle</button>
          </div>
          <label class="chk"><input type="checkbox" id="chkWpLoop" checked /> Döngüsel Oynat</label>
          <div class="srow" style="margin-top:8px;">
            <label><b>Hız</b>Çarpanı</label>
            <input type="range" id="rngSpeed" min="0.25" max="2.5" step="0.05" value="1.0" />
            <output id="outSpeed">1.00x</output>
          </div>
          <div class="wpList" id="wpList">Henüz nokta eklenmedi. Kolu sürükleyip "+ Mevcut Pozu Ekle"ye bas.</div>
        </div>

        <div class="card">
          <h3>Donanım &amp; İkiz Çıkışı</h3>
          <div class="monoBox" id="serialBox">S,90,118,158,90,174,90,29</div>
          <div class="btnRow" style="margin-top:8px;">
            <button class="btn" id="btnCopySerial">Seri Çerçeveyi Kopyala</button>
            <button class="btn" id="btnClearTrail">İzi Temizle</button>
          </div>
          <label class="chk"><input type="checkbox" id="chkBridgeSync" /> Canlı Köprüye Gönder (http://127.0.0.1:8765)</label>
          <p class="smallNote" id="bridgeStatus">Bağımsız çevrimdışı mod aktif.</p>
        </div>
      </div>
    </div>
  </aside>
</main>

<script>__THREE_BUNDLE__</script>
<script>
const RK6_CFG = __RK6_CFG_JSON__;
const RK6_GLB_B64 = __RK6_GLB_JSON__;

(() => {
  const { THREE, OrbitControls, TransformControls, GLTFLoader, RoomEnvironment } = window.RK6_THREE;
  const DEG2RAD = Math.PI / 180;
  const RAD2DEG = 180 / Math.PI;

  const cadToGl = (x, y, z) => new THREE.Vector3(x, z, -y);
  const glToCad = (v) => [v.x, -v.z, v.y];
  const cadAxisToGl = (a) => new THREE.Vector3(a[0], a[2], -a[1]).normalize();

  function b64ToBuf(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8.buffer;
  }

  // ---------------------------------------------------------------------------
  // Exact 6-DOF Analytical FK, Geometric Jacobian & Damped-LS IK (CAD mm / rad)
  // ---------------------------------------------------------------------------
  function rotMatAxisAngle(axis, rad) {
    const [ax, ay, az] = axis;
    const c = Math.cos(rad), s = Math.sin(rad), t = 1 - c;
    return [
      t * ax * ax + c,      t * ax * ay - s * az, t * ax * az + s * ay,
      t * ax * ay + s * az, t * ay * ay + c,      t * ay * az - s * ax,
      t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c,
    ];
  }

  function mat3Mul(A, B) {
    const C = new Array(9);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        C[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
      }
    }
    return C;
  }

  function mat3MulVec(R, v) {
    return [
      R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
      R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
      R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
    ];
  }

  function computeFK(qRad) {
    let R = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    let p = [0, 0, 0];
    const origins = [];
    const axes = [];
    for (let i = 0; i < 6; i++) {
      const j = RK6_CFG.arm_joints[i];
      const d = mat3MulVec(R, j.xyz_mm);
      p = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
      origins.push(p);
      axes.push(mat3MulVec(R, j.axis));
      R = mat3Mul(R, rotMatAxisAngle(j.axis, qRad[i]));
    }
    const tcpOff = mat3MulVec(R, [0, 0, RK6_CFG.tcp_z_mm]);
    const tcpPos = [p[0] + tcpOff[0], p[1] + tcpOff[1], p[2] + tcpOff[2]];
    return { pos: tcpPos, R, origins, axes };
  }

  function computeJacobian(fk) {
    const J = Array.from({ length: 6 }, () => new Float64Array(6));
    const pT = fk.pos;
    for (let i = 0; i < 6; i++) {
      const z = fk.axes[i];
      const o = fk.origins[i];
      const r = [pT[0] - o[0], pT[1] - o[1], pT[2] - o[2]];
      J[0][i] = z[1] * r[2] - z[2] * r[1];
      J[1][i] = z[2] * r[0] - z[0] * r[2];
      J[2][i] = z[0] * r[1] - z[1] * r[0];
      J[3][i] = z[0];
      J[4][i] = z[1];
      J[5][i] = z[2];
    }
    return J;
  }

  function rotErrorVec(Rcur, Rdes) {
    // R_err = R_des * R_cur^T
    const Rerr = [
      Rdes[0]*Rcur[0] + Rdes[1]*Rcur[1] + Rdes[2]*Rcur[2],
      Rdes[0]*Rcur[3] + Rdes[1]*Rcur[4] + Rdes[2]*Rcur[5],
      Rdes[0]*Rcur[6] + Rdes[1]*Rcur[7] + Rdes[2]*Rcur[8],
      Rdes[3]*Rcur[0] + Rdes[4]*Rcur[1] + Rdes[5]*Rcur[2],
      Rdes[3]*Rcur[3] + Rdes[4]*Rcur[4] + Rdes[5]*Rcur[5],
      Rdes[3]*Rcur[6] + Rdes[4]*Rcur[7] + Rdes[5]*Rcur[8],
      Rdes[6]*Rcur[0] + Rdes[7]*Rcur[1] + Rdes[8]*Rcur[2],
      Rdes[6]*Rcur[3] + Rdes[7]*Rcur[4] + Rdes[8]*Rcur[5],
      Rdes[6]*Rcur[6] + Rdes[7]*Rcur[7] + Rdes[8]*Rcur[8],
    ];
    const skew = [0.5 * (Rerr[7] - Rerr[5]), 0.5 * (Rerr[2] - Rerr[6]), 0.5 * (Rerr[3] - Rerr[1])];
    const tr = Rerr[0] + Rerr[4] + Rerr[8];
    const cosTh = Math.max(-1, Math.min(1, 0.5 * (tr - 1)));
    const sinTh = Math.hypot(skew[0], skew[1], skew[2]);
    if (sinTh < 1e-8) {
      if (cosTh > 0) return skew;
      const diag = [Rerr[0], Rerr[4], Rerr[8]];
      const idx = diag[0] >= diag[1] && diag[0] >= diag[2] ? 0 : (diag[1] >= diag[2] ? 1 : 2);
      const col = [Rerr[idx], Rerr[3 + idx], Rerr[6 + idx]];
      col[idx] += 1.0;
      const nrm = Math.hypot(col[0], col[1], col[2]) || 1.0;
      return [Math.PI * col[0] / nrm, Math.PI * col[1] / nrm, Math.PI * col[2] / nrm];
    }
    const ang = Math.atan2(sinTh, cosTh) / sinTh;
    return [skew[0] * ang, skew[1] * ang, skew[2] * ang];
  }

  function downwardRotCad(yawRad) {
    const c = Math.cos(yawRad), s = Math.sin(yawRad);
    // Rz(yaw) * Ry(180)
    return [-c, -s, 0, -s, c, 0, 0, 0, -1];
  }

  function cadMat3FromGlQuat(qGl) {
    const m4 = new THREE.Matrix4().makeRotationFromQuaternion(qGl);
    const e = m4.elements; // col-major: e[0..2]=c0, e[4..6]=c1, e[8..10]=c2
    // R_cad = M^T * R_gl * M where M maps cad(x,y,z) -> gl(x,z,-y)
    return [
       e[0], -e[8],  e[4],
      -e[2],  e[10], -e[6],
       e[1], -e[9],  e[5],
    ];
  }

  function glQuatFromCadMat3(Rc) {
    // R_gl = M * R_cad * M^T
    const m4 = new THREE.Matrix4();
    m4.set(
      Rc[0], Rc[2], -Rc[1], 0,
      Rc[6], Rc[8], -Rc[7], 0,
     -Rc[3], -Rc[5], Rc[4], 0,
      0,     0,      0,     1
    );
    return new THREE.Quaternion().setFromRotationMatrix(m4);
  }

  function cadMat3FromRpyDeg(rDeg, pDeg, yDeg) {
    const eu = new THREE.Euler(rDeg * DEG2RAD, pDeg * DEG2RAD, yDeg * DEG2RAD, "ZYX");
    const m4 = new THREE.Matrix4().makeRotationFromEuler(eu);
    const e = m4.elements;
    return [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]];
  }

  function rpyDegFromCadMat3(Rc) {
    const m4 = new THREE.Matrix4();
    m4.set(Rc[0], Rc[1], Rc[2], 0, Rc[3], Rc[4], Rc[5], 0, Rc[6], Rc[7], Rc[8], 0, 0, 0, 0, 1);
    const eu = new THREE.Euler().setFromRotationMatrix(m4, "ZYX");
    return [eu.x * RAD2DEG, eu.y * RAD2DEG, eu.z * RAD2DEG];
  }

  function solveLinear6x6(A, b) {
    const M = A.map((row, r) => [...row, b[r]]);
    for (let col = 0; col < 6; col++) {
      let piv = col;
      for (let r = col + 1; r < 6; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      }
      if (piv !== col) {
        const tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
      }
      const d = M[col][col] || 1e-9;
      for (let r = col + 1; r < 6; r++) {
        const f = M[r][col] / d;
        for (let k = col; k < 7; k++) M[r][k] -= f * M[col][k];
      }
    }
    const x = new Float64Array(6);
    for (let r = 5; r >= 0; r--) {
      let s = M[r][6];
      for (let k = r + 1; k < 6; k++) s -= M[r][k] * x[k];
      x[r] = s / (M[r][r] || 1e-9);
    }
    return x;
  }

  function clampJointsDeg(degArr, freeLimits) {
    return degArr.map((v, i) => {
      const lim = freeLimits ? [-180, 180] : RK6_CFG.arm_joints[i].limit_deg;
      return Math.max(lim[0], Math.min(lim[1], v));
    });
  }

  function solveIK(targetPosMm, targetRotCad, orientMode, qSeedDeg, freeLimits, maxIters = 42) {
    const q = qSeedDeg.map((v) => v * DEG2RAD);
    const homeRad = RK6_CFG.home_arm_deg.map((v) => v * DEG2RAD);
    const wPos = 1.0 / 250.0; // normalize mm to ~meter scale
    const wRot = orientMode === "free_pos" ? 0.0 : 0.85;
    const damp = orientMode === "free_pos" ? 0.035 : 0.025;

    for (let it = 0; it < maxIters; it++) {
      const fk = computeFK(q);
      const ep = [
        targetPosMm[0] - fk.pos[0],
        targetPosMm[1] - fk.pos[1],
        targetPosMm[2] - fk.pos[2],
      ];
      let er = [0, 0, 0];
      if (orientMode !== "free_pos" && targetRotCad) {
        er = rotErrorVec(fk.R, targetRotCad);
      }
      const posErr = Math.hypot(ep[0], ep[1], ep[2]);
      const rotErr = Math.hypot(er[0], er[1], er[2]);
      if (posErr < 0.25 && (orientMode === "free_pos" || rotErr < 0.008)) break;

      const J = computeJacobian(fk);
      const err6 = [ep[0] * wPos, ep[1] * wPos, ep[2] * wPos, er[0] * wRot, er[1] * wRot, er[2] * wRot];
      const Jw = J.map((row, r) => {
        const w = r < 3 ? wPos : wRot;
        return row.map((v) => v * w);
      });

      const A = Array.from({ length: 6 }, () => new Float64Array(6));
      const b = new Float64Array(6);
      for (let i = 0; i < 6; i++) {
        for (let k = 0; k < 6; k++) b[i] += Jw[k][i] * err6[k];
        if (orientMode === "free_pos") b[i] += 0.015 * (homeRad[i] - q[i]);
        for (let j = 0; j < 6; j++) {
          let s = i === j ? damp * damp : 0.0;
          for (let k = 0; k < 6; k++) s += Jw[k][i] * Jw[k][j];
          A[i][j] = s;
        }
      }
      const dq = solveLinear6x6(A, b);
      let mx = 0;
      for (let i = 0; i < 6; i++) mx = Math.max(mx, Math.abs(dq[i]));
      const scale = mx > 0.22 ? 0.22 / mx : 1.0;
      for (let i = 0; i < 6; i++) {
        const lim = freeLimits ? [-Math.PI, Math.PI] : RK6_CFG.arm_joints[i].limit_deg.map((d) => d * DEG2RAD);
        q[i] = Math.max(lim[0], Math.min(lim[1], q[i] + dq[i] * scale));
      }
    }
    const fkFin = computeFK(q);
    const finErr = Math.hypot(targetPosMm[0] - fkFin.pos[0], targetPosMm[1] - fkFin.pos[1], targetPosMm[2] - fkFin.pos[2]);
    return { deg: q.map((v) => v * RAD2DEG), errMm: finErr, fk: fkFin };
  }

  // ---------------------------------------------------------------------------
  // Built-in Self-Test (exact JS <-> Python FK parity)
  // ---------------------------------------------------------------------------
  (function runFkParitySelfTest() {
    const refs = [
      { q: RK6_CFG.home_arm_deg, exp: [173.332, 0.0, 84.996] },
      { q: [0, 0, 0, 0, 0, 0], exp: [0.0, 0.0, 415.0] },
      { q: [-26, 34, 62, 15, 80, -25], exp: [181.401, -62.385, 82.09] },
    ];
    let maxErr = 0;
    for (const tc of refs) {
      const fk = computeFK(tc.q.map((d) => d * DEG2RAD));
      const err = Math.hypot(fk.pos[0] - tc.exp[0], fk.pos[1] - tc.exp[1], fk.pos[2] - tc.exp[2]);
      maxErr = Math.max(maxErr, err);
    }
    document.body.dataset.fkParity = maxErr.toFixed(4);
  })();

  // ---------------------------------------------------------------------------
  // Three.js Scene, Lighting, PMREM, Camera & Workbench
  // ---------------------------------------------------------------------------
  const studio = document.getElementById("studio");
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setClearColor(0x000000, 0);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(studio.clientWidth, studio.clientHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.98;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  studio.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const camera = new THREE.PerspectiveCamera(42, studio.clientWidth / studio.clientHeight, 2, 6000);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.08;
  orbit.minDistance = 90;
  orbit.maxDistance = 1600;

  const hemi = new THREE.HemisphereLight(0xf6fbff, 0x3b4956, 0.65);
  scene.add(hemi);
  const keyLight = new THREE.DirectionalLight(0xfff9f0, 1.4);
  keyLight.position.set(420, 620, 480);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 100;
  keyLight.shadow.camera.far = 1600;
  const sc = 420;
  keyLight.shadow.camera.left = -sc;
  keyLight.shadow.camera.right = sc;
  keyLight.shadow.camera.top = sc;
  keyLight.shadow.camera.bottom = -sc;
  keyLight.shadow.bias = -0.0005;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xbbe1ff, 0.55);
  fillLight.position.set(-450, 320, -360);
  scene.add(fillLight);

  // Workbench Table & Pads
  const wbSize = RK6_CFG.workbench_size_mm;
  const wbCtr = RK6_CFG.workbench_center_mm;
  const wbMesh = new THREE.Mesh(
    new THREE.BoxGeometry(wbSize[0], wbSize[2], wbSize[1]),
    new THREE.MeshStandardMaterial({ color: 0x2b323a, roughness: 0.62, metalness: 0.08 })
  );
  wbMesh.position.copy(cadToGl(wbCtr[0], wbCtr[1], wbCtr[2]));
  wbMesh.receiveShadow = true;
  scene.add(wbMesh);

  const gridHelper = new THREE.GridHelper(wbSize[0], 18, 0x4b5c6b, 0x38444f);
  gridHelper.position.copy(cadToGl(wbCtr[0], wbCtr[1], 0.3));
  scene.add(gridHelper);

  const padGeo = new THREE.BoxGeometry(110, 1.5, 120);
  const pickPad = new THREE.Mesh(padGeo, new THREE.MeshStandardMaterial({ color: 0x1d8a55, roughness: 0.6 }));
  pickPad.position.copy(cadToGl(RK6_CFG.pick_pad_mm[0], RK6_CFG.pick_pad_mm[1], 0.8));
  pickPad.receiveShadow = true;
  scene.add(pickPad);

  const placeTray = new THREE.Mesh(padGeo, new THREE.MeshStandardMaterial({ color: 0x2467c4, roughness: 0.6 }));
  placeTray.position.copy(cadToGl(RK6_CFG.place_tray_mm[0], RK6_CFG.place_tray_mm[1], 0.8));
  placeTray.receiveShadow = true;
  scene.add(placeTray);

  // Workspace Reach Sphere Dome (toggleable)
  const reachDome = new THREE.Mesh(
    new THREE.SphereGeometry(265, 32, 20),
    new THREE.MeshBasicMaterial({ color: 0x10b981, wireframe: true, transparent: true, opacity: 0.14 })
  );
  reachDome.position.copy(cadToGl(0, 0, 88));
  reachDome.visible = false;
  scene.add(reachDome);

  // TCP Trail Line (toggleable)
  const MAX_TRAIL = 240;
  const trailPts = [];
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_TRAIL * 3), 3));
  trailGeo.setDrawRange(0, 0);
  const trailLine = new THREE.Line(
    trailGeo,
    new THREE.LineBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.85 })
  );
  trailLine.frustumCulled = false;
  scene.add(trailLine);

  // IK Target Orb & 3D TransformControls Gizmo
  const ikTarget = new THREE.Object3D();
  const ikOrb = new THREE.Mesh(
    new THREE.SphereGeometry(9.5, 22, 16),
    new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x059669, emissiveIntensity: 0.75, transparent: true, opacity: 0.82 })
  );
  const ikAxisHelper = new THREE.AxesHelper(36);
  ikAxisHelper.visible = false;
  ikTarget.add(ikOrb);
  ikTarget.add(ikAxisHelper);
  scene.add(ikTarget);

  const tctrl = new TransformControls(camera, renderer.domElement);
  tctrl.setSize(0.65);
  tctrl.attach(ikTarget);
  scene.add(tctrl.getHelper ? tctrl.getHelper() : tctrl);

  // ---------------------------------------------------------------------------
  // Load All RK6-3F v2 GLB Meshes + Props & Assemble Exact Kinematic Hierarchy
  // ---------------------------------------------------------------------------
  const loader = new GLTFLoader();
  const glbCache = {};
  const jointPivots = {};
  const fingerPivots = [];
  const camHubPivot = new THREE.Object3D();
  const tcpNode = new THREE.Object3D();
  const propsState = []; // { name, cfg, obj, vel, held, holdLocalPos, holdLocalQuat }

  const state = {
    qCurDeg: RK6_CFG.home_arm_deg.slice(),
    qTgtDeg: RK6_CFG.home_arm_deg.slice(),
    gripCurDeg: RK6_CFG.home_grip_deg,
    gripTgtDeg: RK6_CFG.home_grip_deg,
    controlMode: "free_ik", // "free_ik" | "joints" | "waypoint" | "demo"
    orientMode: "free_pos", // "free_pos" | "down" | "free_6dof"
    gizmoMode: "translate", // "translate" | "rotate" | "hide"
    tableFloor: true,
    freeLimits: false,
    smoothRate: 14.0,
    ikErrMm: 0.0,
    demoName: null,
    demoT: 0.0,
    pickSm: null,
    waypoints: [],
    wpRunning: false,
    wpIndex: 0,
    wpSegT: 0,
    wpSpeed: 1.0,
    bridgeSync: false,
    lastBridgeSendMs: 0,
    keysDown: new Set(),
    lastTrailCad: null,
  };

  function loadAllGlbs() {
    const entries = Object.entries(RK6_GLB_B64);
    return Promise.all(
      entries.map(([key, b64]) =>
        new Promise((resolve, reject) => {
          loader.parse(
            b64ToBuf(b64),
            "",
            (gltf) => {
              gltf.scene.scale.setScalar(1000.0); // meters -> mm
              gltf.scene.traverse((o) => {
                if (o.isMesh) {
                  o.castShadow = true;
                  o.receiveShadow = true;
                }
              });
              glbCache[key] = gltf.scene;
              resolve();
            },
            reject
          );
        })
      )
    );
  }

  function applyRobotTransforms(armDeg, gripDeg) {
    for (let i = 0; i < 6; i++) {
      const j = RK6_CFG.arm_joints[i];
      const piv = jointPivots[j.name];
      if (!piv) continue;
      piv.quaternion.setFromAxisAngle(cadAxisToGl(j.axis), armDeg[i] * DEG2RAD);
    }
    camHubPivot.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.min(90, gripDeg * 2.5) * DEG2RAD);
    for (const fp of fingerPivots) {
      fp.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), gripDeg * DEG2RAD);
    }
  }

  function syncIkTargetToCurrentTcp() {
    const fk = computeFK(state.qTgtDeg.map((d) => d * DEG2RAD));
    ikTarget.position.copy(cadToGl(fk.pos[0], fk.pos[1], fk.pos[2]));
    ikTarget.quaternion.copy(glQuatFromCadMat3(fk.R));
    syncIkInputFields(fk.pos, fk.R);
  }

  // ---------------------------------------------------------------------------
  // UI Construction & Synchronization
  // ---------------------------------------------------------------------------
  const jointSliderEls = [];
  function buildJointSliders() {
    const host = document.getElementById("jointSliders");
    const labels = [
      "Taban Dönüş",
      "Omuz Eğim",
      "Dirsek Eğim",
      "Ön Kol Roll",
      "Bilek Eğim",
      "Bilek Roll",
    ];
    RK6_CFG.arm_joints.forEach((j, idx) => {
      const row = document.createElement("div");
      row.className = "srow";
      row.innerHTML = `<label title="Sıfırla"><b>J${idx + 1}</b>${labels[idx]}</label>` +
        `<input type="range" id="jsl_${idx}" min="${j.limit_deg[0]}" max="${j.limit_deg[1]}" step="0.5" value="${RK6_CFG.home_arm_deg[idx]}" />` +
        `<output id="jout_${idx}">${RK6_CFG.home_arm_deg[idx].toFixed(1)}°</output>`;
      host.appendChild(row);
      const rng = row.querySelector("input");
      const out = row.querySelector("output");
      jointSliderEls.push({ rng, out });
      rng.addEventListener("input", () => {
        stopMotionPrograms();
        state.controlMode = "joints";
        state.qTgtDeg[idx] = parseFloat(rng.value);
        syncIkTargetToCurrentTcp();
      });
      row.querySelector("label").addEventListener("click", () => {
        stopMotionPrograms();
        state.controlMode = "joints";
        state.qTgtDeg[idx] = RK6_CFG.home_arm_deg[idx];
        syncIkTargetToCurrentTcp();
      });
    });

    const grow = document.createElement("div");
    grow.className = "srow";
    grow.innerHTML = `<label title="Home tutucu"><b>J7</b>3 Parmak</label>` +
      `<input type="range" id="jsl_grip" min="0" max="${RK6_CFG.finger_max_deg}" step="0.5" value="${RK6_CFG.home_grip_deg}" />` +
      `<output id="jout_grip">${RK6_CFG.home_grip_deg.toFixed(1)}°</output>`;
    host.appendChild(grow);
    const grng = grow.querySelector("input");
    const gout = grow.querySelector("output");
    jointSliderEls.push({ rng: grng, out: gout });
    grng.addEventListener("input", () => {
      state.gripTgtDeg = parseFloat(grng.value);
      document.getElementById("rngGripIK").value = grng.value;
      document.getElementById("outGripIK").textContent = parseFloat(grng.value).toFixed(1) + "°";
    });
  }

  function syncJointSlidersFromState() {
    for (let i = 0; i < 6; i++) {
      const { rng, out } = jointSliderEls[i];
      const lim = state.freeLimits ? [-180, 180] : RK6_CFG.arm_joints[i].limit_deg;
      if (parseFloat(rng.min) !== lim[0]) { rng.min = lim[0]; rng.max = lim[1]; }
      rng.value = state.qCurDeg[i];
      out.textContent = state.qCurDeg[i].toFixed(1) + "°";
    }
    const gEl = jointSliderEls[6];
    gEl.rng.value = state.gripCurDeg;
    gEl.out.textContent = state.gripCurDeg.toFixed(1) + "°";
    document.getElementById("rngGripIK").value = state.gripCurDeg;
    document.getElementById("outGripIK").textContent = state.gripCurDeg.toFixed(1) + "°";
  }

  function syncIkInputFields(posMm, Rmat) {
    document.getElementById("rngX").value = posMm[0];
    document.getElementById("numX").value = posMm[0].toFixed(1);
    document.getElementById("rngY").value = posMm[1];
    document.getElementById("numY").value = posMm[1].toFixed(1);
    document.getElementById("rngZ").value = posMm[2];
    document.getElementById("numZ").value = posMm[2].toFixed(1);
    if (Rmat) {
      const rpy = rpyDegFromCadMat3(Rmat);
      document.getElementById("rngRoll").value = rpy[0];
      document.getElementById("outRoll").textContent = Math.round(rpy[0]) + "°";
      document.getElementById("rngPitch").value = rpy[1];
      document.getElementById("outPitch").textContent = Math.round(rpy[1]) + "°";
      document.getElementById("rngYaw").value = rpy[2];
      document.getElementById("outYaw").textContent = Math.round(rpy[2]) + "°";
    }
  }

  function triggerIkFromOrb(skipSyncInputs = false) {
    const cadPos = glToCad(ikTarget.position);
    if (state.tableFloor && cadPos[2] < 15.0) {
      cadPos[2] = 15.0;
      ikTarget.position.copy(cadToGl(cadPos[0], cadPos[1], cadPos[2]));
    }
    let Rdes = null;
    if (state.orientMode === "down") {
      const yaw = Math.abs(cadPos[0]) + Math.abs(cadPos[1]) > 1.0 ? Math.atan2(cadPos[1], cadPos[0]) : state.qTgtDeg[0] * DEG2RAD;
      Rdes = downwardRotCad(yaw);
    } else if (state.orientMode === "free_6dof") {
      Rdes = cadMat3FromGlQuat(ikTarget.quaternion);
    }
    const sol = solveIK(cadPos, Rdes, state.orientMode, state.qTgtDeg, state.freeLimits, 42);
    state.qTgtDeg = sol.deg;
    state.ikErrMm = sol.errMm;
    if (!skipSyncInputs) syncIkInputFields(cadPos, Rdes || sol.fk.R);
  }

  function setOrientMode(m) {
    state.orientMode = m;
    document.querySelectorAll("#orientBtns button").forEach((b) => b.classList.toggle("active", b.dataset.orient === m));
    document.getElementById("rpyCard").style.display = m === "free_6dof" ? "block" : "none";
    ikAxisHelper.visible = m === "free_6dof";
    if (m !== "free_6dof" && state.gizmoMode === "rotate") setGizmoMode("translate");
    if (state.controlMode === "free_ik") triggerIkFromOrb();
  }

  function setGizmoMode(m) {
    state.gizmoMode = m;
    document.querySelectorAll("#gizmoBtns button").forEach((b) => b.classList.toggle("active", b.dataset.gizmo === m));
    if (m === "hide") {
      tctrl.enabled = false;
      tctrl.visible = false;
      if (tctrl.getHelper) tctrl.getHelper().visible = false;
      ikOrb.visible = false;
    } else {
      tctrl.enabled = true;
      tctrl.visible = true;
      if (tctrl.getHelper) tctrl.getHelper().visible = true;
      ikOrb.visible = true;
      tctrl.setMode(m);
      if (m === "rotate" && state.orientMode !== "free_6dof") setOrientMode("free_6dof");
    }
  }

  function setCameraPreset(preset) {
    document.querySelectorAll("#camBar [data-cam]").forEach((b) => b.classList.toggle("on", b.dataset.cam === preset));
    if (preset === "iso") {
      camera.position.set(490, 320, 410);
      orbit.target.set(125, 115, 0);
    } else if (preset === "top") {
      camera.position.set(145, 580, 1);
      orbit.target.set(145, 30, 0);
    } else if (preset === "side") {
      camera.position.set(130, 170, 560);
      orbit.target.set(130, 120, 0);
    } else if (preset === "grip") {
      const wp = new THREE.Vector3();
      tcpNode.getWorldPosition(wp);
      orbit.target.copy(wp);
      camera.position.copy(wp).add(new THREE.Vector3(165, 115, 175));
    }
    orbit.update();
  }

  // ---------------------------------------------------------------------------
  // Built-in Smooth Demos & Custom Quintic Waypoint Player
  // ---------------------------------------------------------------------------
  function quinticS(u) {
    const t = Math.max(0, Math.min(1, u));
    return t * t * t * (10 + t * (-15 + 6 * t));
  }

  function buildPickDemoQueue() {
    const segs = [];
    const pushSeg = (name, xyzA, xyzB, gA, gB, dur) => segs.push({ name, xyzA, xyzB, gA, gB, dur });
    const homeFk = computeFK(RK6_CFG.home_arm_deg.map((d) => d * DEG2RAD)).pos;
    for (const p of RK6_CFG.props) {
      const [px, py, pz] = p.pick_pos_m.map((v) => v * 1000);
      const [gx, gy, gz] = p.place_pos_m.map((v) => v * 1000);
      const graspZ = Math.max(16.0, pz + 1.5);
      const appZ = graspZ + 72.0;
      const carryZ = graspZ + 85.0;
      const gClose = p.size_mm[0] <= 32.5 ? 19.5 : (p.size_mm[0] <= 34.5 ? 18.2 : 17.0);
      const gOpen = 2.0;
      const startP = segs.length === 0 ? homeFk : segs[segs.length - 1].xyzB;
      pushSeg("APPROACH:" + p.name, startP, [px, py, appZ], gOpen, gOpen, 1.0);
      pushSeg("DESCEND:" + p.name, [px, py, appZ], [px, py, graspZ], gOpen, gOpen, 0.75);
      pushSeg("GRASP:" + p.name, [px, py, graspZ], [px, py, graspZ], gOpen, gClose, 0.70);
      pushSeg("LIFT:" + p.name, [px, py, graspZ], [px, py, carryZ], gClose, gClose, 0.75);
      pushSeg("CARRY:" + p.name, [px, py, carryZ], [gx, gy, carryZ], gClose, gClose, 1.25);
      pushSeg("PLACE:" + p.name, [gx, gy, carryZ], [gx, gy, graspZ + 2], gClose, gClose, 0.75);
      pushSeg("RELEASE:" + p.name, [gx, gy, graspZ + 2], [gx, gy, graspZ + 2], gClose, gOpen, 0.55);
      pushSeg("RETRACT:" + p.name, [gx, gy, graspZ + 2], [gx, gy, appZ], gOpen, gOpen, 0.65);
    }
    pushSeg("HOME", segs[segs.length - 1].xyzB, homeFk, 2.0, 4.0, 0.9);
    return segs;
  }

  function resetWorkbenchProps() {
    for (const pr of propsState) {
      pr.held = false;
      pr.vel.set(0, 0, 0);
      const [px, py, pz] = pr.cfg.pick_pos_m.map((v) => v * 1000);
      pr.obj.position.copy(cadToGl(px, py, pz));
      pr.obj.quaternion.set(0, 0, 0, 1);
    }
  }

  function stopMotionPrograms() {
    state.demoName = null;
    state.wpRunning = false;
    state.pickSm = null;
  }

  function renderWpList() {
    const box = document.getElementById("wpList");
    if (state.waypoints.length === 0) {
      box.textContent = 'Henüz nokta eklenmedi. Kolu sürükleyip "+ Mevcut Pozu Ekle"ye bas.';
      return;
    }
    box.innerHTML = "";
    state.waypoints.forEach((wp, i) => {
      const el = document.createElement("div");
      el.className = "wpItem";
      el.innerHTML = `<span>#${i + 1} [${wp.xyz.map((v) => Math.round(v)).join(", ")}] g=${wp.grip.toFixed(0)}°</span>` +
        `<span><button data-jump="${i}">Git</button> <button data-del="${i}">Sil</button></span>`;
      box.appendChild(el);
    });
    box.querySelectorAll("[data-jump]").forEach((b) => {
      b.onclick = () => {
        stopMotionPrograms();
        const wp = state.waypoints[parseInt(b.dataset.jump, 10)];
        state.controlMode = "joints";
        state.qTgtDeg = wp.q.slice();
        state.gripTgtDeg = wp.grip;
        syncIkTargetToCurrentTcp();
      };
    });
    box.querySelectorAll("[data-del]").forEach((b) => {
      b.onclick = () => {
        state.waypoints.splice(parseInt(b.dataset.del, 10), 1);
        renderWpList();
      };
    });
  }

  // ---------------------------------------------------------------------------
  // Wire All UI Events & Keyboard 3D Flight
  // ---------------------------------------------------------------------------
  function wireUiEvents() {
    document.querySelectorAll(".tab").forEach((t) => {
      t.onclick = () => {
        document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
        document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === "pane-" + t.dataset.tab));
      };
    });
    document.querySelectorAll("#camBar [data-cam]").forEach((b) => (b.onclick = () => setCameraPreset(b.dataset.cam)));
    document.getElementById("btnDome").onclick = (e) => {
      reachDome.visible = !reachDome.visible;
      e.target.classList.toggle("on", reachDome.visible);
    };
    document.getElementById("btnTrail").onclick = (e) => {
      trailLine.visible = !trailLine.visible;
      e.target.classList.toggle("on", trailLine.visible);
    };
    document.getElementById("btnTheme").onclick = (e) => {
      const dark = document.body.classList.toggle("dark-studio");
      e.target.classList.toggle("on", dark);
    };

    document.querySelectorAll("#orientBtns button").forEach((b) => (b.onclick = () => setOrientMode(b.dataset.orient)));
    document.querySelectorAll("#gizmoBtns button").forEach((b) => (b.onclick = () => setGizmoMode(b.dataset.gizmo)));

    document.getElementById("chkTableFloor").onchange = (e) => (state.tableFloor = e.target.checked);
    document.getElementById("chkFreeLimits").onchange = (e) => {
      state.freeLimits = e.target.checked;
      syncJointSlidersFromState();
    };

    const readXyzInputs = (fromRange) => {
      stopMotionPrograms();
      state.controlMode = "free_ik";
      const x = parseFloat(document.getElementById(fromRange ? "rngX" : "numX").value) || 0;
      const y = parseFloat(document.getElementById(fromRange ? "rngY" : "numY").value) || 0;
      const z = parseFloat(document.getElementById(fromRange ? "rngZ" : "numZ").value) || 0;
      ikTarget.position.copy(cadToGl(x, y, z));
      triggerIkFromOrb(true);
      if (fromRange) {
        document.getElementById("numX").value = x.toFixed(1);
        document.getElementById("numY").value = y.toFixed(1);
        document.getElementById("numZ").value = z.toFixed(1);
      } else {
        document.getElementById("rngX").value = x;
        document.getElementById("rngY").value = y;
        document.getElementById("rngZ").value = z;
      }
    };
    ["rngX", "rngY", "rngZ"].forEach((id) => (document.getElementById(id).oninput = () => readXyzInputs(true)));
    ["numX", "numY", "numZ"].forEach((id) => (document.getElementById(id).onchange = () => readXyzInputs(false)));

    const readRpyInputs = () => {
      stopMotionPrograms();
      state.controlMode = "free_ik";
      if (state.orientMode !== "free_6dof") setOrientMode("free_6dof");
      const r = parseFloat(document.getElementById("rngRoll").value);
      const p = parseFloat(document.getElementById("rngPitch").value);
      const y = parseFloat(document.getElementById("rngYaw").value);
      document.getElementById("outRoll").textContent = r + "°";
      document.getElementById("outPitch").textContent = p + "°";
      document.getElementById("outYaw").textContent = y + "°";
      ikTarget.quaternion.copy(glQuatFromCadMat3(cadMat3FromRpyDeg(r, p, y)));
      triggerIkFromOrb(true);
    };
    ["rngRoll", "rngPitch", "rngYaw"].forEach((id) => (document.getElementById(id).oninput = readRpyInputs));

    document.getElementById("rngGripIK").oninput = (e) => {
      state.gripTgtDeg = parseFloat(e.target.value);
      document.getElementById("outGripIK").textContent = state.gripTgtDeg.toFixed(1) + "°";
    };
    document.getElementById("btnGripClose").onclick = () => (state.gripTgtDeg = 19.5);
    document.getElementById("btnGripOpen").onclick = () => (state.gripTgtDeg = 2.0);
    document.getElementById("btnResetProps").onclick = resetWorkbenchProps;

    document.querySelectorAll("[data-pose]").forEach((b) => {
      b.onclick = () => {
        stopMotionPrograms();
        const k = b.dataset.pose;
        if (k === "home") {
          state.controlMode = "joints";
          state.qTgtDeg = RK6_CFG.home_arm_deg.slice();
          state.gripTgtDeg = RK6_CFG.home_grip_deg;
          syncIkTargetToCurrentTcp();
        } else if (k === "zero") {
          state.controlMode = "joints";
          state.qTgtDeg = [0, 0, 0, 0, 0, 0];
          state.gripTgtDeg = 4.0;
          syncIkTargetToCurrentTcp();
        } else if (k === "pick") {
          state.controlMode = "free_ik";
          setOrientMode("down");
          ikTarget.position.copy(cadToGl(175, -85, 55));
          triggerIkFromOrb();
        } else if (k === "place") {
          state.controlMode = "free_ik";
          setOrientMode("down");
          ikTarget.position.copy(cadToGl(175, 85, 55));
          triggerIkFromOrb();
        }
      };
    });

    document.getElementById("rngSmooth").oninput = (e) => {
      state.smoothRate = parseFloat(e.target.value);
      document.getElementById("outSmooth").textContent = state.smoothRate.toFixed(0);
    };
    document.getElementById("btnZeroAll").onclick = () => {
      stopMotionPrograms();
      state.controlMode = "joints";
      state.qTgtDeg = [0, 0, 0, 0, 0, 0];
      state.gripTgtDeg = 0;
      syncIkTargetToCurrentTcp();
    };
    document.getElementById("btnHomeAll").onclick = () => {
      stopMotionPrograms();
      state.controlMode = "joints";
      state.qTgtDeg = RK6_CFG.home_arm_deg.slice();
      state.gripTgtDeg = RK6_CFG.home_grip_deg;
      syncIkTargetToCurrentTcp();
    };

    document.getElementById("btnDemoLiss").onclick = () => {
      stopMotionPrograms();
      state.controlMode = "demo";
      state.demoName = "lissajous";
      state.demoT = 0;
    };
    document.getElementById("btnDemoPick").onclick = () => {
      stopMotionPrograms();
      resetWorkbenchProps();
      state.controlMode = "demo";
      state.demoName = "pick";
      state.pickSm = { segs: buildPickDemoQueue(), idx: 0, t: 0 };
    };
    document.getElementById("btnDemoOrbit").onclick = () => {
      stopMotionPrograms();
      state.controlMode = "demo";
      state.demoName = "orbit";
      state.demoT = 0;
    };
    document.getElementById("btnDemoStop").onclick = () => {
      stopMotionPrograms();
      state.controlMode = "free_ik";
      syncIkTargetToCurrentTcp();
    };

    document.getElementById("btnWpAdd").onclick = () => {
      const fk = computeFK(state.qCurDeg.map((d) => d * DEG2RAD));
      state.waypoints.push({ q: state.qCurDeg.slice(), grip: state.gripCurDeg, xyz: fk.pos.slice() });
      renderWpList();
    };
    document.getElementById("btnWpPlay").onclick = () => {
      if (state.waypoints.length < 2) return;
      stopMotionPrograms();
      state.controlMode = "waypoint";
      state.wpRunning = true;
      state.wpIndex = 0;
      state.wpSegT = 0;
    };
    document.getElementById("btnWpClear").onclick = () => {
      state.waypoints = [];
      state.wpRunning = false;
      renderWpList();
    };
    document.getElementById("rngSpeed").oninput = (e) => {
      state.wpSpeed = parseFloat(e.target.value);
      document.getElementById("outSpeed").textContent = state.wpSpeed.toFixed(2) + "x";
    };
    document.getElementById("btnClearTrail").onclick = () => {
      trailPts.length = 0;
      trailGeo.setDrawRange(0, 0);
    };
    document.getElementById("btnCopySerial").onclick = () => {
      navigator.clipboard?.writeText(document.getElementById("serialBox").textContent);
    };
    document.getElementById("chkBridgeSync").onchange = (e) => {
      state.bridgeSync = e.target.checked;
      document.getElementById("bridgeStatus").textContent = state.bridgeSync
        ? "Web UI köprüsüne gönderiliyor (127.0.0.1:8765)..."
        : "Bağımsız çevrimdışı mod aktif.";
    };

    tctrl.addEventListener("dragging-changed", (ev) => (orbit.enabled = !ev.value));
    tctrl.addEventListener("objectChange", () => {
      stopMotionPrograms();
      state.controlMode = "free_ik";
      triggerIkFromOrb();
    });

    window.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      const k = ev.key.toLowerCase();
      if (k === "g") setGizmoMode("translate");
      else if (k === "r") setGizmoMode("rotate");
      else if (k === "h") setGizmoMode(state.gizmoMode === "hide" ? "translate" : "hide");
      else if (k === " ") {
        ev.preventDefault();
        state.gripTgtDeg = state.gripTgtDeg > 10 ? 2.0 : 19.5;
      } else if ("wasdqe".includes(k)) {
        state.keysDown.add(k);
      }
    });
    window.addEventListener("keyup", (ev) => state.keysDown.delete(ev.key.toLowerCase()));
  }

  // ---------------------------------------------------------------------------
  // Physics Props Step + 60 Hz Render Loop
  // ---------------------------------------------------------------------------
  function stepPropPhysics(dt) {
    applyRobotTransforms(state.qCurDeg, state.gripCurDeg);
    scene.updateMatrixWorld(true);
    const tcpWorld = new THREE.Vector3();
    const tcpQuat = new THREE.Quaternion();
    tcpNode.getWorldPosition(tcpWorld);
    tcpNode.getWorldQuaternion(tcpQuat);

    const anyHeld = propsState.some((p) => p.held);
    for (const pr of propsState) {
      if (pr.held) {
        if (state.gripCurDeg < 13.0) {
          pr.held = false;
          pr.vel.set(0, 0, 0);
        } else {
          const wPos = pr.holdLocalPos.clone().applyQuaternion(tcpQuat).add(tcpWorld);
          pr.obj.position.copy(wPos);
          pr.obj.quaternion.copy(tcpQuat).multiply(pr.holdLocalQuat);
        }
      } else {
        if (!anyHeld && state.gripCurDeg >= 15.5) {
          const d = pr.obj.position.distanceTo(tcpWorld);
          if (d < 28.0) {
            pr.held = true;
            const invTcpQ = tcpQuat.clone().invert();
            pr.holdLocalPos.copy(pr.obj.position).sub(tcpWorld).applyQuaternion(invTcpQ);
            pr.holdLocalQuat.copy(invTcpQ).multiply(pr.obj.quaternion);
            continue;
          }
        }
        const zFloorMm = pr.cfg.size_mm[2] * 0.5;
        const cadP = glToCad(pr.obj.position);
        if (cadP[2] > zFloorMm + 0.1) {
          pr.vel.y -= 9810.0 * dt;
          pr.obj.position.y += pr.vel.y * dt;
          const minY = zFloorMm;
          if (pr.obj.position.y <= minY) {
            pr.obj.position.y = minY;
            pr.vel.set(0, 0, 0);
          }
        } else {
          pr.obj.position.y = zFloorMm;
          pr.vel.set(0, 0, 0);
        }
      }
    }
  }

  let prevTs = performance.now();
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, Math.max(0.001, (now - prevTs) * 0.001));
    prevTs = now;

    // 1. Keyboard smooth 3D flight (W/A/S/D/Q/E)
    if (state.keysDown.size > 0) {
      stopMotionPrograms();
      state.controlMode = "free_ik";
      const spd = 150.0 * dt; // mm/s
      const cur = glToCad(ikTarget.position);
      if (state.keysDown.has("w")) cur[0] += spd;
      if (state.keysDown.has("s")) cur[0] -= spd;
      if (state.keysDown.has("a")) cur[1] += spd;
      if (state.keysDown.has("d")) cur[1] -= spd;
      if (state.keysDown.has("q")) cur[2] += spd;
      if (state.keysDown.has("e")) cur[2] -= spd;
      ikTarget.position.copy(cadToGl(cur[0], cur[1], cur[2]));
      triggerIkFromOrb();
    }

    // 2. Demo & Waypoint trajectory generation
    if (state.controlMode === "demo" && state.demoName) {
      state.demoT += dt * state.wpSpeed;
      if (state.demoName === "lissajous") {
        const t = state.demoT;
        const tgt = [
          165 + 38 * Math.sin(0.65 * t),
          72 * Math.sin(0.90 * t),
          98 + 38 * Math.sin(0.75 * t),
        ];
        ikTarget.position.copy(cadToGl(tgt[0], tgt[1], tgt[2]));
        const yaw = Math.atan2(tgt[1], tgt[0]);
        const sol = solveIK(tgt, downwardRotCad(yaw), "down", state.qTgtDeg, state.freeLimits, 26);
        state.qTgtDeg = sol.deg;
        state.ikErrMm = sol.errMm;
        state.gripTgtDeg = 4.0;
        syncIkInputFields(tgt, sol.fk.R);
      } else if (state.demoName === "orbit") {
        const t = state.demoT * 0.7;
        const tgt = [155 * Math.cos(t), 155 * Math.sin(t), 155 + 55 * Math.sin(1.4 * t)];
        ikTarget.position.copy(cadToGl(tgt[0], tgt[1], tgt[2]));
        const sol = solveIK(tgt, null, "free_pos", state.qTgtDeg, true, 26);
        state.qTgtDeg = sol.deg;
        state.ikErrMm = sol.errMm;
        state.gripTgtDeg = 12 + 10 * Math.sin(2.0 * t);
        syncIkInputFields(tgt, sol.fk.R);
      } else if (state.demoName === "pick" && state.pickSm) {
        const sm = state.pickSm;
        const seg = sm.segs[sm.idx];
        sm.t += dt * state.wpSpeed;
        const u = quinticS(sm.t / seg.dur);
        const tgt = [
          seg.xyzA[0] + (seg.xyzB[0] - seg.xyzA[0]) * u,
          seg.xyzA[1] + (seg.xyzB[1] - seg.xyzA[1]) * u,
          seg.xyzA[2] + (seg.xyzB[2] - seg.xyzA[2]) * u,
        ];
        state.gripTgtDeg = seg.gA + (seg.gB - seg.gA) * u;
        ikTarget.position.copy(cadToGl(tgt[0], tgt[1], tgt[2]));
        const yaw = Math.abs(tgt[0]) + Math.abs(tgt[1]) > 1.0 ? Math.atan2(tgt[1], tgt[0]) : 0.0;
        const sol = solveIK(tgt, downwardRotCad(yaw), "down", state.qTgtDeg, state.freeLimits, 28);
        state.qTgtDeg = sol.deg;
        state.ikErrMm = sol.errMm;
        syncIkInputFields(tgt, sol.fk.R);
        if (sm.t >= seg.dur) {
          sm.t = 0;
          sm.idx += 1;
          if (sm.idx >= sm.segs.length) {
            sm.idx = 0;
            resetWorkbenchProps();
          }
        }
      }
    } else if (state.controlMode === "waypoint" && state.wpRunning && state.waypoints.length >= 2) {
      const a = state.waypoints[state.wpIndex];
      const nextIdx = (state.wpIndex + 1) % state.waypoints.length;
      const b = state.waypoints[nextIdx];
      state.wpSegT += dt * state.wpSpeed;
      const dur = 1.4;
      const u = quinticS(state.wpSegT / dur);
      state.qTgtDeg = a.q.map((v, i) => v + (b.q[i] - v) * u);
      state.gripTgtDeg = a.grip + (b.grip - a.grip) * u;
      syncIkTargetToCurrentTcp();
      if (state.wpSegT >= dur) {
        state.wpSegT = 0;
        state.wpIndex = nextIdx;
        if (nextIdx === 0 && !document.getElementById("chkWpLoop").checked) state.wpRunning = false;
      }
    }

    // 3. Smooth C1 exponential joint tracking
    const alpha = 1.0 - Math.exp(-state.smoothRate * dt);
    for (let i = 0; i < 6; i++) {
      state.qCurDeg[i] += (state.qTgtDeg[i] - state.qCurDeg[i]) * alpha;
    }
    state.gripCurDeg += (state.gripTgtDeg - state.gripCurDeg) * Math.min(1.0, alpha * 1.15);

    // 4. Apply transforms & sandbox prop grasp/drop physics
    stepPropPhysics(dt);

    // 5. Update TCP Trail, HUD, Sliders & Serial Frame
    const fkCur = computeFK(state.qCurDeg.map((d) => d * DEG2RAD));
    const tcpGl = cadToGl(fkCur.pos[0], fkCur.pos[1], fkCur.pos[2]);
    if (!state.lastTrailCad || Math.hypot(fkCur.pos[0] - state.lastTrailCad[0], fkCur.pos[1] - state.lastTrailCad[1], fkCur.pos[2] - state.lastTrailCad[2]) > 2.5) {
      trailPts.push(tcpGl.x, tcpGl.y, tcpGl.z);
      if (trailPts.length > MAX_TRAIL * 3) trailPts.splice(0, 3);
      const arr = trailGeo.attributes.position.array;
      for (let i = 0; i < trailPts.length; i++) arr[i] = trailPts[i];
      trailGeo.attributes.position.needsUpdate = true;
      trailGeo.setDrawRange(0, trailPts.length / 3);
      state.lastTrailCad = fkCur.pos.slice();
    }

    document.getElementById("hudX").textContent = fkCur.pos[0].toFixed(1);
    document.getElementById("hudY").textContent = fkCur.pos[1].toFixed(1);
    document.getElementById("hudZ").textContent = fkCur.pos[2].toFixed(1);
    const rpyCur = rpyDegFromCadMat3(fkCur.R);
    document.getElementById("hudRPY").textContent = `${Math.round(rpyCur[0])}, ${Math.round(rpyCur[1])}, ${Math.round(rpyCur[2])}`;
    document.getElementById("hudGrip").textContent = state.gripCurDeg.toFixed(1) + "°";
    document.getElementById("hudErr").textContent = state.ikErrMm.toFixed(1) + " mm";
    document.getElementById("hudTag").textContent =
      state.demoName ? ("DEMO · " + state.demoName.toUpperCase()) :
      state.wpRunning ? "ROTA · QUINTIC" :
      state.controlMode === "joints" ? "EKLEM MODU" :
      state.orientMode === "down" ? "IK · AŞAĞI DİK" :
      state.orientMode === "free_6dof" ? "IK · TAM 6-DOF" : "SERBEST KONUM";

    syncJointSlidersFromState();

    // Arduino/ESP32 serial frame matching control/serial_bridge.py
    const offsets = [90, 90, 90, 90, 90, 90];
    const serArm = state.qCurDeg.map((d, i) => Math.max(0, Math.min(180, Math.round(d + offsets[i]))));
    const serGrip = Math.max(0, Math.min(180, Math.round(25 + (state.gripCurDeg / 36) * 100)));
    document.getElementById("serialBox").textContent = `S,${serArm.join(",")},${serGrip}`;

    if (state.bridgeSync && now - state.lastBridgeSendMs > 50) {
      state.lastBridgeSendMs = now;
      fetch("http://127.0.0.1:8765/api/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cmd: "set_joints", arm_deg: state.qCurDeg, grip_deg: state.gripCurDeg }),
      }).then(() => {
        document.getElementById("bridgeStatus").textContent = "Canlı köprüye akış aktif (20 Hz).";
      }).catch(() => {
        document.getElementById("bridgeStatus").textContent = "Köprü yanıt vermiyor (127.0.0.1:8765 kapalı olabilir).";
      });
    }

    orbit.update();
    renderer.render(scene, camera);
  }

  // ---------------------------------------------------------------------------
  // Assemble Scene After GLBs Parse
  // ---------------------------------------------------------------------------
  loadAllGlbs().then(() => {
    const robotRoot = new THREE.Object3D();
    robotRoot.add(glbCache["base_link"]);
    scene.add(robotRoot);

    const linkForJoint = [
      "turntable_link",
      "upper_arm_link",
      "forearm_link",
      "wrist_pitch_link",
      "wrist_roll_link",
      "gripper_palm_link",
    ];
    let parentObj = robotRoot;
    for (let i = 0; i < 6; i++) {
      const j = RK6_CFG.arm_joints[i];
      const piv = new THREE.Object3D();
      piv.position.copy(cadToGl(j.xyz_mm[0], j.xyz_mm[1], j.xyz_mm[2]));
      piv.add(glbCache[linkForJoint[i]]);
      parentObj.add(piv);
      jointPivots[j.name] = piv;
      parentObj = piv;
    }

    // Palm children: Cam Hub + 3 Fingers (120 deg) + TCP dot
    camHubPivot.position.copy(cadToGl(0, 0, RK6_CFG.cam_hub_z_mm));
    camHubPivot.add(glbCache["cam_hub_link"]);
    parentObj.add(camHubPivot);

    for (const azDeg of RK6_CFG.finger_azimuths_deg) {
      const az = azDeg * DEG2RAD;
      const mount = new THREE.Object3D();
      mount.position.copy(cadToGl(RK6_CFG.finger_hinge_r_mm * Math.cos(az), RK6_CFG.finger_hinge_r_mm * Math.sin(az), RK6_CFG.finger_hinge_z_mm));
      mount.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), az);
      const fp = new THREE.Object3D();
      fp.add(glbCache["finger_link"].clone(true));
      mount.add(fp);
      parentObj.add(mount);
      fingerPivots.push(fp);
    }

    tcpNode.position.copy(cadToGl(0, 0, RK6_CFG.tcp_z_mm));
    const tcpDot = new THREE.Mesh(
      new THREE.SphereGeometry(2.8, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    tcpNode.add(tcpDot);
    parentObj.add(tcpNode);

    // 3 Workbench Props
    const propGlbKeys = { cube_red: "p10a_prop_cube", cyl_blue: "p10b_prop_cylinder", puck_yellow: "p10c_prop_puck" };
    for (const cfg of RK6_CFG.props) {
      const obj = glbCache[propGlbKeys[cfg.name]];
      const [px, py, pz] = cfg.pick_pos_m.map((v) => v * 1000);
      obj.position.copy(cadToGl(px, py, pz));
      scene.add(obj);
      propsState.push({
        name: cfg.name,
        cfg,
        obj,
        vel: new THREE.Vector3(),
        held: false,
        holdLocalPos: new THREE.Vector3(),
        holdLocalQuat: new THREE.Quaternion(),
      });
    }

    buildJointSliders();
    wireUiEvents();
    applyRobotTransforms(state.qCurDeg, state.gripCurDeg);
    syncIkTargetToCurrentTcp();
    setCameraPreset("iso");

    new ResizeObserver(() => {
      camera.aspect = studio.clientWidth / studio.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(studio.clientWidth, studio.clientHeight);
    }).observe(studio);

    window.RK6_DEBUG = {
      setJointsDeg: (arm, g = 4) => {
        state.qCurDeg = arm.slice();
        state.qTgtDeg = arm.slice();
        state.gripCurDeg = g;
        state.gripTgtDeg = g;
        applyRobotTransforms(arm, g);
        scene.updateMatrixWorld(true);
      },
      getTcpCadMm: () => {
        const w = new THREE.Vector3();
        tcpNode.getWorldPosition(w);
        return glToCad(w);
      },
      solveIK,
      computeFK,
    };

    document.body.dataset.ready = "true";
    requestAnimationFrame(animate);
  });
})();
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Build standalone offline free-motion HTML studio for RK6-3F")
    p.add_argument("--three-bundle", type=Path, default=DEFAULT_THREE_BUNDLE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    if not args.three_bundle.exists():
        raise FileNotFoundError(f"Three.js bundle not found: {args.three_bundle}")
    three_js = args.three_bundle.read_text(encoding="utf-8")

    glb_b64: dict[str, str] = {}
    for key in GLB_KEYS:
        path = UE5_GLB_DIR / f"{key}.glb"
        if not path.exists():
            raise FileNotFoundError(f"Missing UE5 GLB mesh: {path}")
        glb_b64[key] = base64.b64encode(path.read_bytes()).decode("ascii")

    cfg = {
        "arm_joints": [
            {"name": j["name"], "xyz_mm": list(j["xyz_mm"]), "axis": list(j["axis"]), "limit_deg": list(j["limit_deg"])}
            for j in ARM_JOINTS
        ],
        "cam_hub_z_mm": float(CAM_HUB_JOINT["xyz_mm"][2]),
        "finger_azimuths_deg": list(FINGER_AZIMUTHS_DEG),
        "finger_hinge_r_mm": float(FINGER_HINGE_RADIUS),
        "finger_hinge_z_mm": float(FINGER_HINGE_Z),
        "finger_min_deg": float(FINGER_LIMIT_MIN_DEG),
        "finger_max_deg": float(FINGER_LIMIT_MAX_DEG),
        "home_arm_deg": [float(v) for v in HOME_ARM_DEG],
        "home_grip_deg": float(HOME_GRIP_DEG),
        "tcp_z_mm": float(TCP_Z_IN_PALM),
        "workbench_size_mm": [float(v * 1000.0) for v in WORKBENCH_SIZE_M],
        "workbench_center_mm": [float(v * 1000.0) for v in WORKBENCH_CENTER_M],
        "pick_pad_mm": [float(v * 1000.0) for v in PICK_PAD_POS_M],
        "place_tray_mm": [float(v * 1000.0) for v in PLACE_TRAY_POS_M],
        "props": WORKBENCH_PROPS,
    }

    html = (
        HTML_TEMPLATE.replace("__THREE_BUNDLE__", three_js)
        .replace("__RK6_CFG_JSON__", json.dumps(cfg, separators=(",", ":")))
        .replace("__RK6_GLB_JSON__", json.dumps(glb_b64, separators=(",", ":")))
    )
    args.out.write_text(html, encoding="utf-8")
    print(f"[BUILD HTML] Wrote {args.out} ({args.out.stat().st_size / (1024 * 1024):.2f} MB, meshes={len(glb_b64)})")


if __name__ == "__main__":
    main()
