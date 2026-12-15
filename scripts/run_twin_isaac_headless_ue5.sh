#!/usr/bin/env bash
set -euo pipefail

export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export __VK_LAYER_NV_optimus=NVIDIA_only
export OMNI_KIT_ACCEPT_EULA=YES

ROOT_DIR="/home/ygtkula/Masaüstü/robotik_kol"
MODE="${1:-policy_reach}"
cd "$ROOT_DIR"

/home/ygtkula/isaacsim/.venv/bin/python isaac_sim/run_digital_twin.py --headless --mode "$MODE" --fps 60 &
ISAAC_PID=$!
/home/ygtkula/isaacsim/.venv/bin/python ui/web_dashboard.py --port 8765 &
WEB_PID=$!
trap 'kill $ISAAC_PID $WEB_PID 2>/dev/null || true' EXIT

echo "[LAUNCH] Isaac Sim Headless Physics (mode=$MODE, 60 Hz) + Web UI (http://127.0.0.1:8765) -> launching UE 5.8.4..."
/home/ygtkula/UnrealEngine/Engine/Binaries/Linux/UnrealEditor \
  "$ROOT_DIR/ue5_project/RK6_DigitalTwin.uproject" \
  /Game/Maps/RK6_Workbench_Twin
