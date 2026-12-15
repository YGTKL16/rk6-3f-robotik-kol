#!/usr/bin/env bash
set -euo pipefail

export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export __VK_LAYER_NV_optimus=NVIDIA_only
export OMNI_KIT_ACCEPT_EULA=YES

ROOT_DIR="/home/ygtkula/Masaüstü/robotik_kol"
cd "$ROOT_DIR"

/home/ygtkula/isaacsim/.venv/bin/python ui/web_dashboard.py --port 8765 &
WEB_PID=$!
trap 'kill $WEB_PID 2>/dev/null || true' EXIT

echo "[LAUNCH] Web Dashboard: http://127.0.0.1:8765"
/home/ygtkula/isaacsim/.venv/bin/python isaac_sim/run_digital_twin.py --mode demo "$@"
