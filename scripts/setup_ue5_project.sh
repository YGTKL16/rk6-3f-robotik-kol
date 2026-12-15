#!/usr/bin/env bash
set -euo pipefail

export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export __VK_LAYER_NV_optimus=NVIDIA_only

ROOT_DIR="/home/ygtkula/Masaüstü/robotik_kol"
UE5_CMD="/home/ygtkula/UnrealEngine/Engine/Binaries/Linux/UnrealEditor-Cmd"
LOG_FILE="$ROOT_DIR/ue5_project/Saved/Logs/RK6_DigitalTwin.log"
MAP_FILE="$ROOT_DIR/ue5_project/Content/Maps/RK6_Workbench_Twin.umap"

START_TS=$(date +%s)

echo "[UE5] Removing stale .umap and /Content/RK6 assets..."
rm -f "$ROOT_DIR/ue5_project/Content/Maps/"*.umap
rm -rf "$ROOT_DIR/ue5_project/Content/RK6"

echo "[UE5] Building clean scene & running 5-pose FK parity check..."
"$UE5_CMD" \
  "$ROOT_DIR/ue5_project/RK6_DigitalTwin.uproject" \
  -ExecutePythonScript="$ROOT_DIR/ue5_project/Content/Python/setup_rk6_scene.py" \
  -unattended -nop4 -nosplash -NullRHI

if grep -q "LogEditorPythonExecuter: Error" "$LOG_FILE"; then
  echo "[ERROR] Python execution error inside setup_rk6_scene.py! Check $LOG_FILE"
  grep -A 25 "LogPython: Error" "$LOG_FILE" | head -n 40
  exit 1
fi
grep -E "UE5 SETUP|UE5 PARITY|UE5 BOUNDS" "$LOG_FILE" || true

# Verify fresh map file on disk & no _TempBlank
if [[ -f "$ROOT_DIR/ue5_project/Content/Maps/_TempBlank.umap" ]]; then
  echo "[ERROR] Unexpected _TempBlank.umap found!"
  exit 1
fi
if [[ ! -f "$MAP_FILE" ]]; then
  echo "[ERROR] RK6_Workbench_Twin.umap was NOT created!"
  exit 1
fi
MAP_MTIME=$(stat -c %Y "$MAP_FILE")
if (( MAP_MTIME < START_TS )); then
  echo "[ERROR] RK6_Workbench_Twin.umap is stale ($MAP_MTIME < $START_TS)!"
  exit 1
fi

echo "[UE5] Running independent disk-reload verification (verify_rk6_map.py)..."
"$UE5_CMD" \
  "$ROOT_DIR/ue5_project/RK6_DigitalTwin.uproject" \
  -ExecutePythonScript="$ROOT_DIR/ue5_project/Content/Python/verify_rk6_map.py" \
  -unattended -nop4 -nosplash -NullRHI

if grep -q "LogEditorPythonExecuter: Error" "$LOG_FILE"; then
  echo "[ERROR] Python execution error inside verify_rk6_map.py! Check $LOG_FILE"
  grep -A 25 "LogPython: Error" "$LOG_FILE" | head -n 40
  exit 1
fi
grep -E "UE5 DISK VERIFY" "$LOG_FILE" || true
ls -lh "$MAP_FILE"
