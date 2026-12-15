#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ygtkula/Masaüstü/robotik_kol"
cd "$ROOT_DIR"

echo "=== [1/4] Building CadQuery STEP + STL parts & detailed servos ==="
PYTHONPATH=. /home/ygtkula/.venvs/cadquery/bin/python cad/build_all_cad.py

echo "=== [2/4] Running CAD QA & BOM/Inertia checks ==="
/home/ygtkula/isaacsim/.venv/bin/python tests/test_cad_parts.py

echo "=== [3/4] Generating Visual/Collision/UE5 GLB meshes, URDF & OpenUSD ==="
/home/ygtkula/isaacsim/.venv/bin/python robot/build_robot_assets.py

echo "=== [4/4] Running Kinematics, Pick&Place, UDP & Serial tests ==="
/home/ygtkula/isaacsim/.venv/bin/python tests/test_kinematics.py
/home/ygtkula/isaacsim/.venv/bin/python tests/test_protocol_serial.py

echo "=== ALL BUILD & UNIT VERIFICATION STEPS PASSED ==="
