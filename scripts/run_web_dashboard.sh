#!/usr/bin/env bash
set -euo pipefail
cd "/home/ygtkula/Masaüstü/robotik_kol"
exec /home/ygtkula/isaacsim/.venv/bin/python ui/web_dashboard.py "$@"
