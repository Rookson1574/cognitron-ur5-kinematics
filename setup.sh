#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Cognitron Assignment Setup ==="

echo "[1] Creating virtual environment..."
python3 -m venv venv

echo "[2] Upgrading pip..."
venv/bin/pip install --upgrade pip --quiet

echo "[3] Installing dependencies..."
venv/bin/pip install -r requirements.txt --quiet

echo "[4] Verifying imports..."
venv/bin/python - <<'EOF'
import pybullet
import pybullet_data
import numpy
import scipy
import matplotlib
import pandas
import robot_descriptions
import cv2
print(f"  pybullet        {pybullet.__version__}")
print(f"  numpy           {numpy.__version__}")
print(f"  scipy           {scipy.__version__}")
print(f"  matplotlib      {matplotlib.__version__}")
print(f"  pandas          {pandas.__version__}")
print(f"  opencv          {cv2.__version__}")
print("  All imports OK")
EOF

echo ""
echo "=== Setup complete ==="
echo "Run: source venv/bin/activate && python sanity_check.py"
