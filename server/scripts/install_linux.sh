#!/usr/bin/env bash
# ACIGE server install for native Linux and WSL2 Ubuntu.
# Linux PyTorch wheels on PyPI ship with CUDA support (needs a recent NVIDIA driver).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then
  python -m pip install "torch==2.15.0" --index-url "$TORCH_INDEX"
fi
python -m pip install -e ".[dev]"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  echo "nvidia-smi not found: generation will fall back to the CPU (very slow)."
fi

python -m image_engine doctor
cat <<'EOF'

Next steps:
  source .venv/bin/activate
  python -m image_engine models plan sd15       # exact download size and license
  python -m image_engine models download sd15   # start with SD 1.5 (~2.7 GB in fp16)
  python -m image_engine serve                  # prints the address + pairing code for the app
EOF
