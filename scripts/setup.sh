#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt_data/hf
export PIP_CACHE_DIR=/mnt_data/inf385t/pip-cache
python3.12 -m venv /mnt_data/inf385t/venv
PY=/mnt_data/inf385t/venv/bin/python
"$PY" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install transformers==5.22.1 peft==0.21.2
if ! "$PY" -m pip install fla-core==0.6.0; then
    printf 'FLA_INSTALL_FAILED: using the documented PyTorch fallback\n'
fi
"$PY" -m pip check
"$PY" -m pip freeze
"$PY" scripts/prepare.py --out "$RX_RUN_DIR/results"
