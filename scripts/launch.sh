#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/mnt_data/hf
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
MODE=$1
PRIOR=$2
OUT="$RX_RUN_DIR/results"
mkdir -p "$OUT"
cp "$PRIOR/results/inputs.json" "$OUT/inputs.json"
PY=/mnt_data/inf385t/venv/bin/python
if [ "$MODE" = smoke ]; then
    set -x
    "$PY" scripts/run.py --inputs "$OUT/inputs.json" --out "$OUT" --smoke --batch-size 4
else
    cp "$PRIOR/results/smoke.md" "$PRIOR/results/smoke_stats.json" "$OUT/"
    set -x
    "$PY" scripts/run.py --inputs "$OUT/inputs.json" --out "$OUT" --batch-size 4
    set +x
    # check.py has no data/weight dependencies and can also run on the Mac.
    "$PY" scripts/audit.py --results "$OUT"
    "$PY" scripts/check.py --results "$OUT" --require-outputs
fi
