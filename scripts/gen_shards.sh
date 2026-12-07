#!/usr/bin/env bash
# Rank-local checklist generation: one run.py process per visible card.
# Usage: gen_shards.sh <inputs.json> <smoke_stats.json> <first-shard-index> <shard-count> [run.py args...]
# Shard i of this pod gets global index first+i; outputs land in $RX_RUN_DIR/results/shard-<idx>/.
set -euo pipefail
export HF_HOME=/mnt_data/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
INPUTS=$1 SMOKE=$2 FIRST=$3 COUNT=$4
shift 4
PY=/mnt_data/inf385t/venv/bin/python
IFS=, read -ra CARDS <<< "$CUDA_VISIBLE_DEVICES"
pids=()
for i in "${!CARDS[@]}"; do
    idx=$((FIRST + i)); out="$RX_RUN_DIR/results/shard-$(printf %02d $idx)"; mkdir -p "$out"
    CUDA_VISIBLE_DEVICES=${CARDS[$i]} "$PY" scripts/run.py --inputs "$INPUTS" --smoke-stats "$SMOKE" \
        --out "$out" --batch-size 4 --shard-index "$idx" --shard-count "$COUNT" "$@" > "$out/generation.log" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "GEN_SHARDS_DONE rc=$rc first=$FIRST n=${#CARDS[@]} count=$COUNT"
exit $rc
