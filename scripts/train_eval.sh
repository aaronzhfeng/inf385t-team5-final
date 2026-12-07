#!/usr/bin/env bash
# One sweep row: LoRA training on the visible cards, then a U6 eval per setting on the same cards.
# Usage: train_eval.sh <name> <data.jsonl> <seed> <setting[:scorevar]>[,<setting[:scorevar]>...] [train.py args...]
# Writes $RX_RUN_DIR/results/<name>/ (adapter, train_stats.json) and $RX_RUN_DIR/eval_<setting>/results/pos/.
set -euo pipefail
NAME=$1 DATA=$2 SEED=$3 SETTINGS=$4
shift 4
IFS=, read -ra CARDS <<< "$CUDA_VISIBLE_DEVICES"
bash scripts/train.sh /mnt_data/inf385t/venv-train "${#CARDS[@]}" --data "$DATA" \
    --out "$RX_RUN_DIR/results/$NAME" --seed "$SEED" --gradient-checkpointing "$@"
BASE=$RX_RUN_DIR
for spec in ${SETTINGS//,/ }; do
    setting=${spec%%:*}; scorevar=${spec#*:}; [ "$scorevar" = "$spec" ] && scorevar=
    sub="$BASE/eval_$setting"; mkdir -p "$sub"; cp "$BASE/prov.json" "$sub/"
    RX_RUN_DIR=$sub bash scripts/eval_adapter.sh "$NAME" "$setting" "$BASE/results/$NAME/adapter" $scorevar
done
echo "TRAIN_EVAL_DONE $NAME seed=$SEED settings=$SETTINGS"
