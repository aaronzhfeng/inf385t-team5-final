#!/usr/bin/env bash
# U6 dev eval of one adapter in one prompt setting, over every visible card, then position scoring.
# Usage: eval_adapter.sh <name> <structure|tree|none> <adapter-dir> [scoring-variant]
# The scoring variant defaults to checklist (structure), tree (tree) or free (none); a 4th argument
# such as ledger overrides it.
# Writes $RX_RUN_DIR/results/{shard-NN/,outputs.jsonl,pos/position.{json,md}}.
set -euo pipefail
NAME=$1 SETTING=$2 ADAPTER=$3
PY=/mnt_data/inf385t/venv/bin/python R=$RX_RUN_DIR/results
IFS=, read -ra CARDS <<< "$CUDA_VISIBLE_DEVICES"; N=${#CARDS[@]}
if [ "$SETTING" = structure ]; then
    bash scripts/gen_shards.sh inputs/dev.json inputs/dev_smoke_stats.json 0 "$N" --adapter "$ADAPTER"
    FILE=b0_outputs.jsonl VARIANT=checklist
elif [ "$SETTING" = tree ]; then
    "$PY" -c 'import json, sys; assert json.load(open(sys.argv[1]))["variant"] == "tree", "smoke stats are not tree"' \
        inputs/dev_smoke_tree_stats.json
    bash scripts/gen_shards.sh inputs/dev.json inputs/dev_smoke_tree_stats.json 0 "$N" --adapter "$ADAPTER" \
        --variant tree
    FILE=tree_outputs.jsonl VARIANT=tree
else
    bash scripts/gen_shards.sh inputs/dev.json inputs/dev_smoke_none_stats.json 0 "$N" --adapter "$ADAPTER" \
        --variant none --max-new-tokens 256
    FILE=none_outputs.jsonl VARIANT=free
fi
VARIANT=${4:-$VARIANT}
cat "$R"/shard-*/"$FILE" > "$R/outputs.jsonl"
test "$(wc -l < "$R/outputs.jsonl")" -eq 4834
"$PY" scripts/position.py --system "$NAME=$R/outputs.jsonl:$VARIANT" --out "$R/pos"
echo "EVAL_DONE $NAME $SETTING $ADAPTER $VARIANT"
