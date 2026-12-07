#!/usr/bin/env bash
# GRPO launcher. Usage: grpo.sh <venv-dir> <cards> <grpo.py args...>
# One card runs grpo.py directly; more cards run it under torchrun (data parallel).
set -euo pipefail
export HF_HOME=/mnt_data/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
# Variable-length generation batches fragment the caching allocator; expandable segments cap reserved memory.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV=$1 CARDS=$2
shift 2
PY=$VENV/bin/python
set -x
if [ "$CARDS" = 1 ]; then
    "$PY" scripts/grpo.py "$@"
else
    # The pod hostname does not resolve, so rendezvous on loopback at a free port.
    PORT=$("$PY" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
    "$PY" -m torch.distributed.run --nnodes 1 --nproc_per_node "$CARDS" --master_addr 127.0.0.1 \
        --master_port "$PORT" scripts/grpo.py "$@"
fi
