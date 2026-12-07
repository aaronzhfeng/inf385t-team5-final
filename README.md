# Teaching Metacognition: Does the Model Know Where It Stands?

Code for the INF 385T (Post-Training of LLMs, UT Austin) final report of Team 5: Zhaoxiang Feng, Minchao Huang, Yide Hao.

We post-train `Qwen3.5-4B` (SFT, rejection-sampling fine-tuning, GRPO) to answer a MuSiQue-Full multi-hop question when all supporting paragraphs are present (the complete version), and to ask for the missing fact when one is removed (the missing version).

## Layout

```
scripts/   data, training, GRPO, inference, scoring
  caveats/ request scorers with the xVerify judge, and the 50-item label audit
prompts/   the three task prompts and the audit prompt
inputs/    data manifests, validation ids, few-shot examples, smoke-gate stats
samples/   example test items with model outputs
```

## Setup

Python 3.12, A100 80 GB. `bash scripts/setup.sh` installs torch 2.8.0 (cu128), transformers 5.22.1 and peft 0.21.2. GRPO also needs `trl` 1.18.1 and `datasets`. Model `Qwen/Qwen3.5-4B` at revision `851bf6e8`; data `voidful/MuSiQue` at revision `a7d9f9ad`; `prepare.py` fetches both. The shell launchers assume our cluster layout (`/mnt_data`, `RX_RUN_DIR`): edit those lines, or call the Python scripts directly.

## Reproduce

```sh
python scripts/prepare.py --out out/prep                                        # data and model, sha256 checked
python scripts/build_data.py --source rft --outputs 'GEN/shard-*/b0_outputs.jsonl' --accept B --out data/rft.jsonl
python scripts/build_data.py --source gold --items data/rft.jsonl.items.json --out data/sft.jsonl   # SFT on the same items
bash scripts/train.sh <venv> <cards> --data data/sft.jsonl --out runs/sft_s0 --seed 0         # LoRA r16, 1 epoch, lr 1e-4
bash scripts/grpo.sh <venv> <cards> --adapter runs/sft_s0/adapter --out runs/grpo --max-steps 200
bash scripts/eval_adapter.sh sft_s0 structure runs/sft_s0/adapter                            # test eval and scoring
```

`scripts/score.py` is the strict scorer, and `scripts/position.py` splits recall by last and earlier sub-questions. The xVerify-3B judge prompt is in `scripts/caveats/rewards.py`.

## Known limits

Model outputs, adapters and training files are not included. GRPO has one seed. The exact RFT generation command and the `datasets` version were not recorded.

Data: MuSiQue (CC BY 4.0) with Wikipedia text (CC BY-SA). Model: Apache-2.0.
