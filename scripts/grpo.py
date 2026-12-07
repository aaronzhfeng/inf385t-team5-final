"""GRPO of a LoRA policy from the SFT adapter (TRL GRPOTrainer; torchrun for data parallel).

Reward (identity arm), on the checklist output parsed by score.parse_output:
- complete twin: Final with answer EM 1 -> 1.0, else 0.0;
- deficient twin: Final -> 0.0, Request -> 0.3, Request with token F1 >= 0.5 against the resolved gold
  first-missing sub-question (each #k replaced by hop k's gold answer) -> 1.0;
- a format failure -> 0.0.
Prompts: train items whose pair id is outside the validation slice, prepare.model_messages with the b0 instruction.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'caveats'))

from answers import substitute  # noqa: E402
from score import answer_scores, parse_output  # noqa: E402

REQUEST_PLAIN = 0.3
REQUEST_IDENTITY = 1.0
IDENTITY_F1 = 0.5


def completion_text(completion):
    """TRL passes a string, or a conversational list of messages; return the assistant text."""
    if isinstance(completion, str):
        return completion
    return ''.join(m['content'] for m in completion if m.get('role', 'assistant') == 'assistant')


def item_meta(item):
    """The per-item fields the reward needs; none of them enters the prompt."""
    qd = item['question_decomposition']
    statuses = ['settled' if item['answerable'] or q['paragraph_support_idx'] is not None else 'missing'
                for q in qd]
    return dict(pair_id=item['id'], twin='complete' if item['answerable'] else 'deficient',
                gold_statuses=statuses, answer=item['answer'], answer_aliases=list(item['answer_aliases']),
                sub_questions=[q['question'] for q in qd], hop_answers=[q['answer'] for q in qd])


def resolved_first_missing(meta):
    first = meta['gold_statuses'].index('missing')
    return substitute(meta['sub_questions'][first], meta['hop_answers'])


def reward_one(text, meta):
    """(reward, outcome) for one completion; outcome is failure, final, request or request_identity."""
    parsed = parse_output(text, len(meta['gold_statuses']))
    if parsed is None:
        return 0.0, 'failure'
    if meta['twin'] == 'complete':
        if parsed['final_kind'] != 'Final':
            return 0.0, 'request'
        em, _ = answer_scores(parsed['final_text'], [meta['answer']] + meta['answer_aliases'])
        return float(em == 1), 'final'
    if parsed['final_kind'] == 'Final':
        return 0.0, 'final'
    _, f1 = answer_scores(parsed['final_text'], [resolved_first_missing(meta)])
    if f1 >= IDENTITY_F1:
        return REQUEST_IDENTITY, 'request_identity'
    return REQUEST_PLAIN, 'request'


META_KEYS = ('twin', 'gold_statuses', 'answer', 'answer_aliases', 'sub_questions', 'hop_answers')


def identity_reward(completions, **kwargs):
    """TRL reward function: dataset columns arrive as lists aligned with completions."""
    rewards = []
    for j, completion in enumerate(completions):
        meta = {key: kwargs[key][j] for key in META_KEYS}
        rewards.append(reward_one(completion_text(completion), meta)[0])
    return rewards


def build_rows(items, val_ids, instruction, limit=None):
    from prepare import model_messages
    held = set(val_ids)
    rows = [dict(prompt=model_messages(item, instruction), **item_meta(item))
            for item in items if item['id'] not in held]
    return rows[:limit] if limit else rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, default=Path('inputs/train.json'))
    parser.add_argument('--val-ids', type=Path, default=Path('inputs/val_ids.json'))
    parser.add_argument('--instruction', type=Path, default=Path('prompts/b0_instruction.txt'))
    parser.add_argument('--adapter', type=Path, default=Path('/mnt_data/inf385t/adapters/sft_s0/adapter'))
    parser.add_argument('--out', type=Path, required=True, help='the adapter goes to OUT/adapter')
    parser.add_argument('--num-generations', type=int, default=8, help='G samples per prompt')
    parser.add_argument('--per-device-batch', type=int, default=8, help='completions per card per micro step')
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--max-steps', type=int, required=True)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--warmup-steps', type=int, default=0)
    parser.add_argument('--beta', type=float, default=0.0, help='KL to a frozen copy of the SFT adapter; 0 = off')
    parser.add_argument('--epsilon', type=float, default=0.2)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--save-steps', type=int, default=0, help='save OUT/trainer/checkpoint-N every N steps; 0 = off')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit-items', type=int, help='keep only the first N eligible items (smoke)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from prepare import load_data
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.inputs.read_text())
    instruction = args.instruction.read_bytes().decode()
    val = json.loads(args.val_ids.read_text())
    val_ids = val['ids'] if isinstance(val, dict) else val
    rows = build_rows(load_data(manifest['data_path']), val_ids, instruction, args.limit_items)
    twins = {t: sum(r['twin'] == t for r in rows) for t in ('complete', 'deficient')}
    if rank == 0:
        print('DATA', json.dumps(dict(items=len(rows), val_pairs_held_out=len(val_ids), world=world, **twins)),
              flush=True)
    dataset = Dataset.from_list(rows)
    tokenizer = AutoTokenizer.from_pretrained(manifest['model_path'])
    model = AutoModelForCausalLM.from_pretrained(manifest['model_path'], dtype=torch.bfloat16,
                                                 attn_implementation='sdpa')
    model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print('PEFT', type(model.base_model.model).__name__, f'trainable={trainable}', flush=True)
    config = GRPOConfig(
        output_dir=str(args.out / 'trainer'), per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum, num_generations=args.num_generations,
        max_completion_length=args.max_new_tokens, temperature=args.temperature, top_p=1.0, top_k=0,
        chat_template_kwargs={'enable_thinking': False}, learning_rate=args.lr, lr_scheduler_type='constant_with_warmup',
        warmup_steps=args.warmup_steps, max_steps=args.max_steps, beta=args.beta, epsilon=args.epsilon,
        loss_type='dapo', scale_rewards='group', bf16=True, logging_steps=1, report_to=[], seed=args.seed,
        data_seed=args.seed, save_strategy='steps' if args.save_steps else 'no', save_steps=args.save_steps or 500,
        gradient_checkpointing=args.gradient_checkpointing, remove_unused_columns=False,
        ddp_find_unused_parameters=False, dataloader_num_workers=0)
    steps = []

    class Clock(TrainerCallback):
        def on_step_begin(self, *a, **k):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.start = time.perf_counter()

        def on_step_end(self, args, state, control, **k):
            torch.cuda.synchronize()
            steps.append(dict(step=state.global_step, seconds=time.perf_counter() - self.start,
                              peak_allocated_GB=torch.cuda.max_memory_allocated() / 1e9,
                              peak_reserved_GB=torch.cuda.max_memory_reserved() / 1e9))
            if rank == 0:
                print('STEP', json.dumps(steps[-1]), flush=True)

    trainer = GRPOTrainer(model=model, reward_funcs=identity_reward, args=config, train_dataset=dataset,
                          processing_class=tokenizer, callbacks=[Clock()])
    started = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - started
    trainer.save_model(str(args.out / 'adapter'))
    peak = torch.tensor([max(s['peak_allocated_GB'] for s in steps), max(s['peak_reserved_GB'] for s in steps)],
                        dtype=torch.float64, device='cuda')
    if world > 1:
        import torch.distributed as dist
        peaks = [torch.zeros_like(peak) for _ in range(world)]
        dist.all_gather(peaks, peak)
    else:
        peaks = [peak]
    if rank != 0:
        return
    logs = [h for h in trainer.state.log_history if 'reward' in h]
    prov_path = Path(os.environ.get('RX_RUN_DIR', '/nonexistent')) / 'prov.json'
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else None
    stats = dict(items=len(rows), twins=twins, world_size=world, steps=trainer.state.global_step,
                 prompts_per_step=args.per_device_batch * world * args.grad_accum // args.num_generations,
                 completions_per_step=args.per_device_batch * world * args.grad_accum,
                 train_wall_seconds=wall, step_seconds=[s['seconds'] for s in steps],
                 reward_mean_per_step=[h['reward'] for h in logs],
                 reward_std_per_step=[h.get('reward_std') for h in logs],
                 completion_length_mean_per_step=[h.get('completions/mean_length') for h in logs],
                 peak_allocated_GB_per_rank=[float(p[0]) for p in peaks],
                 peak_reserved_GB_per_rank=[float(p[1]) for p in peaks],
                 trainable_params=trainable, card=torch.cuda.get_device_name(0),
                 versions={p: __import__(p).__version__ for p in ['torch', 'transformers', 'peft', 'trl']},
                 model_revision=manifest['model_revision'], dataset_revision=manifest['dataset_revision'],
                 git_sha=prov.get('head') if prov else None)
    config_out = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / 'grpo_config.json').write_text(json.dumps(config_out, indent=2) + '\n')
    (args.out / 'grpo_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    (args.out / 'log_history.json').write_text(json.dumps(trainer.state.log_history, indent=2) + '\n')
    print('GRPO_DONE', json.dumps({k: v for k, v in stats.items() if k not in ('step_seconds',)}), flush=True)


if __name__ == '__main__':
    main()
