"""LoRA SFT of Qwen3.5-4B on assistant tokens only (HF Trainer + PEFT; torchrun for data parallel)."""
import argparse
import json
import os
from pathlib import Path
import time

TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a',
           'out_proj', 'gate_proj', 'up_proj', 'down_proj']
IM_END = 248046


def encode_row(tokenizer, messages, target):
    """Render prompt and prompt+target with the chat template; labels cover the assistant tokens only."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': target}], tokenize=False,
                                         enable_thinking=False)
    assert full.startswith(prompt), 'rendered prompt is not a prefix of the rendered prompt plus target'
    assert full[len(prompt):].startswith(target), 'rendered target differs from the target'
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    full_ids = tokenizer(full, add_special_tokens=False)['input_ids']
    assert full_ids[:len(prompt_ids)] == prompt_ids, 'prompt tokens are not a prefix of the full tokens'
    # The sequence ends at the turn's <|im_end|>, the token that stops generation.
    end = len(full_ids) - full_ids[::-1].index(IM_END)
    assert end > len(prompt_ids), 'no <|im_end|> after the target'
    input_ids = full_ids[:end]
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return dict(input_ids=input_ids, labels=labels)


def collate(batch, pad_id):
    import torch
    width = max(len(b['input_ids']) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b['input_ids'])
        ids[i, :n] = torch.tensor(b['input_ids'])
        labels[i, :n] = torch.tensor(b['labels'])
        mask[i, :n] = 1
    return dict(input_ids=ids, labels=labels, attention_mask=mask)


def importable(module, name):
    """True when the kernel transformers looks for imports; a failed import means the PyTorch fallback runs."""
    import importlib
    try:
        return hasattr(importlib.import_module(module), name)
    except Exception:
        return False


def git_sha():
    run_dir = os.environ.get('RX_RUN_DIR')
    if run_dir and (Path(run_dir) / 'prov.json').exists():
        prov = json.loads((Path(run_dir) / 'prov.json').read_text())
        return prov.get('head'), prov
    return None, None


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, default=Path('inputs/train.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--targets', nargs='+', default=TARGETS)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--scheduler', default='cosine')
    parser.add_argument('--warmup-ratio', type=float, default=0.03)
    parser.add_argument('--epochs', type=float, default=1.0)
    parser.add_argument('--max-steps', type=int, default=-1, help='overrides --epochs when > 0')
    parser.add_argument('--effective-batch', type=int, default=32)
    parser.add_argument('--per-device-batch', type=int, default=1)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-save', action='store_true', help='skip saving the adapter (throughput probes)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    from transformers.utils import import_utils
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    assert args.effective_batch % (args.per_device_batch * world) == 0, 'effective batch must split evenly'
    accum = args.effective_batch // (args.per_device_batch * world)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.inputs.read_text())
    tokenizer = AutoTokenizer.from_pretrained(manifest['model_path'])
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    encoded = [encode_row(tokenizer, r['messages'], r['target']) for r in rows]
    lengths = [len(e['input_ids']) for e in encoded]
    target_tokens = [sum(x != -100 for x in e['labels']) for e in encoded]
    fast_path = dict(fla_package=bool(getattr(import_utils, 'is_flash_linear_attention_available', lambda: None)()),
                     causal_conv1d_package=bool(getattr(import_utils, 'is_causal_conv1d_available', lambda: None)()),
                     fla_kernel_imports=importable('fla.ops.gated_delta_rule', 'chunk_gated_delta_rule'),
                     causal_conv1d_kernel_imports=importable('causal_conv1d', 'causal_conv1d_fn'))
    if rank == 0:
        print('DATA', json.dumps(dict(rows=len(rows), tokens=sum(lengths), target_tokens=sum(target_tokens),
                                      max_len=max(lengths), world=world, accum=accum, fast_path=fast_path)), flush=True)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_path'], dtype=torch.bfloat16,
                                                 attn_implementation='sdpa')
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                        target_modules=args.targets, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    matched = sorted({n.split('.')[-1] for n, m in model.named_modules() if hasattr(m, 'lora_A')})
    assert set(matched) == set(args.targets), f'LoRA targets matched {matched}'
    if rank == 0:
        print('PEFT', type(model.base_model.model).__name__, f'trainable={trainable} total={total}',
              'matched=' + ','.join(matched), flush=True)

    class Data(torch.utils.data.Dataset):
        def __len__(self):
            return len(encoded)

        def __getitem__(self, i):
            return encoded[i]

    counter = {'tokens': 0, 'target_tokens': 0}

    class Counting(Trainer):
        def compute_loss(self, model, inputs, *rest, **kwargs):
            counter['tokens'] += int(inputs['attention_mask'].sum())
            counter['target_tokens'] += int((inputs['labels'] != -100).sum())
            return super().compute_loss(model, inputs, *rest, **kwargs)

    timing = {}

    class Clock(TrainerCallback):
        def on_train_begin(self, *a, **k):
            torch.cuda.synchronize()
            timing['start'] = time.perf_counter()

        def on_train_end(self, *a, **k):
            torch.cuda.synchronize()
            timing['end'] = time.perf_counter()

    training_args = TrainingArguments(
        output_dir=str(args.out / 'trainer'), per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=accum, learning_rate=args.lr, lr_scheduler_type=args.scheduler,
        warmup_steps=args.warmup_ratio, num_train_epochs=args.epochs, max_steps=args.max_steps,
        bf16=True, logging_steps=1, save_strategy='no', report_to=[], seed=args.seed, data_seed=args.seed,
        remove_unused_columns=False, ddp_find_unused_parameters=False, dataloader_num_workers=0,
        gradient_checkpointing=False)
    trainer = Counting(model=model, args=training_args, train_dataset=Data(),
                       data_collator=lambda b: collate(b, tokenizer.pad_token_id), callbacks=[Clock()])
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    seconds = timing['end'] - timing['start']
    local = torch.tensor([counter['tokens'], counter['target_tokens']], dtype=torch.float64, device='cuda')
    peak = torch.tensor([torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9],
                        dtype=torch.float64, device='cuda')
    if world > 1:
        dist.all_reduce(local)
        peaks = [torch.zeros_like(peak) for _ in range(world)]
        dist.all_gather(peaks, peak)
    else:
        peaks = [peak]
    if not args.no_save:
        trainer.save_model(str(args.out / 'adapter'))
    if rank != 0:
        return
    sha, prov = git_sha()
    steps = trainer.state.global_step
    losses = [h['loss'] for h in trainer.state.log_history if 'loss' in h]
    stats = dict(items=len(rows), dataset_tokens=sum(lengths), dataset_target_tokens=sum(target_tokens),
                 max_len=max(lengths), steps=steps, sequences_seen=steps * args.effective_batch,
                 tokens_processed=int(local[0]), target_tokens_processed=int(local[1]),
                 train_wall_seconds=seconds, world_size=world, per_device_batch=args.per_device_batch,
                 gradient_accumulation=accum, tokens_per_second_per_card=float(local[0]) / seconds / world,
                 peak_allocated_GB_per_rank=[float(p[0]) for p in peaks],
                 peak_reserved_GB_per_rank=[float(p[1]) for p in peaks],
                 peak_allocated_GB=max(float(p[0]) for p in peaks), peak_reserved_GB=max(float(p[1]) for p in peaks),
                 trainable_params=trainable, total_params=total, lora_modules=matched, fast_path=fast_path,
                 losses=losses, train_loss=result.training_loss, card=torch.cuda.get_device_name(0),
                 versions={p: __import__(p).__version__ for p in ['torch', 'transformers', 'peft', 'accelerate']},
                 model_revision=manifest['model_revision'], dataset_revision=manifest['dataset_revision'],
                 git_sha=sha, rx_provenance=prov)
    config_out = dict(vars(args), data=str(args.data), inputs=str(args.inputs), out=str(args.out))
    (args.out / 'train_config.json').write_text(json.dumps(config_out, indent=2) + '\n')
    (args.out / 'train_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    print('TRAIN_DONE', json.dumps({k: v for k, v in stats.items() if k not in ('rx_provenance', 'losses')}),
          flush=True)


if __name__ == '__main__':
    main()
