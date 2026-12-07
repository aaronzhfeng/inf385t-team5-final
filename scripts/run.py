"""HF left-padded bf16 greedy inference; all data and weights stay on the pod."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

from fewshot import load_shots, with_shots
from prepare import SPLITS, load_data, model_messages, output_row
from score import parse_output, write_results


def run_provenance(run_dir):
    return json.loads((Path(run_dir) / 'prov.json').read_text())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--variant', choices=['checklist', 'none', 'tree'], default='checklist')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--smoke-stats', type=Path)
    parser.add_argument('--adapter', type=Path, help='PEFT adapter dir, merged into the base model before generation')
    parser.add_argument('--max-new-tokens', type=int, help='override the variant default (64 for none, 256 otherwise)')
    parser.add_argument('--ids', type=Path, help='JSON list of pair ids (or a dict with "ids") to restrict generation')
    parser.add_argument('--fewshot', type=int, default=0,
                        help='prepend the first K solved examples of --fewshot-file as prior chat turns')
    parser.add_argument('--fewshot-file', type=Path, help='example JSONL written by scripts/fewshot.py')
    args = parser.parse_args(argv)
    max_new = args.max_new_tokens or (64 if args.variant == 'none' else 256)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    started = time.perf_counter()
    torch.set_num_threads(8)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.inputs.read_text())
    rows = load_data(manifest['data_path'])
    prompt = Path('prompts/' + {'checklist': 'b0', 'none': 'none', 'tree': 'tree'}[args.variant] + '_instruction.txt')
    instruction = prompt.read_bytes().decode() if prompt.exists() else 'PLACEHOLDER'
    assert instruction != 'PLACEHOLDER' or args.smoke, 'placeholder is smoke-only'
    assert args.fewshot >= 0 and (args.fewshot == 0) == (args.fewshot_file is None), '--fewshot needs --fewshot-file'
    assert args.fewshot == 0 or args.variant == 'checklist', 'few-shot examples are checklist only'
    shots = load_shots(args.fewshot_file, args.fewshot, instruction) if args.fewshot else None
    shots_sha = hashlib.sha256(args.fewshot_file.read_bytes()).hexdigest() if args.fewshot else None
    if args.smoke:
        first_ids = list(dict.fromkeys(r['id'] for r in rows))[:10]
        rows = [r for r in rows if r['id'] in first_ids]
        assert len(rows) == 20
    else:
        smoke = json.loads((args.smoke_stats or args.inputs.parent / 'smoke_stats.json').read_text())
        assert smoke['items'] == 20 and smoke['parse_rate'] >= .8, 'smoke gate failed'
        assert smoke['instruction_sha256'] == hashlib.sha256(instruction.encode()).hexdigest()
        assert smoke['model_revision'] == manifest['model_revision']
        assert smoke.get('variant', 'checklist') == args.variant
        assert smoke.get('fewshot', 0) == args.fewshot and smoke.get('fewshot_sha256') == shots_sha, \
            'smoke stats are from another few-shot setting'
    if args.ids:
        data = json.loads(args.ids.read_text())
        keep = set(data['ids'] if isinstance(data, dict) else data)
        rows = [r for r in rows if r['id'] in keep]
        assert len(rows) == 2 * len(keep), 'some ids are not in the data'
    assert 0 <= args.shard_index < args.shard_count
    rows = rows[args.shard_index::args.shard_count]
    versions = {'python': platform.python_version()}
    for package in ['torch', 'transformers', 'peft', 'fla-core', 'numpy', 'huggingface-hub', 'triton']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    print('VERSIONS', json.dumps(versions), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(manifest['model_path'], padding_side='left')
    encoded = [(r, tokenizer.apply_chat_template(with_shots(model_messages(r, instruction, args.variant), shots),
                                                 tokenize=False,
                 add_generation_prompt=True, enable_thinking=False)) for r in rows]
    # Length sorting is only a padding optimization; output rows preserve original dataset order.
    encoded.sort(key=lambda pair: len(pair[1]))
    assert torch.cuda.device_count() == 1, 'service must expose exactly one GPU'
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(manifest['model_path'], dtype=torch.bfloat16,
                                                attn_implementation='sdpa').to('cuda').eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload().eval()
    assert not model.training
    assert next(model.parameters()).dtype == torch.bfloat16
    card = torch.cuda.get_device_name(0)
    print('MODEL_LOADED', type(model).__name__, card, flush=True)
    output_file = args.out / ('smoke_outputs.jsonl' if args.smoke else
                             'b0_outputs.jsonl' if args.variant == 'checklist' else f'{args.variant}_outputs.jsonl')
    completed, prefill_seconds, prefill_tokens = {}, 0., 0
    with output_file.open('w') as stream:
        for start in range(0, len(encoded), args.batch_size):
            batch = encoded[start:start + args.batch_size]
            inputs = tokenizer([text for _, text in batch], padding=True, return_tensors='pt',
                               truncation=False).to('cuda')
            assert tokenizer.padding_side == 'left' and 'attention_mask' in inputs
            timing = {}
            def before(module, positional, kwargs):
                if 'started' not in timing:
                    torch.cuda.synchronize()
                    timing['started'] = time.perf_counter()
            def after(module, positional, kwargs, output):
                if 'elapsed' not in timing:
                    torch.cuda.synchronize()
                    timing['elapsed'] = time.perf_counter() - timing['started']
            pre = model.register_forward_pre_hook(before, with_kwargs=True)
            post = model.register_forward_hook(after, with_kwargs=True)
            try:
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
                                               eos_token_id=[248046, 248044], pad_token_id=tokenizer.pad_token_id,
                                               temperature=None, top_p=None, top_k=None, logits_to_keep=1,
                                               use_cache=True)
            finally:
                pre.remove()
                post.remove()
            prefill_seconds += timing['elapsed']
            prefill_tokens += int(inputs.attention_mask.sum())
            new_tokens = generated[:, inputs.input_ids.shape[1]:]
            outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for (item, _), raw, tokens in zip(batch, outputs, new_tokens):
                row = output_row(item, raw)
                row['generated_tokens_including_padding'] = len(tokens)
                row['parsed_ledger'] = parse_output(raw, len(row['gold_statuses']), variant=args.variant)
                completed[(row['id'], row['twin'])] = row
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            print(f'PROGRESS {min(start + args.batch_size, len(encoded))}/{len(encoded)} '
                  f'elapsed_s={time.perf_counter() - started:.1f} '
                  f'prefill_tok_s={prefill_tokens / prefill_seconds:.1f} '
                  f'peak_GB={torch.cuda.max_memory_allocated() / 1e9:.3f}', flush=True)
    ordered = [completed[(r['id'], 'complete' if r['answerable'] else 'deficient')] for r in rows]
    output_file.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in ordered))
    valid = sum(r['parsed_ledger'] is not None for r in ordered)
    provenance = run_provenance(os.environ['RX_RUN_DIR'])
    stats = dict(items=len(ordered), parse_rate=valid / len(ordered), versions=versions, card=card,
                 prefill_tokens=prefill_tokens, prefill_seconds=prefill_seconds,
                 prefill_tokens_per_second=prefill_tokens / prefill_seconds,
                 peak_allocated_GB=torch.cuda.max_memory_allocated() / 1e9,
                 peak_reserved_GB=torch.cuda.max_memory_reserved() / 1e9,
                 inference_wall_seconds=time.perf_counter() - started,
                 instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                 model_revision=manifest['model_revision'], dataset_revision=manifest['dataset_revision'],
                 dataset_sha256=SPLITS[Path(manifest['data_path']).name][0], batch_size=args.batch_size,
                 git_sha=provenance['head'], rx_provenance=provenance)
    stats.update(variant=args.variant, shard_index=args.shard_index, shard_count=args.shard_count,
                 max_new_tokens=max_new)
    if args.adapter or args.ids:
        stats.update(adapter=str(args.adapter) if args.adapter else None, ids_file=str(args.ids) if args.ids else None)
    if args.fewshot:
        stats.update(fewshot=args.fewshot, fewshot_file=str(args.fewshot_file), fewshot_sha256=shots_sha,
                     fewshot_ids=[[s['id'], s['twin']] for s in shots])
    label = 'smoke' if args.smoke else 'run'
    (args.out / f'{label}_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    write_run_doc(args, stats, manifest)
    if args.fewshot:
        with (args.out / 'RUN.md').open('a') as stream:
            stream.write(f'\nFew-shot: {args.fewshot} solved train examples from {args.fewshot_file} '
                         f'(sha256 {shots_sha}) come after the system message as user/assistant turns '
                         '(user: the example input and format block; assistant: its gold checklist target).\n')
    if args.smoke:
        (args.out / 'smoke.md').write_text('# 20-item smoke\n\n```json\n' + json.dumps(stats, indent=2) + '\n```\n\n'
                                        'Prefill speed counts non-padding input tokens over synchronized first-forward wall time, '
                                        'including cold kernel compilation. Peak GB is decimal allocated memory.\n')
        print(f'SMOKE_PARSE_RATE={valid / len(ordered):.4f}', flush=True)
        if args.shard_count == 1:
            assert valid / len(ordered) >= .8, 'smoke parse-rate gate failed; prompt must not be tuned'
    elif args.variant == 'checklist' and args.shard_count == 1:
        score_started = time.perf_counter()
        write_results(ordered, args.out)
        with (args.out / 'RUN.md').open('a') as stream:
            stream.write(f'\nScorer wall seconds: {time.perf_counter() - score_started:.3f}\n'
                         f'Total command wall seconds: {time.perf_counter() - started:.3f}\n')
    print('SMOKE_DONE' if args.smoke else 'FULL_DONE', json.dumps(stats), flush=True)


def write_run_doc(args, stats, manifest):
    if args.variant != 'checklist':
        (args.out / 'RUN.md').write_text(f'# {args.variant} inference shard\n\n'
            'The instruction file is used verbatim as the system message. Inputs are left-padded,\n'
            'enable_thinking=False; greedy bf16 HF SDPA generation; EOS [248046,248044].\n'
            f'Max new tokens: {stats["max_new_tokens"]}. Shards use dataset-index striding before length sorting.\n'
            'Timing and memory are per shard; cold compilation is included. Raw outputs remain remote.\n\n'
            '```json\n' + json.dumps(dict(stats=stats, inputs=manifest,
                mode='smoke' if args.smoke else 'full'), indent=2) + '\n```\n')
        return
    (args.out / 'RUN.md').write_text('''# Reproduction and literal scoring choices

## Commands and provenance

The host is gpu-node-2.
Weights and the dataset are downloaded directly on the pod with HF_HOME=/mnt_data/hf.
The model and dataset revisions are pinned in inputs.json before generation.
Exact package versions, git SHA, dataset sha256, timings and hardware are recorded below.
The rx run log and its prov.json additionally identify the uncommitted script diff.

```sh
bash scripts/setup.sh
HF_HOME=/mnt_data/hf /mnt_data/inf385t/venv/bin/python scripts/prepare.py --out "$RX_RUN_DIR/results"
HF_HOME=/mnt_data/hf /mnt_data/inf385t/venv/bin/python scripts/run.py --inputs PREP_RUN/results/inputs.json --out "$RX_RUN_DIR/results" --smoke --batch-size 4
HF_HOME=/mnt_data/hf /mnt_data/inf385t/venv/bin/python scripts/run.py --inputs SMOKE_RUN/results/inputs.json --out "$RX_RUN_DIR/results" --batch-size 4
python3 scripts/check.py
```

PREP_RUN and SMOKE_RUN stand for the prior run directories, named by rx in the job log.
Each launch script logs the expanded exact command and run directory. Full-run wall time includes
loading, tokenization and inference; scorer wall time is recorded separately by the launch script.

## Choices fixed before inspecting dev predictions

- The instruction file is used verbatim as the system message; inputs and the exact fixed format block
  form the user message. No gold answers, sufficiency flag, support indices or supporting flags enter it.
- All native paragraphs are used in native order. 31 items have fewer than 20 paragraphs, as documented
  in facts-data.md; no paragraphs are invented or dropped. Sub-question #j references are unchanged.
- A valid parse has exactly k numbered ledger lines in order and one nonempty Final or Request line.
  Leading/trailing whitespace and blank lines are ignored; extra nonblank text, markdown fences,
  duplicate numbers, empty answers and unknown statuses fail the whole item. Request content is not
  semantically judged because the scorer uses no judge. Status/final consistency is reported, not imposed.
  Following the raw-output audit, an explicit `Request: <question>` marker inside a Final
  line is normalized to Request behavior, including when an explanation precedes the marker.
  This parser correction does not alter ledger statuses or model outputs.
- A failed parse gets zero status accuracy, exact-ledger, final/request rates, answer EM/F1 and missing
  recall; every gold-missing hop contributes false-settled error; progress error is 1. For precision it
  contributes k false-positive missing predictions. These explicit maximal penalties implement
  "wrong on every metric" without dropping failures. False-settled rate includes these failure penalties.
- Undefined ratios (no gold/predicted missing hops) are null/NA, including complete-twin recall and
  false-settled rate. Final EM/F1 use every complete item as denominator, with Request and failure = 0.
- F1 is all settled with Final. F2 is all settled on complete items and only last hop missing with
  Request on deficient items. F2 is an oracle-twin-conditioned diagnostic floor, not a deployed model.
  Floor short-answer content is a sentinel and answer EM/F1 are null because the floor is status-only.
- Progress error is the mean absolute difference of settled-hop fractions per item. All other hop
  metrics pool hops, while exact-ledger and final behaviours pool items. Rates are fractions, not percents.
- Report all groups plus 2/3/4-hop breakdowns. Bootstrap globally resamples 2,417 question ids with
  replacement 1,000 times (NumPy default_rng seed 0), sharing samples across systems and twins, then
  restricts to each subgroup. Percentile bounds ignore undefined ratio replicates; entirely undefined
  metrics have [null,null]. No model predictions select hyperparameters, prompts or metrics.
- HF greedy bf16 inference uses left padding, an attention mask, enable_thinking=False, 256 new tokens,
  EOS [248046,248044], SDPA, and logits_to_keep=1 to avoid full-vocabulary prefill-logit allocation.
  Sorting inputs by character length reduces padding; published rows retain dataset order.
- Prefill tokens/s uses non-padding input tokens divided by synchronized first-forward wall time;
  kernel compilation is included. Memory is peak allocated/reserved decimal GB. No training is run.
- Example rows are selected in original dataset order, up to 20 false-settled S1 rows, followed by up
  to 10 rows identifying the gold gap. A correct-gap example need not have all other statuses correct.
- Reproducibility limits: a courtesy shared machine, hardware/kernel variation, greedy bf16 numerical
  sensitivity and package availability. Numeric results are not dedicated-machine speed benchmarks.

## Recorded run

```json
''' + json.dumps(dict(stats=stats, inputs=manifest, mode='smoke' if args.smoke else 'full'), indent=2) + '\n```\n')


if __name__ == '__main__':
    main()
