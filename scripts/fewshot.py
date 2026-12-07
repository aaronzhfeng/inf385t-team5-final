"""Few-shot checklist examples: solved train items that run.py prepends as prior chat turns.

Selection (fixed, random.Random(seed)): train items outside the validation slice, 2-hop or 3-hop.
Three pools in dataset order: complete items, deficient items with a gap only at the last hop,
and deficient items with an earlier gap. One rng shuffles each pool in that order. The scan takes the first
items of each shuffled pool whose prompt (system + user, chat template, generation prompt) is under the
token limit and whose pair id is not taken yet: 2 complete, 1 last-only, 1 earlier. The rng then shuffles
the 4 examples into prompt order. Targets are build_data gold targets (checklist, first-missing-subq).
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from build_data import INSTRUCTION, gold_target, last_only, twin_of
from prepare import load_data, model_messages, output_row
from score import parse_output
from split import load_val_ids

SLOTS = (('complete', 2), ('last-only', 1), ('earlier', 1))


def kind_of(item):
    if item['answerable']:
        return 'complete'
    return 'last-only' if last_only(item) else 'earlier'


def select(items, val, count_tokens, max_tokens=1500, hops=(2, 3), seed=0, slots=SLOTS):
    """Return the chosen items in prompt order, each with its prompt token count."""
    val = set(val)
    pools = {kind: [] for kind, _ in slots}
    for it in items:
        if it['id'] not in val and len(it['question_decomposition']) in hops:
            pools[kind_of(it)].append(it)
    rng = random.Random(seed)
    for kind, _ in slots:
        rng.shuffle(pools[kind])
    chosen, taken = [], set()
    for kind, n in slots:
        picked = 0
        for it in pools[kind]:
            if picked == n:
                break
            if it['id'] in taken:
                continue
            tokens = count_tokens(it)
            if tokens >= max_tokens:
                continue
            chosen.append((it, tokens))
            taken.add(it['id'])
            picked += 1
        assert picked == n, f'not enough {kind} items under {max_tokens} prompt tokens'
    rng.shuffle(chosen)
    return chosen


def example_row(item, tokens, instruction):
    messages = model_messages(item, instruction, 'checklist')
    target = gold_target(item, 'first-missing-subq', 'checklist')
    row = output_row(item, target)
    parsed = parse_output(target, len(row['gold_statuses']))
    assert parsed is not None and parsed['statuses'] == row['gold_statuses'], 'gold target does not round-trip'
    return dict(id=item['id'], twin=twin_of(item), kind=kind_of(item), hops=len(item['question_decomposition']),
                prompt_tokens=tokens, instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                user=messages[1]['content'], target=target, gold_statuses=row['gold_statuses'])


def load_shots(path, k, instruction):
    """The first k example rows of a fewshot.py file; each must match the run instruction."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    assert 0 < k <= len(rows), f'--fewshot {k} needs at least {k} rows in {path}'
    sha = hashlib.sha256(instruction.encode()).hexdigest()
    assert all(r['instruction_sha256'] == sha for r in rows[:k]), 'few-shot examples use another instruction'
    return rows[:k]


def with_shots(messages, shots):
    """Insert each shot as a user turn and an assistant turn after the system message. No shots: unchanged."""
    if not shots:
        return messages
    turns = []
    for shot in shots:
        turns += [{'role': 'user', 'content': shot['user']}, {'role': 'assistant', 'content': shot['target']}]
    return messages[:1] + turns + messages[1:]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, default=Path('inputs/train.json'))
    parser.add_argument('--val', type=Path, default=Path('inputs/val_ids.json'))
    parser.add_argument('--out', type=Path, default=Path('inputs/fewshot_k4.jsonl'))
    parser.add_argument('--max-tokens', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    manifest = json.loads(args.inputs.read_text())
    assert Path(manifest['data_path']).name.endswith('_train.jsonl'), 'examples come from train only'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(manifest['model_path'])
    instruction = INSTRUCTION.read_bytes().decode()

    def count_tokens(item):
        text = tokenizer.apply_chat_template(model_messages(item, instruction, 'checklist'), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        return len(tokenizer(text, add_special_tokens=False).input_ids)

    items = load_data(manifest['data_path'])
    chosen = select(items, load_val_ids(args.val), count_tokens, args.max_tokens, seed=args.seed)
    rows = [example_row(it, tokens, instruction) for it, tokens in chosen]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    print('FEWSHOT', json.dumps([{k: r[k] for k in ('id', 'twin', 'kind', 'hops', 'prompt_tokens')} for r in rows]),
          f'sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
