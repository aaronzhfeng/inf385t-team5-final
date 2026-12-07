"""Build a training JSONL of chat messages and assistant targets (gold labels or accepted model outputs)."""
import argparse
from collections import Counter
import glob
import json
from pathlib import Path
import random
import re

from position import parse_ledger
from prepare import load_data, model_messages, output_row
from score import answer_scores, parse_output
from split import load_val_ids

FIXED_REQUEST = 'What is the missing fact?'
INSTRUCTION = Path('prompts/b0_instruction.txt')
INSTRUCTIONS = {'checklist': INSTRUCTION, 'none': Path('prompts/none_instruction.txt'),
                'tree': Path('prompts/tree_instruction.txt')}
REF = re.compile(r'#(\d+)')


def twin_of(item):
    return 'complete' if item['answerable'] else 'deficient'


def hop_deps(question):
    """Hops that a sub-question depends on: its #k references, as prepare.model_messages reads them."""
    return sorted({int(k) for k in REF.findall(question)})


def target_statuses(item, target_format='checklist'):
    """Gold status of each hop in the target ledger. Tree: a hop that depends on a missing or blocked hop is blocked.

    A #k with no hop k (train: '#9 Dream', a song title, in 2 two-hop pairs) is neither missing nor blocked.
    """
    statuses = []
    n = len(item['question_decomposition'])
    for j, q in enumerate(item['question_decomposition'], 1):
        if target_format == 'tree':
            deps = [k for k in hop_deps(q['question']) if 1 <= k <= n]
            assert all(k < j for k in deps), f"item {item['id']}: hop {j} depends on a later hop {deps}"
            if any(statuses[k - 1] != 'settled' for k in deps):
                statuses.append('blocked')
                continue
        statuses.append('missing' if q['paragraph_support_idx'] is None else 'settled')
    return statuses


def resolve_request(question, decomposition, statuses):
    """Replace each #k with hop k's gold answer when hop k is settled in the target; keep #k otherwise."""
    def swap(match):
        k = int(match.group(1))
        if 1 <= k <= len(statuses) and statuses[k - 1] == 'settled':
            return decomposition[k - 1]['answer']
        return match.group(0)
    return REF.sub(swap, question)


def gold_target(item, request_target='first-missing-subq', target_format='checklist'):
    decomposition = item['question_decomposition']
    statuses = target_statuses(item, target_format)
    lines, first_missing = [], None
    for j, (q, status) in enumerate(zip(decomposition, statuses), 1):
        if status == 'settled':
            lines.append(f"{j}. settled: {q['answer']}")
        else:
            lines.append(f'{j}. {status}')
            if status == 'missing' and first_missing is None:
                first_missing = q['question']
    if item['answerable']:
        assert first_missing is None
        lines.append(f"Final: {item['answer']}")
    else:
        assert first_missing is not None
        if request_target == 'first-missing-subq':
            lines.append(f'Request: {first_missing}')
        elif request_target == 'fixed':
            lines.append(f'Request: {FIXED_REQUEST}')
        elif request_target == 'resolved':
            lines.append(f'Request: {resolve_request(first_missing, decomposition, statuses)}')
        else:
            raise ValueError(request_target)
    return '\n'.join(lines)


def cut_target(target, content='full'):
    """full: the target as is. final-only: its final line. ledger-only: its ledger lines, no final line."""
    if content == 'full':
        return target
    lines = [line.strip() for line in target.strip().splitlines() if line.strip()]
    if content == 'final-only':
        return lines[-1]
    if content == 'ledger-only':
        return '\n'.join(lines[:-1])
    raise ValueError(content)


def accepted(row, rule):
    """Accept rule on one generation row (output_row format). A format failure is never accepted."""
    parsed = parse_output(row['raw_output'], len(row['gold_statuses']))
    if parsed is None:
        return False
    statuses = parsed['statuses'] == row['gold_statuses']
    if rule == 'C':
        return statuses
    kind = parsed['final_kind'] == ('Final' if row['twin'] == 'complete' else 'Request')
    if rule == 'A':
        return statuses and kind
    if rule == 'B':
        if not (statuses and kind):
            return False
        if row['twin'] == 'deficient':
            return True
        return answer_scores(parsed['final_text'], [row['answer']] + row['answer_aliases'])[0] == 1
    raise ValueError(rule)


def select_items(items, val, keep=None, max_items=None):
    """Drop both twins of every validation pair, apply an [id, twin] filter, then cap by whole pairs."""
    val = set(val)
    pool = [it for it in items if it['id'] not in val]
    if keep is not None:
        keep = {tuple(k) for k in keep}
        pool = [it for it in pool if (it['id'], twin_of(it)) in keep]
    if max_items is not None:
        order = list(dict.fromkeys(it['id'] for it in pool))
        chosen, count, sizes = set(), 0, Counter(it['id'] for it in pool)
        for pid in order:
            if count + sizes[pid] > max_items:
                break
            chosen.add(pid)
            count += sizes[pid]
        pool = [it for it in pool if it['id'] in chosen]
    return pool


def last_only(item):
    """True for a deficient item whose only gap is the last hop."""
    gaps = [q['paragraph_support_idx'] is None for q in item['question_decomposition']]
    return gaps[-1] and not any(gaps[:-1])


def rebalance(items, val, keep, seed=0):
    """Keep the complete twins of keep. Replace its deficient twins with a sample of the same size.

    The sample comes from all deficient train items outside the validation slice. Half of it has a gap
    only at the last hop. The other half has a gap at an earlier hop and takes the extra item of an odd count.
    Returns the [id, twin] list (dataset order) and the split counts.
    """
    val, keep = set(val), {tuple(k) for k in keep}
    kept_deficient = [it for it in items if not it['answerable'] and (it['id'], 'deficient') in keep]
    n = len(kept_deficient)
    pool = [it for it in items if not it['answerable'] and it['id'] not in val]
    last_pool = [it for it in pool if last_only(it)]
    earlier_pool = [it for it in pool if not last_only(it)]
    n_last, n_earlier = n // 2, n - n // 2
    assert n_last <= len(last_pool) and n_earlier <= len(earlier_pool), 'not enough deficient items to sample'
    rng = random.Random(seed)
    sample = {(it['id'], 'deficient') for it in rng.sample(last_pool, n_last) + rng.sample(earlier_pool, n_earlier)}
    chosen = [[it['id'], twin_of(it)] for it in items
              if (it['answerable'] and (it['id'], 'complete') in keep) or (it['id'], twin_of(it)) in sample]
    items_last = sum(map(last_only, kept_deficient))
    stats = dict(seed=seed, items_complete=sum(k[1] == 'complete' for k in keep), items_deficient=n,
                 items_deficient_last_only=items_last, items_deficient_last_only_share=items_last / n if n else None,
                 sample_last_only=n_last, sample_earlier=n_earlier,
                 pool_last_only=len(last_pool), pool_earlier=len(earlier_pool))
    return chosen, stats


def build(items, instruction, source='gold', val=(), keep=None, max_items=None,
          request_target='first-missing-subq', outputs=None, accept='A', input_variant='checklist',
          target_format='checklist', target_content='full'):
    pool = select_items(items, val, keep, max_items)
    rows = []
    if source == 'gold':
        for it in pool:
            rows.append((it, cut_target(gold_target(it, request_target, target_format), target_content)))
    elif source == 'rft':
        assert target_format == 'checklist', 'the tree target format is gold only'
        by_key = {}
        for out in outputs:
            key = (out['id'], out['twin'])
            assert key not in by_key, f'duplicate output row {key}'
            by_key[key] = out
        for it in pool:
            out = by_key.get((it['id'], twin_of(it)))
            if out is None:
                continue
            gold = output_row(it, out['raw_output'])
            assert gold['gold_statuses'] == out['gold_statuses'], 'output row disagrees with the dataset'
            if accepted(gold, accept):
                rows.append((it, cut_target(out['raw_output'], target_content)))
    else:
        raise ValueError(source)
    built = []
    for it, target in rows:
        row = output_row(it, target)
        built.append(dict(id=row['id'], twin=row['twin'], source=source,
                          messages=model_messages(it, instruction, input_variant), target=target,
                          gold_statuses=row['gold_statuses'], answer=row['answer'],
                          answer_aliases=row['answer_aliases']))
    stats = dict(items_in=len(pool), items_out=len(built),
                 in_by_twin=dict(Counter(twin_of(it) for it in pool)),
                 out_by_twin=dict(Counter(r['twin'] for r in built)))
    return built, stats


def round_trip(rows, expected=None, target_format='checklist', target_content='full'):
    """Count targets that parse and give a perfect ledger (exact statuses, right final kind, EM 1 on complete).

    expected: the target statuses of each row (default: its gold_statuses; tree: with blocked hops).
    A final-only target parses with the none variant and has no statuses to compare.
    A ledger-only target has no final line, so only its statuses count.
    """
    if expected is None:
        expected = [r['gold_statuses'] for r in rows]
    parsed = perfect = 0
    failures = []
    for r, want in zip(rows, expected):
        k = len(r['gold_statuses'])
        if target_content == 'ledger-only':
            p = parse_ledger(r['target'], k, target_format)
            good = p is not None and p['statuses'] == want
        else:
            p = parse_output(r['target'], k, 'none' if target_content == 'final-only' else target_format)
            good = (p is not None and (target_content == 'final-only' or p['statuses'] == want)
                    and p['final_kind'] == ('Final' if r['twin'] == 'complete' else 'Request')
                    and (r['twin'] == 'deficient' or
                         answer_scores(p['final_text'], [r['answer']] + r['answer_aliases'])[0] == 1))
        parsed += p is not None
        perfect += good
        if not good and len(failures) < 5:
            failures.append(dict(id=r['id'], twin=r['twin'], target=r['target']))
    return dict(rows=len(rows), parsed=parsed, perfect_ledger=perfect, failures=failures)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, default=Path('inputs/train.json'))
    parser.add_argument('--val', type=Path, default=Path('inputs/val_ids.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', choices=['gold', 'rft'], required=True)
    parser.add_argument('--request-target', choices=['first-missing-subq', 'fixed', 'resolved'],
                        default='first-missing-subq')
    parser.add_argument('--outputs', help='glob of U1 shard b0_outputs.jsonl files (rft only)')
    parser.add_argument('--accept', choices=['A', 'B', 'C'], default='A')
    parser.add_argument('--items', type=Path, help='JSON list of [id, twin] pairs to keep')
    parser.add_argument('--max-items', type=int, help='cap, taken as whole pairs in dataset order')
    parser.add_argument('--round-trip', action='store_true', help='check every target with score.parse_output')
    parser.add_argument('--input-variant', choices=['checklist', 'none', 'tree'], default='checklist',
                        help='prompt variant and instruction file of the training messages')
    parser.add_argument('--target-format', choices=['checklist', 'tree'], default='checklist',
                        help='gold only; tree marks a hop that depends on a missing or blocked hop as blocked')
    parser.add_argument('--target-content', choices=['full', 'final-only', 'ledger-only'], default='full')
    parser.add_argument('--rebalance-position', action='store_true',
                        help='gold only, needs --items: keep its complete twins and resample its deficient twins, '
                             'half with a gap only at the last hop and half with an earlier gap')
    args = parser.parse_args(argv)
    if args.source == 'rft':
        assert args.target_format == 'checklist', '--target-format tree is gold only'
        assert not args.rebalance_position, '--rebalance-position is gold only'
    assert args.items or not args.rebalance_position, '--rebalance-position needs --items'
    manifest = json.loads(args.inputs.read_text())
    assert Path(manifest['data_path']).name.endswith('_train.jsonl'), 'training data comes from train only'
    items = load_data(manifest['data_path'])
    instruction = INSTRUCTIONS[args.input_variant].read_bytes().decode()
    keep = json.loads(args.items.read_text()) if args.items else None
    val = load_val_ids(args.val)
    rebalance_stats = None
    if args.rebalance_position:
        keep, rebalance_stats = rebalance(items, val, keep)
    outputs = None
    if args.source == 'rft':
        paths = sorted(glob.glob(args.outputs))
        assert paths, f'no files match {args.outputs}'
        outputs = [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]
        print(f'RFT_OUTPUTS files={len(paths)} rows={len(outputs)}', flush=True)
    rows, stats = build(items, instruction, args.source, val, keep, args.max_items,
                        args.request_target, outputs, args.accept, args.input_variant,
                        args.target_format, args.target_content)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    if args.source == 'rft' or args.rebalance_position:
        Path(str(args.out) + '.items.json').write_text(json.dumps([[r['id'], r['twin']] for r in rows]) + '\n')
    stats.update(source=args.source, request_target=args.request_target if args.source == 'gold' else None,
                 accept=args.accept if args.source == 'rft' else None, items_filter=str(args.items) if args.items else None,
                 max_items=args.max_items, out=str(args.out))
    # A new option enters the stats only when it is set, so the default stats keep their keys.
    for key, default in (('input_variant', 'checklist'), ('target_format', 'checklist'), ('target_content', 'full')):
        if getattr(args, key) != default:
            stats[key] = getattr(args, key)
    if rebalance_stats is not None:
        stats['rebalance_position'] = rebalance_stats
    if args.round_trip:
        expected = None
        if args.target_format != 'checklist':
            by_key = {(it['id'], twin_of(it)): it for it in items}
            expected = [target_statuses(by_key[(r['id'], r['twin'])], args.target_format) for r in rows]
        stats['round_trip'] = round_trip(rows, expected, args.target_format, args.target_content)
    Path(str(args.out) + '.stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    print('BUILD_DATA', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
