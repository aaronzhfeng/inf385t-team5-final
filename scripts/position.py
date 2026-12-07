"""Position control for ledger outputs: missing-hop recall at the last hop versus earlier hops.

Uses the score.py parser, item counts, floors and paired question-id bootstrap weights.
"""
import argparse
import json
from pathlib import Path

from score import bootstrap_weights, floor_output, item_counts, parse_output

LEDGER_VARIANTS = ('checklist', 'tree', 'free', 'ledger')
# 'free' scores outputs of the no-structure prompt (Table 2): the ledger parses as checklist, and
# the final kind comes from the checklist parse, or else from the one-line 'none' parse.
# 'ledger' scores outputs that can end after the ledger: an output of exactly k valid checklist
# ledger lines is a ledger with no final line, so request and EM are 0 as for a failed final line.
# Any other output parses as 'free' does.
FLOORS = ('F1', 'F2')
# Per-row additive counts.
FIELDS = ('items', 'hops', 'correct', 'last_gold', 'last_hit', 'earlier_gold', 'earlier_hit',
          'request', 'em', 'parsed', 'hops_parsed', 'correct_parsed')
# (metric, subset, numerator field, denominator field)
METRICS = (
    ('recall_last_hop', 'deficient', 'last_hit', 'last_gold'),
    ('recall_earlier_hops', 'deficient', 'earlier_hit', 'earlier_gold'),
    ('hop_status_accuracy_deficient', 'deficient', 'correct', 'hops'),
    ('hop_status_accuracy_pooled', 'pooled', 'correct', 'hops'),
    ('request_rate_complete', 'complete', 'request', 'items'),
    ('answer_em_complete', 'complete', 'em', 'items'),
    # Internalization test (Table 2): the share of items that write a parseable ledger, and hop
    # accuracy over those items only.
    ('ledger_rate', 'pooled', 'parsed', 'items'),
    ('hop_status_accuracy_deficient_parsed', 'deficient', 'correct_parsed', 'hops_parsed'),
)
COUNTS = ('n_complete', 'n_deficient', 'recall_last_hop_items', 'recall_last_hop_gold_missing_hops',
          'recall_earlier_hops_items', 'recall_earlier_hops_gold_missing_hops')
REQUIRED_KEYS = ('id', 'twin', 'gold_statuses', 'raw_output', 'answer', 'answer_aliases')


def parse_ledger(text, k, variant='checklist'):
    """Read an output of exactly k valid ledger lines and no final line; None otherwise."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != k:
        return None
    # score.parse_output checks the ledger lines; the appended final line is never read.
    parsed = parse_output('\n'.join(lines + ['Final: -']), k, variant)
    return None if parsed is None else dict(statuses=parsed['statuses'], answers=parsed['answers'])


def row_counts(row, output, variant):
    """Additive counts for one row. A format failure marks no hop missing."""
    if variant not in LEDGER_VARIANTS:
        raise ValueError(f"variant {variant!r} has no ledger; position.py scores only {LEDGER_VARIANTS}")
    gold = row['gold_statuses']
    k = len(gold)
    ledger_variant = 'checklist' if variant in ('free', 'ledger') else variant
    parsed = parse_ledger(output, k) if variant == 'ledger' else None
    if parsed is not None:
        correct = sum(p == g for p, g in zip(parsed['statuses'], gold))
        base = [1, k, correct] + [0] * 11
    else:
        base = item_counts(row, output, ledger_variant)
        parsed = parse_output(output, k, ledger_variant)
        if variant in ('free', 'ledger') and parsed is None:
            final = item_counts(row, output, 'none')
            base[9], base[10] = final[9], final[10]
    pred = (['missing' if s == 'blocked' else s for s in parsed['statuses']]
            if parsed is not None else [None] * k)
    hit = [g == 'missing' and p == 'missing' for p, g in zip(pred, gold)]
    last_gold = int(gold[-1] == 'missing')
    earlier_gold = gold[:-1].count('missing')
    ok = int(parsed is not None)
    return [1, base[1], base[2], last_gold, int(hit[-1]), earlier_gold, sum(hit[:-1]),
            base[9], base[10], ok, base[1] * ok, base[2] * ok]


def ratio(v, num, den):
    return float(v[FIELDS.index(num)] / v[FIELDS.index(den)]) if v[FIELDS.index(den)] else None


def in_subset(row, subset):
    return subset == 'pooled' or row['twin'] == subset


def score_system(rows, outputs, variant, defined, ids, weights):
    """Point values, 95% percentile intervals and counts for one system."""
    import numpy as np
    positions = {key: j for j, key in enumerate(ids)}
    values = [row_counts(r, o, variant) for r, o in zip(rows, outputs)]
    metrics = {}
    for name, subset, num, den in METRICS:
        if not defined[name]:
            metrics[name] = {'value': None, 'ci95': [None, None]}
            continue
        grouped = np.zeros((len(ids), len(FIELDS)))
        for r, v in zip(rows, values):
            if in_subset(r, subset):
                grouped[positions[r['id']]] += v
        point = ratio(grouped.sum(axis=0), num, den)
        draws = [ratio(v, num, den) for v in weights @ grouped]
        valid = [d for d in draws if d is not None]
        ci = list(map(float, np.quantile(valid, [.025, .975]))) if valid else [None, None]
        metrics[name] = {'value': point, 'ci95': ci}
    deficient = [(r, v) for r, v in zip(rows, values) if r['twin'] == 'deficient']
    col = {f: FIELDS.index(f) for f in FIELDS}
    counts = {
        'n_complete': sum(r['twin'] == 'complete' for r in rows),
        'n_deficient': len(deficient),
        'recall_last_hop_items': sum(v[col['last_gold']] > 0 for _, v in deficient),
        'recall_last_hop_gold_missing_hops': sum(v[col['last_gold']] for _, v in deficient),
        'recall_earlier_hops_items': sum(v[col['earlier_gold']] > 0 for _, v in deficient),
        'recall_earlier_hops_gold_missing_hops': sum(v[col['earlier_gold']] for _, v in deficient),
        'format_failures': sum(parse_output(o, len(r['gold_statuses']),
                                            'checklist' if variant in ('free', 'ledger') else variant) is None
                               and (variant != 'ledger' or parse_ledger(o, len(r['gold_statuses'])) is None)
                               for r, o in zip(rows, outputs)),
    }
    return {'variant': variant, 'metrics': metrics, 'counts': counts}


def score_systems(systems, floors=False, resamples=1000, seed=0):
    """systems: list of (name, rows, variant). Floors use the first system's rows."""
    if not systems:
        raise ValueError('at least one --system is required')
    reference = {}
    for name, rows, variant in systems:
        if variant not in LEDGER_VARIANTS:
            raise ValueError(f"system {name!r}: variant {variant!r} has no ledger; "
                             f"position.py scores only {LEDGER_VARIANTS}")
        keys = set()
        for r in rows:
            missing = [k for k in REQUIRED_KEYS if k not in r]
            if missing:
                raise ValueError(f'system {name!r}: row {r.get("id")!r} lacks {missing}')
            key = (r['id'], r['twin'])
            if key in keys:
                raise ValueError(f'system {name!r}: duplicate row {key}')
            keys.add(key)
            gold = (r['gold_statuses'], r['answer'], r['answer_aliases'])
            if reference.setdefault(key, gold) != gold:
                raise ValueError(f'system {name!r}: row {key} disagrees with an earlier system on gold fields')
    # As score.score_rows: sorted unique question ids, one weight matrix shared by all systems.
    ids = sorted({key[0] for key in reference})
    weights = bootstrap_weights(len(ids), resamples, seed)
    all_defined = {m[0]: True for m in METRICS}
    result = {'bootstrap': {'unit': 'question_id', 'resamples': resamples, 'seed': seed,
                            'method': 'percentile; global paired id resampling then subgroup restriction'},
              'systems': {}}
    for name, rows, variant in systems:
        result['systems'][name] = dict(
            score_system(rows, [r['raw_output'] for r in rows], variant, all_defined, ids, weights),
            source=None)
    if floors:
        rows = systems[0][1]
        for floor in FLOORS:
            defined = dict(all_defined, answer_em_complete=False)
            # F2 reads the twin label, so its pooled accuracy is not reported.
            defined['hop_status_accuracy_pooled'] = floor != 'F2'
            result['systems'][floor] = dict(
                score_system(rows, [floor_output(r, floor) for r in rows], 'checklist', defined, ids, weights),
                source=f'floor_output(row, {floor!r}) on the rows of system {systems[0][0]!r}')
    return result


def cell(m):
    if m['value'] is None:
        return 'null'
    lo, hi = m['ci95']
    return f"{m['value']:.3f} [{lo:.3f}, {hi:.3f}]"


def markdown(result):
    names = [m[0] for m in METRICS]
    lines = ['# Position control', '',
             'MuSiQue-Full dev. Cells: point [95% percentile interval], paired question-id bootstrap, '
             f"{result['bootstrap']['resamples']} resamples, seed {result['bootstrap']['seed']}.", '',
             '| system | ' + ' | '.join(names + list(COUNTS)) + ' |',
             '|---|' + '---|' * (len(names) + len(COUNTS))]
    for name, system in result['systems'].items():
        cells = [cell(system['metrics'][m]) for m in names] + [str(system['counts'][c]) for c in COUNTS]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def parse_system(spec):
    name, sep, rest = spec.partition('=')
    path, sep2, variant = rest.rpartition(':')
    if not (name and sep and sep2 and path and variant):
        raise SystemExit(f'--system expects NAME=PATH:VARIANT, got {spec!r}')
    if variant not in LEDGER_VARIANTS:
        raise SystemExit(f"--system {name}: variant {variant!r} has no ledger; "
                         f"position.py scores only {', '.join(LEDGER_VARIANTS)}")
    return name, Path(path), variant


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', action='append', default=[], required=True, help='NAME=PATH:VARIANT')
    parser.add_argument('--floors', action='store_true', help='add floors F1 and F2 on the first system rows')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    specs = [parse_system(s) for s in args.system]
    if len({s[0] for s in specs}) != len(specs) or (args.floors and {s[0] for s in specs} & set(FLOORS)):
        raise SystemExit('system names must be unique and must not be F1 or F2 with --floors')
    systems = []
    for name, path, variant in specs:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        print(f'LOADED {name} {variant} {len(rows)} rows from {path}', flush=True)
        systems.append((name, rows, variant))
    result = score_systems(systems, floors=args.floors)
    for name, path, variant in specs:
        result['systems'][name]['source'] = str(path)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'position.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (args.out / 'position.md').write_text(markdown(result))
    print(f"POSITION_SCORED {len(result['systems'])} systems -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
