"""C4 settled-answer scoring and C7 request outcomes for every system in the eval manifest.

C4 (systems whose scorevar has a ledger: checklist, tree, ledger): per gold hop, the predicted status and
answer against question_decomposition[j].answer (plus answer_aliases at the last hop), EM after
score.normalize and token F1 >= 0.5.
C7 (all systems): per twin, the outcome Request / Final / failure, hit and false-alarm rates, balanced
accuracy, and the hop that each Request on a deficient twin targets.
Parsing follows position.py. Intervals: paired question-id bootstrap, 95% percentile.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from position import parse_ledger  # noqa: E402
from score import answer_scores, bootstrap_weights, parse_output  # noqa: E402

C4_VARIANTS = ('checklist', 'tree', 'ledger')
ALL_VARIANTS = ('checklist', 'tree', 'free', 'ledger')
TWINS = ('complete', 'deficient')
POSITIONS = ('last', 'earlier')
# C4 per-cell additive counts. gs = gold settled hop, gm = gold missing hop.
C4_FIELDS = ('gs', 'gs_settled_right_em', 'gs_settled_wrong_em', 'gs_settled_right_f1',
             'gs_settled_wrong_f1', 'gs_pred_missing', 'gs_unparsed',
             'gm', 'gm_pred_settled', 'gm_pred_missing', 'gm_unparsed')
# (metric, numerator, denominator)
C4_METRICS = (
    ('settled_and_right_em', 'gs_settled_right_em', 'gs'),
    ('settled_but_wrong_em', 'gs_settled_wrong_em', 'gs'),
    ('settled_and_right_f1', 'gs_settled_right_f1', 'gs'),
    ('settled_but_wrong_f1', 'gs_settled_wrong_f1', 'gs'),
    ('missing_but_present', 'gs_pred_missing', 'gs'),
    ('unparsed_gold_settled', 'gs_unparsed', 'gs'),
    ('overclaim_absent', 'gm_pred_settled', 'gm'),
    ('missing_on_absent', 'gm_pred_missing', 'gm'),
    ('unparsed_gold_missing', 'gm_unparsed', 'gm'),
)
# Hop groups: (name, cells as (twin, position)).
C4_GROUPS = (
    ('all', [(t, p) for t in TWINS for p in POSITIONS]),
    ('last', [(t, 'last') for t in TWINS]),
    ('earlier', [(t, 'earlier') for t in TWINS]),
    ('complete', [('complete', p) for p in POSITIONS]),
    ('deficient', [('deficient', p) for p in POSITIONS]),
    ('complete_last', [('complete', 'last')]),
    ('complete_earlier', [('complete', 'earlier')]),
    ('deficient_last', [('deficient', 'last')]),
    ('deficient_earlier', [('deficient', 'earlier')]),
)
REPORT_C4_GROUPS = ('all', 'last', 'earlier', 'complete', 'deficient')
TARGET_FORMS = ('raw', 'sub', 'max')
C7_FIELDS = (('c_items', 'c_request', 'c_final', 'c_failure', 'c_ledger_no_final',
              'd_items', 'd_request', 'd_final', 'd_failure', 'd_ledger_no_final')
             + tuple(f'tgt_{form}_{kind}' for form in TARGET_FORMS for kind in ('first_missing', 'none')))
C7_METRICS = (
    ('hit_rate', 'd_request', 'd_items'),
    ('false_alarm_rate', 'c_request', 'c_items'),
    ('balanced_accuracy', None, None),
    ('final_rate_deficient', 'd_final', 'd_items'),
    ('final_rate_complete', 'c_final', 'c_items'),
    ('failure_rate_deficient', 'd_failure', 'd_items'),
    ('failure_rate_complete', 'c_failure', 'c_items'),
) + tuple((f'target_first_missing_{form}', f'tgt_{form}_first_missing', 'd_request') for form in TARGET_FORMS) \
  + tuple((f'target_none_{form}', f'tgt_{form}_none', 'd_request') for form in TARGET_FORMS)


def ledger_parse(output, k, variant):
    """Statuses (blocked -> missing) and answers, parsed as position.row_counts does; None on failure."""
    if variant not in ALL_VARIANTS:
        raise ValueError(f'unknown scorevar {variant!r}')
    parsed = parse_ledger(output, k) if variant == 'ledger' else None
    if parsed is None:
        parsed = parse_output(output, k, 'checklist' if variant in ('free', 'ledger') else variant)
    if parsed is None:
        return None
    return dict(statuses=['missing' if s == 'blocked' else s for s in parsed['statuses']],
                answers=parsed['answers'])


def outcome(output, k, variant):
    """(kind, text, ledger_no_final). kind is 'Request', 'Final' or 'failure'.

    As position.row_counts: 'ledger' first reads an output of exactly k valid ledger lines (no final line,
    so kind 'failure'); 'free' and 'ledger' then parse as checklist, and else as the one-line 'none' format.
    """
    if variant not in ALL_VARIANTS:
        raise ValueError(f'unknown scorevar {variant!r}')
    if variant == 'ledger' and parse_ledger(output, k) is not None:
        return 'failure', None, True
    parsed = parse_output(output, k, 'checklist' if variant in ('free', 'ledger') else variant)
    if parsed is None and variant in ('free', 'ledger'):
        parsed = parse_output(output, k, 'none')
    if parsed is None:
        return 'failure', None, False
    return parsed['final_kind'], parsed['final_text'], False


def hop_golds(item):
    """Gold answer list per hop: decomposition answer, plus the item's answer_aliases at the last hop."""
    qd = item['question_decomposition']
    return [[q['answer']] + (list(item['answer_aliases']) if j == len(qd) - 1 else []) for j, q in enumerate(qd)]


def c4_counts(row, item, variant):
    """{(position): count vector} for one row. A format failure counts every hop as unparsed."""
    gold = row['gold_statuses']
    k = len(gold)
    parsed = ledger_parse(row['raw_output'], k, variant)
    golds = hop_golds(item)
    out = {p: [0] * len(C4_FIELDS) for p in POSITIONS}
    col = {f: i for i, f in enumerate(C4_FIELDS)}
    for j, g in enumerate(gold):
        v = out['last' if j == k - 1 else 'earlier']
        pred = None if parsed is None else parsed['statuses'][j]
        if g == 'settled':
            v[col['gs']] += 1
            if pred is None:
                v[col['gs_unparsed']] += 1
            elif pred == 'missing':
                v[col['gs_pred_missing']] += 1
            else:
                em, f1 = answer_scores(parsed['answers'][j], golds[j])
                v[col['gs_settled_right_em' if em == 1 else 'gs_settled_wrong_em']] += 1
                v[col['gs_settled_right_f1' if f1 >= 0.5 else 'gs_settled_wrong_f1']] += 1
        else:
            v[col['gm']] += 1
            v[col[{None: 'gm_unparsed', 'missing': 'gm_pred_missing', 'settled': 'gm_pred_settled'}[pred]]] += 1
    return out


def substitute(question, answers):
    """Replace each #k with hop k's gold answer."""
    return re.sub(r'#(\d+)', lambda m: answers[int(m[1]) - 1] if 1 <= int(m[1]) <= len(answers) else m[0],
                  question)


def request_target(text, sub_questions, answers):
    """{form: target hop index (0-based) or None}. Target = argmax token F1, ties -> lowest hop, F1 0 -> None.

    Forms: raw sub-question, sub-question with #k substituted, and the larger F1 of the two.
    Own operationalization.
    """
    raw = [answer_scores(text, [q])[1] for q in sub_questions]
    sub = [answer_scores(text, [substitute(q, answers)])[1] for q in sub_questions]
    scores = {'raw': raw, 'sub': sub, 'max': [max(a, b) for a, b in zip(raw, sub)]}
    result = {}
    for form, f1 in scores.items():
        best = max(f1)
        result[form] = None if best == 0 else f1.index(best)
    return result


def c7_counts(row, item, variant):
    gold = row['gold_statuses']
    kind, text, no_final = outcome(row['raw_output'], len(gold), variant)
    v = dict.fromkeys(C7_FIELDS, 0)
    t = 'c' if row['twin'] == 'complete' else 'd'
    v[f'{t}_items'] = 1
    v[f'{t}_{kind.lower()}'] = 1
    v[f'{t}_ledger_no_final'] = int(no_final)
    if t == 'd' and kind == 'Request':
        first_missing = gold.index('missing')
        answers = [q['answer'] for q in item['question_decomposition']]
        for form, target in request_target(text, row['sub_questions'], answers).items():
            v[f'tgt_{form}_first_missing'] = int(target == first_missing)
            v[f'tgt_{form}_none'] = int(target is None)
    return [v[f] for f in C7_FIELDS]


def interval(np, point, draws):
    valid = draws[~np.isnan(draws)]
    ci = list(map(float, np.quantile(valid, [.025, .975]))) if valid.size else [None, None]
    return {'value': None if np.isnan(point) else float(point), 'ci95': ci}


def ratio(np, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def c4_system(np, rows, items, variant, positions, weights):
    cells = {(t, p): np.zeros((len(positions), len(C4_FIELDS))) for t in TWINS for p in POSITIONS}
    for r in rows:
        for p, v in c4_counts(r, items[(r['id'], r['twin'])], variant).items():
            cells[(r['twin'], p)][positions[r['id']]] += v
    groups = {}
    for name, members in C4_GROUPS:
        grouped = sum(cells[c] for c in members)
        total, draws = grouped.sum(axis=0), weights @ grouped
        idx = {f: i for i, f in enumerate(C4_FIELDS)}
        metrics = {m: interval(np, ratio(np, total[idx[a]], total[idx[b]]), ratio(np, draws[:, idx[a]], draws[:, idx[b]]))
                   for m, a, b in C4_METRICS}
        groups[name] = {'metrics': metrics, 'counts': {f: int(total[idx[f]]) for f in C4_FIELDS}}
    return groups


def c7_system(np, rows, items, variant, positions, weights):
    grouped = np.zeros((len(positions), len(C7_FIELDS)))
    for r in rows:
        grouped[positions[r['id']]] += c7_counts(r, items[(r['id'], r['twin'])], variant)
    total, draws = grouped.sum(axis=0), weights @ grouped
    idx = {f: i for i, f in enumerate(C7_FIELDS)}

    def value(vec, m, a, b):
        if m == 'balanced_accuracy':
            return (ratio(np, vec[..., idx['d_request']], vec[..., idx['d_items']])
                    + 1 - ratio(np, vec[..., idx['c_request']], vec[..., idx['c_items']])) / 2
        return ratio(np, vec[..., idx[a]], vec[..., idx[b]])
    metrics = {m: interval(np, value(total, m, a, b), value(draws, m, a, b)) for m, a, b in C7_METRICS}
    return {'metrics': metrics, 'counts': {f: int(total[idx[f]]) for f in C7_FIELDS}}


def validate(name, rows, items):
    keys = set()
    for r in rows:
        key = (r['id'], r['twin'])
        if key in keys:
            raise ValueError(f'{name}: duplicate row {key}')
        keys.add(key)
        item = items.get(key)
        if item is None:
            raise ValueError(f'{name}: row {key} not in dev data')
        qd = item['question_decomposition']
        gold = ['settled' if item['answerable'] or q['paragraph_support_idx'] is not None else 'missing' for q in qd]
        if r['gold_statuses'] != gold or r['sub_questions'] != [q['question'] for q in qd]:
            raise ValueError(f'{name}: row {key} disagrees with dev data')
    if keys != set(items):
        raise ValueError(f'{name}: {len(keys)} rows, dev data has {len(items)} items')


def score_all(systems, data, resamples=1000, seed=0):
    """systems: list of (name, rows, variant); data: dev items. One weight matrix for all systems."""
    import numpy as np
    items = {(d['id'], 'complete' if d['answerable'] else 'deficient'): d for d in data}
    ids = sorted({key[0] for key in items})
    positions = {key: j for j, key in enumerate(ids)}
    weights = bootstrap_weights(len(ids), resamples, seed)
    result = {'bootstrap': {'unit': 'question_id', 'ids': len(ids), 'resamples': resamples, 'seed': seed,
                            'method': 'percentile; global paired id resampling then subgroup restriction'},
              'c4': {}, 'c7': {}}
    for name, rows, variant in systems:
        validate(name, rows, items)
        if variant in C4_VARIANTS:
            result['c4'][name] = dict(variant=variant, groups=c4_system(np, rows, items, variant, positions, weights))
        result['c7'][name] = dict(variant=variant, **c7_system(np, rows, items, variant, positions, weights))
    return result


def cell(m):
    if m['value'] is None:
        return 'null'
    lo, hi = m['ci95']
    return f"{m['value']:.3f} [{lo:.3f}, {hi:.3f}]"


def markdown(result, controls, run_ids):
    b = result['bootstrap']
    lines = ['# C4 settled-answer scoring and C7 request outcomes', '',
             f"MuSiQue-Full dev, {b['ids']} question ids. Cells: point [95% percentile interval], paired "
             f"question-id bootstrap, {b['resamples']} resamples, seed {b['seed']}.",
             'Parsing per system scorevar as in position.py (tree: blocked counts as missing).', '',
             'rx run ids: ' + ', '.join(f'`{r}`' for r in run_ids), '',
             '## Positive control', '',
             '| system | request rate on complete twins (this script) | position.py rerun | recorded position.json |',
             '|---|---|---|---|']
    for name, mine, ref, recorded in controls:
        lines.append(f'| {name} | {mine:.6f} | {ref:.6f} | {recorded:.6f} |')
    lines += ['', '## Definitions', '',
              '- C4 hop answer: EM after score.normalize against question_decomposition[j].answer, plus '
              'answer_aliases at the last hop. The F1 columns use token F1 >= 0.5 instead of EM.',
              '- C4 shares of gold-settled hops: settled_and_right, settled_but_wrong, missing_but_present, '
              'unparsed (format failure). These four sum to 1.',
              '- C4 shares of gold-missing hops: overclaim_absent (predicted settled), missing_on_absent, '
              'unparsed. These three sum to 1. Complete twins have no gold-missing hops (null).',
              '- C4 counts a format-failure output as unparsed on every hop (own operationalization, '
              'consistent with position.py denominators).',
              '- C7 outcome: Request or Final from the parsed final line; failure when the output does not parse. '
              'For scorevar ledger, an output of exactly k valid ledger lines and no final line is a failure '
              '(count in the JSON as *_ledger_no_final). Own operationalization.',
              '- C7 hit rate = Request share on deficient twins; false-alarm rate = Request share on complete '
              'twins; balanced accuracy = (hit + 1 - false alarm) / 2.',
              '- C7 request targeting is the own operationalization: token F1 after score.normalize '
              'between the request text and each hop sub-question; target = argmax F1, ties to the lowest hop, '
              'F1 0 = none. Forms: raw sub-question; sub = each #k replaced by hop k\'s gold answer; max = the '
              'larger of the two F1 values per hop. Denominator: Requests on deficient twins.',
              '- JSON (answers.json) also holds the C4 cross cells complete_last, complete_earlier, '
              'deficient_last, deficient_earlier and every count.', '']
    c4_cols = [m[0] for m in C4_METRICS]
    lines += ['## C4 settled-answer scoring', '']
    for group in REPORT_C4_GROUPS:
        lines += [f'### Hops: {group}', '',
                  '| system | variant | gold settled hops | gold missing hops | ' + ' | '.join(c4_cols) + ' |',
                  '|---|---|---|---|' + '---|' * len(c4_cols)]
        for name, s in result['c4'].items():
            g = s['groups'][group]
            lines.append(f"| {name} | {s['variant']} | {g['counts']['gs']} | {g['counts']['gm']} | "
                         + ' | '.join(cell(g['metrics'][m]) for m in c4_cols) + ' |')
        lines.append('')
    c7_cols = [m[0] for m in C7_METRICS]
    lines += ['## C7 request outcomes', '',
              '| system | variant | n complete | n deficient | requests on deficient | '
              + ' | '.join(c7_cols) + ' |',
              '|---|---|---|---|---|' + '---|' * len(c7_cols)]
    for name, s in result['c7'].items():
        c = s['counts']
        lines.append(f"| {name} | {s['variant']} | {c['c_items']} | {c['d_items']} | {c['d_request']} | "
                     + ' | '.join(cell(s['metrics'][m]) for m in c7_cols) + ' |')
    return '\n'.join(lines) + '\n'


def read_manifest(path):
    lines = [line.split('\t') for line in Path(path).read_text().splitlines() if line.strip()]
    header = lines[0]
    return [dict(zip(header, line)) for line in lines[1:]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('inputs/evals_manifest.tsv'))
    parser.add_argument('--dev', type=Path, default=Path('inputs/dev.json'))
    parser.add_argument('--control', action='append', default=[],
                        help='NAME=VALUE: the recorded position.py request_rate_complete for system NAME')
    parser.add_argument('--run-id', action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    from prepare import load_data
    data = load_data(json.loads(args.dev.read_text())['data_path'])
    systems = []
    for entry in read_manifest(args.manifest):
        name = f"{entry['name']}/{entry['setting']}"
        rows = [json.loads(line) for line in Path(entry['path_on_build0']).read_text().splitlines() if line.strip()]
        print(f"LOADED {name} {entry['scorevar']} {len(rows)} rows", flush=True)
        systems.append((name, rows, entry['scorevar']))
    if len({s[0] for s in systems}) != len(systems):
        raise SystemExit('system names are not unique')
    result = score_all(systems, data)
    controls = []
    # Positive control: position.py rerun on the same rows, and the recorded value given by --control.
    from position import score_systems
    by_name = {s[0]: s for s in systems}
    for spec in args.control:
        name, _, recorded = spec.partition('=')
        ref = score_systems([by_name[name]])['systems'][name]['metrics']['request_rate_complete']['value']
        c = result['c7'][name]['counts']
        mine = c['c_request'] / c['c_items']
        controls.append((name, mine, ref, float(recorded)))
        print(f'CONTROL {name} mine={mine:.6f} position_py={ref:.6f} recorded={float(recorded):.6f}', flush=True)
        if abs(mine - ref) > 1e-12 or abs(mine - float(recorded)) > 1e-9:
            raise SystemExit(f'CONTROL_FAIL {name}')
    result['positive_control'] = [dict(system=n, request_rate_complete=m, position_py_rerun=r, recorded=v)
                                  for n, m, r, v in controls]
    run_ids = args.run_id or [Path(os.environ.get('RX_RUN_DIR', 'unknown')).name]
    result['rx_run_ids'] = run_ids
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'answers.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (args.out / 'REPORT.md').write_text(markdown(result, controls, run_ids))
    print(f"ANSWERS_SCORED c4={len(result['c4'])} c7={len(result['c7'])} -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
