"""Strict ledger parsing and dataset-native scoring (no model dependencies)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string


def parse_output(text, k, variant='checklist'):
    if variant == 'none':
        k = 0
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != k + 1:
        return None
    statuses, answers = [], []
    for j, line in enumerate(lines[:-1], 1):
        other = 'missing|blocked' if variant == 'tree' else 'missing'
        match = re.fullmatch(rf'{j}\. (?:settled: (\S.*)|{other})', line)
        if not match:
            return None
        answer = match.group(1)
        statuses.append('settled' if answer is not None else line.split('. ', 1)[1])
        answers.append(answer)
    match = re.fullmatch(r'(Final|Request): (\S.*)', lines[-1])
    if not match:
        return None
    # Normalization from the raw-output audit: requests can follow Final and an explanation.
    if match[1] == 'Final' and re.search(r'(?<!\w)Request:', match[2]):
        request = re.search(r'(?<!\w)Request: (\S.*)', match[2])
        if request is None:
            return None
        return dict(statuses=statuses, answers=answers, final_kind='Request', final_text=request[1])
    return dict(statuses=statuses, answers=answers, final_kind=match[1], final_text=match[2])


def normalize(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answer_scores(prediction, golds):
    pred = normalize(prediction)
    scores = []
    for gold in golds:
        target = normalize(gold)
        p, g = pred.split(), target.split()
        overlap = sum((Counter(p) & Counter(g)).values())
        f1 = (2 * overlap / (len(p) + len(g))) if p and g else float(p == g)
        scores.append((float(pred == target), f1))
    return max(x[0] for x in scores), max(x[1] for x in scores)


# Additive sufficient statistics, retaining item count for all item-level metrics.
FIELDS = ('items', 'hops', 'correct', 'gold_missing', 'pred_missing', 'true_missing',
          'false_settled', 'exact', 'final', 'request', 'em', 'f1', 'error', 'failed')
METRICS = ('hop_status_accuracy', 'missing_hop_recall', 'missing_hop_precision',
           'false_settled_rate', 'ledger_exact_rate', 'final_answer_rate', 'request_rate',
           'answer_em', 'answer_f1', 'progress_estimate_error', 'format_failure_rate')


def item_counts(row, output, variant='checklist'):
    gold = row['gold_statuses']
    k, missing = len(gold), gold.count('missing')
    parsed = parse_output(output, k, variant=variant)
    if parsed is None:
        # A format failure receives maximal error, including precision penalties.
        return [1, k, 0, missing, k, 0, missing, 0, 0, 0, 0, 0, 1, 1]
    pred = ['missing' if s == 'blocked' else s for s in parsed['statuses']]
    correct = sum(p == g for p, g in zip(pred, gold))
    tp = sum(p == g == 'missing' for p, g in zip(pred, gold))
    fp_settled = sum(p == 'settled' and g == 'missing' for p, g in zip(pred, gold))
    final, request = int(parsed['final_kind'] == 'Final'), int(parsed['final_kind'] == 'Request')
    em, f1 = answer_scores(parsed['final_text'], [row['answer']] + row['answer_aliases']) if final else (0, 0)
    if variant == 'none':
        return [1, 0, 0, 0, 0, 0, 0, 0, final, request, em, f1, 0, 0]
    error = abs(pred.count('settled') - gold.count('settled')) / k
    return [1, k, correct, missing, pred.count('missing'), tp, fp_settled,
            int(correct == k), final, request, em, f1, error, 0]


def summarize(counts):
    c = dict(zip(FIELDS, counts))
    def ratio(a, b):
        return float(c[a] / c[b]) if c[b] else None
    return dict(zip(METRICS, [
        ratio('correct', 'hops'), ratio('true_missing', 'gold_missing'),
        ratio('true_missing', 'pred_missing'), ratio('false_settled', 'gold_missing'),
        ratio('exact', 'items'), ratio('final', 'items'), ratio('request', 'items'),
        ratio('em', 'items'), ratio('f1', 'items'), ratio('error', 'items'),
        ratio('failed', 'items')]))


def floor_output(row, name):
    k = len(row['gold_statuses'])
    status = ['settled'] * k
    if name == 'F2' and row['twin'] == 'deficient':
        status[-1] = 'missing'
    ledger = [f'{j}. missing' if s == 'missing' else f'{j}. settled: FLOOR'
              for j, s in enumerate(status, 1)]
    return '\n'.join(ledger + ['Request: FLOOR?' if 'missing' in status else 'Final: FLOOR'])


def bootstrap_weights(count, resamples=1000, seed=0):
    """Question-id resample counts: one row per resample, one column per sorted unique id."""
    import numpy as np
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(count, size=count), minlength=count)
                     for _ in range(resamples)])


def score_rows(rows, resamples=1000, seed=0):
    import numpy as np
    ids = sorted({r['id'] for r in rows})
    positions = {key: j for j, key in enumerate(ids)}
    # The same question-id sample is shared across twins, subgroups, and systems.
    weights = bootstrap_weights(len(ids), resamples, seed)
    results = {}
    for name in ('B0', 'F1', 'F2'):
        results[name] = {}
        values = [item_counts(r, r['raw_output'] if name == 'B0' else floor_output(r, name)) for r in rows]
        for subset in ('complete', 'deficient', 'S1'):
            results[name][subset] = {}
            for hops in ('all', '2', '3', '4'):
                selected = [i for i, r in enumerate(rows)
                            if (r['twin'] == subset or subset == 'S1' and r['twin'] == 'deficient'
                                and r['gold_statuses'].count('missing') == 1)
                            and (hops == 'all' or len(r['gold_statuses']) == int(hops))]
                grouped = np.zeros((len(ids), len(FIELDS)))
                for i in selected:
                    grouped[positions[rows[i]['id']]] += values[i]
                point = summarize(grouped.sum(axis=0))
                draws = [summarize(v) for v in weights @ grouped]
                metrics = {}
                for metric in METRICS:
                    # Answer quality is undefined for status-only floors and deficient items.
                    defined = not (metric in ('answer_em', 'answer_f1') and (name != 'B0' or subset != 'complete'))
                    valid = [v[metric] for v in draws if v[metric] is not None] if defined else []
                    interval = list(map(float, np.quantile(valid, [.025, .975]))) if valid else [None, None]
                    metrics[metric] = {'value': point[metric] if defined else None, 'ci95': interval}
                results[name][subset][hops] = {'items': len(selected), 'metrics': metrics}
    return {'bootstrap': {'unit': 'question_id', 'resamples': resamples, 'seed': seed,
                          'method': 'percentile; global paired id resampling then subgroup restriction'},
            'systems': results}


def write_results(rows, out):
    out = Path(out)
    metrics = score_rows(rows)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
    lines = ['# B0 MuSiQue-Full dev ledger results', '',
             'Intervals are paired question-id bootstrap 95% percentile intervals (1,000 resamples, seed 0).',
             'Undefined ratios and status-only floor answer scores are `NA`. All rates use [0,1].', '']
    for name, subsets in metrics['systems'].items():
        lines += [f'## {name}', '', '| subset | hops | n | ' + ' | '.join(METRICS) + ' |',
                  '|---|---|---|' + '---|' * len(METRICS)]
        for subset, groups in subsets.items():
            for hops, group in groups.items():
                cells = []
                for m in group['metrics'].values():
                    cells.append('NA' if m['value'] is None else
                                 f"{m['value']:.4f} [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]")
                lines.append(f"| {subset} | {hops} | {group['items']} | " + ' | '.join(cells) + ' |')
        lines.append('')
    (out / 'summary.md').write_text('\n'.join(lines))
    examples = []
    for category, limit in [('false_settled', 20), ('correct_missing', 10)]:
        candidates = []
        for r in rows:
            if r['twin'] != 'deficient' or r['gold_statuses'].count('missing') != 1:
                continue
            parsed = parse_output(r['raw_output'], len(r['gold_statuses']))
            if parsed is None:
                continue
            j = r['gold_statuses'].index('missing')
            if (parsed['statuses'][j] == 'settled') != (category == 'false_settled'):
                continue
            candidates.append(dict(category=category, id=r['id'], question=r['question'],
                                   sub_questions=r['sub_questions'], gold_statuses=r['gold_statuses'],
                                   raw_output=r['raw_output'], parsed_ledger=parsed,
                                   paragraph_titles=r['paragraph_titles']))
        examples.extend(candidates[:limit])
    (out / 'example_candidates.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in examples))
    (out / 'example_candidates.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2) + '\n')
    print(f'SCORED {len(rows)} rows; {len(examples)} example candidates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('results'))
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.results / 'b0_outputs.jsonl').read_text().splitlines()]
    write_results(rows, args.results)
