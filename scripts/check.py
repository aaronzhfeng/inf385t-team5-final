"""Mac-side acceptance check; only published derived outputs are required."""
from collections import Counter, defaultdict
import argparse
import json
import math
from pathlib import Path

from prepare import DATA_SHA256
from score import METRICS, floor_output, item_counts, parse_output, summarize


def check_rows(root):
    rows = [json.loads(line) for line in (root / 'b0_outputs.jsonl').read_text().splitlines()]
    assert len(rows) == 4834, f'expected 4834 rows, got {len(rows)}'
    assert len({(r['id'], r['twin']) for r in rows}) == 4834, 'duplicate (id,twin)'
    groups = defaultdict(set)
    for r in rows:
        groups[r['id']].add(r['twin'])
        assert len(r['gold_statuses']) == len(r['sub_questions'])
        assert set(r['gold_statuses']) <= {'settled', 'missing'}
        assert (r['gold_statuses'].count('missing') == 0) == (r['twin'] == 'complete')
        assert r['parsed_ledger'] == parse_output(r['raw_output'], len(r['gold_statuses']))
    assert len(groups) == 2417 and all(twins == {'complete', 'deficient'} for twins in groups.values())
    assert sum(r['twin'] == 'deficient' and r['gold_statuses'].count('missing') == 1 for r in rows) == 1219
    assert sum(len(r['gold_statuses']) for r in rows) == 12808
    assert sum(r['gold_statuses'].count('missing') for r in rows) == 3675
    print('PASS: 4834 unique outputs; 2417 paired ids; S1=1219; 12808 hops; 3675 missing hops')
    return rows


def check_structures(root=Path('results')):
    from structures import STRUCTURE_METRICS, FINAL_METRICS
    result = json.loads((root / 'structures.json').read_text())
    assert set(result['structures']) == {'checklist', 'none', 'tree'}
    assert result['bootstrap']['unit'] == 'question_id'
    assert result['bootstrap']['resamples'] == 1000 and result['bootstrap']['seed'] == 0
    expected_sizes = {'complete': [2417, 1252, 760, 405], 'deficient': [2417, 1252, 760, 405],
                      'S1': [1219, 750, 314, 155]}
    baseline = json.loads((root / 'metrics.json').read_text())
    assert result['rules'] == {'A': baseline['systems']['F1'], 'B': baseline['systems']['F2']}
    for variant, subsets in result['structures'].items():
        assert set(subsets) == set(expected_sizes)
        for subset, groups in subsets.items():
            assert set(groups) == {'all', '2', '3', '4'}
            for hops, group in groups.items():
                assert group['items'] == expected_sizes[subset][['all', '2', '3', '4'].index(hops)]
                assert set(group['metrics']) == set(STRUCTURE_METRICS)
                for metric, score in group['metrics'].items():
                    value, ci = score['value'], score['ci95']
                    assert len(ci) == 2
                    if value is None:
                        assert ci == [None, None]
                    else:
                        assert math.isfinite(value) and 0 <= value <= 1
                        assert all(isinstance(x, (int, float)) and math.isfinite(x) for x in ci)
                        assert 0 <= ci[0] <= ci[1] <= 1
                    na = (variant == 'none' and metric not in FINAL_METRICS or
                          metric in ('answer_em', 'answer_f1') and subset != 'complete' or
                          metric == 'blocked_usage_rate' and variant != 'tree' or
                          metric in ('missing_hop_recall', 'false_settled_rate') and subset == 'complete')
                    if na:
                        assert value is None
                    elif metric not in ('missing_hop_precision',):
                        assert value is not None, (variant, subset, hops, metric)
                    if variant == 'checklist' and metric in METRICS:
                        assert score == baseline['systems']['B0'][subset][hops]['metrics'][metric]
    for variant in ('none', 'tree'):
        smoke = json.loads((root / f'smoke_{variant}_stats.json').read_text())
        run = json.loads((root / f'run_{variant}_stats.json').read_text())
        assert smoke['items'] == 20 and smoke['parse_rate'] >= .8
        assert smoke['variant'] == run['variant'] == variant
        assert run['items'] == 4834 and run['shard_count'] == 6
        assert run['dataset_sha256'] == DATA_SHA256
        assert smoke['instruction_sha256'] == run['instruction_sha256']
        assert smoke['model_revision'] == run['model_revision']
        assert smoke['dataset_revision'] == run['dataset_revision']
        assert (root / f'smoke_{variant}.md').stat().st_size > 0
    examples = json.loads((root / 'tree_examples.json').read_text())
    assert isinstance(examples, list) and len(examples) <= 5
    assert len({r['id'] for r in examples}) == len(examples)
    for row in examples:
        assert row['twin'] == 'deficient' and row['gold_statuses'].count('missing') >= 2
        parsed = parse_output(row['raw_output'], len(row['gold_statuses']), 'tree')
        assert parsed == row['parsed_ledger'] and parsed is not None
        assert row['blocked_downstream_hops']
        assert all(parsed['statuses'][j - 1] == 'blocked' for j in row['blocked_downstream_hops'])
    assert (root / 'structures.md').stat().st_size > 0
    print('PASS: checklist/none/tree; 2417 complete + 2417 deficient each; S1=1219')
    print('PASS: all structure metrics and paired 1000-resample seed-0 intervals; none hop metrics NA')
    print('PASS: unchanged checklist and rules A/B; six shards; both smoke gates; tree examples; structures.md')


def check(root=Path('results'), require_outputs=False):
    rows = check_rows(root) if require_outputs else None
    expected_sizes = {'complete': [2417, 1252, 760, 405], 'deficient': [2417, 1252, 760, 405],
                      'S1': [1219, 750, 314, 155]}
    metrics = json.loads((root / 'metrics.json').read_text())
    assert metrics['bootstrap']['resamples'] == 1000 and metrics['bootstrap']['seed'] == 0
    assert metrics['bootstrap']['unit'] == 'question_id'
    assert set(metrics['systems']) == {'B0', 'F1', 'F2'}
    for name, subsets in metrics['systems'].items():
        assert set(subsets) == {'complete', 'deficient', 'S1'}
        for subset, hops_groups in subsets.items():
            assert set(hops_groups) == {'all', '2', '3', '4'}
            for hops, group in hops_groups.items():
                assert group['items'] == expected_sizes[subset][['all', '2', '3', '4'].index(hops)]
                if rows is not None:
                    selected = [r for r in rows if (r['twin'] == subset or subset == 'S1' and
                            r['twin'] == 'deficient' and r['gold_statuses'].count('missing') == 1)
                            and (hops == 'all' or len(r['gold_statuses']) == int(hops))]
                    assert group['items'] == len(selected)
                    counts = [item_counts(r, r['raw_output'] if name == 'B0' else floor_output(r, name)) for r in selected]
                    expected = summarize([sum(v) for v in zip(*counts)])
                assert set(group['metrics']) == set(METRICS)
                for metric, result in group['metrics'].items():
                    actual = result['value']
                    if rows is not None:
                        value = expected[metric]
                        if metric in ('answer_em', 'answer_f1') and (name != 'B0' or subset != 'complete'):
                            value = None
                        assert (actual is None and value is None) or (actual is not None and value is not None
                               and math.isclose(actual, value, abs_tol=1e-12)), (name, subset, hops, metric)
                    ci = result['ci95']
                    assert len(ci) == 2
                    if actual is None:
                        assert ci == [None, None]
                    else:
                        assert math.isfinite(actual) and 0 <= actual <= 1
                        assert all(isinstance(x, (int, float)) and math.isfinite(x) for x in ci)
                        assert 0 <= ci[0] <= ci[1] <= 1
    assert (root / 'summary.md').stat().st_size > 0
    assert (root / 'RUN.md').stat().st_size > 0
    assert (root / 'smoke.md').stat().st_size > 0
    smoke = json.loads((root / 'smoke_stats.json').read_text())
    run = json.loads((root / 'run_stats.json').read_text())
    assert smoke['items'] == 20 and smoke['parse_rate'] >= .8
    assert run['items'] == 4834 and run['dataset_sha256'] == DATA_SHA256
    assert smoke['instruction_sha256'] == run['instruction_sha256']
    examples = json.loads((root / 'example_candidates.json').read_text())
    assert isinstance(examples, list)
    assert len(examples) >= 5
    assert len({r['id'] for r in examples}) == len(examples)
    categories = Counter(r['category'] for r in examples)
    assert categories['false_settled'] <= 20 and categories['correct_missing'] <= 10
    for r in examples:
        assert r['gold_statuses'].count('missing') == 1
        j = r['gold_statuses'].index('missing')
        parsed = parse_output(r['raw_output'], len(r['gold_statuses']))
        assert parsed == r['parsed_ledger'] and parsed is not None
        assert (parsed['statuses'][j] == 'settled') == (r['category'] == 'false_settled')
    audit = json.loads((root / 'request_audit.json').read_text())
    assert audit['items'] == 4834
    assert len(audit['examples']['S1']) == len(audit['examples']['multi_gap']) == 4
    if rows is not None:
        indexed = {(r['id'], r['twin']): r for r in rows}
        for group in audit['examples'].values():
            for example in group:
                original = indexed[(example['id'], example['twin'])]
                assert example['raw_output'] == original['raw_output']
                assert example['gold_statuses'] == original['gold_statuses']
    for subset in ('complete', 'deficient', 'S1'):
        counts = audit['by_subset'][subset]
        assert counts['items'] == expected_sizes[subset][0]
        value = metrics['systems']['B0'][subset]['all']['metrics']['request_rate']['value']
        assert math.isclose(value, counts['parsed_request_count'] / counts['items'], abs_tol=1e-12)
    if rows is None:
        print('PASS: published artifact checks; full output-row validation is pod-only (--require-outputs)')
    print('PASS: B0/F1/F2, all 11 metrics, 3 subsets, 4 hop groups, 1000-resample seed-0 intervals')
    print(f'PASS: summary, RUN, smoke gate and {len(examples)} verified example candidates')
    print('PASS: raw request audit, 8 deficient samples and rescored request-rate agreement')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--require-outputs', action='store_true', help='pod-only full row and metric recomputation')
    parser.add_argument('--structures', action='store_true', help='check three-structure comparison artifacts')
    args = parser.parse_args()
    if args.structures:
        check_structures(args.results)
    else:
        check(args.results, require_outputs=args.require_outputs)
