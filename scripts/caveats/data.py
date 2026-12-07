"""Caveat unit c-data: C2 selection table, C3 identical statuses, C15 lexical-overlap ledger floor.

C2: rule A, B and C acceptance on train outside the validation slice, by twin, gap shape and hop count.
C3: sft_B and rft_B targets compared row by row with score.parse_output.
C15: a label-free lexical-overlap ledger. tau is chosen on the train validation slice only.
The dev outputs are scored by an unchanged position.py in a subprocess.
"""
import argparse
from collections import Counter
import glob
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

from build_data import accepted, twin_of  # noqa: E402
from prepare import load_data, output_row  # noqa: E402
from score import normalize, parse_output  # noqa: E402
from split import load_val_ids  # noqa: E402

RULES = ('A', 'B', 'C')
SHAPES = ('last-only', 'single-gap earlier', 'partial multi-gap', 'all-missing')
HOPS = (2, 3, 4)
TAUS = tuple(round(0.05 * i, 2) for i in range(1, 20))
# Own operationalization: a fixed English function-word list (the list of the earlier lexical probe).
STOPWORDS = frozenset(
    'a an the of in on at to for from by with and or is was were are be been who what when where which why '
    'how whose whom did does do that this as it its his her their one name same also has have had than into s'
    .split())
REF = re.compile(r'#\d+')


def gold_statuses(item):
    return output_row(item, '')['gold_statuses']


def gap_shape(statuses):
    """Gap shape of a status list: none, last-only, single-gap earlier, partial multi-gap or all-missing."""
    missing = [s == 'missing' for s in statuses]
    n = sum(missing)
    if n == 0:
        return 'none'
    if n == len(missing):
        return 'all-missing'
    if n == 1:
        return 'last-only' if missing[-1] else 'single-gap earlier'
    return 'partial multi-gap'


# ---------------------------------------------------------------- C2

def recompute_accepted(pool, outputs, rule):
    """Accepted [id, twin] keys, as build_data.build selects them from U1 generation rows."""
    by_key = {}
    for out in outputs:
        key = (out['id'], out['twin'])
        assert key not in by_key, f'duplicate output row {key}'
        by_key[key] = out
    keys = set()
    for it in pool:
        out = by_key.get((it['id'], twin_of(it)))
        if out is not None and accepted(output_row(it, out['raw_output']), rule):
            keys.add((it['id'], twin_of(it)))
    return keys


def frac(num, den):
    return dict(accepted=num, pool=den, share=num / den if den else None)


def c2(items, val, accepted_keys):
    """accepted_keys: {rule: set of (id, twin)}. Pool: train items outside the validation slice."""
    val = set(val)
    pool = [it for it in items if it['id'] not in val]
    info = [((it['id'], twin_of(it)), twin_of(it), gap_shape(gold_statuses(it)),
             len(it['question_decomposition'])) for it in pool]
    pool_keys = {key for key, _, _, _ in info}
    result = {'pool_items': len(pool), 'val_pairs': len(val), 'rules': {}}
    for rule, keys in accepted_keys.items():
        outside = keys - pool_keys
        r = {'accepted_items': len(keys), 'accepted_outside_pool': len(outside)}

        def count(pred):
            sel = [key for key, twin, shape, k in info if pred(twin, shape, k)]
            return frac(sum(key in keys for key in sel), len(sel))
        r['by_twin'] = {t: count(lambda tw, s, k, t=t: tw == t) for t in ('complete', 'deficient')}
        r['by_shape'] = {s0: count(lambda tw, s, k, s0=s0: s == s0) for s0 in SHAPES}
        r['by_twin_hops'] = {t: {str(h): count(lambda tw, s, k, t=t, h=h: tw == t and k == h) for h in HOPS}
                             for t in ('complete', 'deficient')}
        r['by_shape_hops'] = {s0: {str(h): count(lambda tw, s, k, s0=s0, h=h: s == s0 and k == h) for h in HOPS}
                              for s0 in SHAPES}
        pairs = Counter()
        for pid in dict.fromkeys(key[0] for key in pool_keys):
            c, d = (pid, 'complete') in keys, (pid, 'deficient') in keys
            pairs['both' if c and d else 'complete only' if c else 'deficient only' if d else 'neither'] += 1
        r['pairs'] = {k: pairs[k] for k in ('both', 'complete only', 'deficient only', 'neither')}
        result['rules'][rule] = r
    return result


# ---------------------------------------------------------------- C3

def c3(sft_rows, rft_rows):
    """Row-by-row comparison of two target sets keyed by (id, twin)."""
    sft = {(r['id'], r['twin']): r for r in sft_rows}
    rft = {(r['id'], r['twin']): r for r in rft_rows}
    assert len(sft) == len(sft_rows) and len(rft) == len(rft_rows), 'duplicate (id, twin) rows'
    assert set(sft) == set(rft), 'the two files hold different (id, twin) keys'
    fields = ('rows', 'parsed_both', 'statuses_equal', 'ledger_equal', 'ledger_lines_bytes_equal',
              'final_kind_equal', 'final_text_equal', 'target_bytes_equal', 'statuses_equal_gold_sft', 'statuses_equal_gold_rft')
    out = {t: dict.fromkeys(fields, 0) for t in ('complete', 'deficient', 'all')}
    for key in sorted(sft):
        a, b = sft[key], rft[key]
        assert a['gold_statuses'] == b['gold_statuses'], f'gold statuses differ for {key}'
        k = len(a['gold_statuses'])
        pa, pb = parse_output(a['target'], k), parse_output(b['target'], k)
        row = dict(rows=1, parsed_both=int(pa is not None and pb is not None),
                   target_bytes_equal=int(a['target'] == b['target']))
        both = pa is not None and pb is not None
        row['statuses_equal'] = int(both and pa['statuses'] == pb['statuses'])
        row['ledger_equal'] = int(both and pa['statuses'] == pb['statuses'] and pa['answers'] == pb['answers'])
        # The first k lines of each target, compared as raw bytes (no strip).
        row['ledger_lines_bytes_equal'] = int(a['target'].split('\n')[:k] == b['target'].split('\n')[:k])
        row['final_kind_equal'] = int(both and pa['final_kind'] == pb['final_kind'])
        row['final_text_equal'] = int(both and pa['final_text'] == pb['final_text'])
        row['statuses_equal_gold_sft'] = int(pa is not None and pa['statuses'] == a['gold_statuses'])
        row['statuses_equal_gold_rft'] = int(pb is not None and pb['statuses'] == b['gold_statuses'])
        for t in (key[1], 'all'):
            for f in fields:
                out[t][f] += row[f]
    return out


# ---------------------------------------------------------------- C15

def content_tokens(sub_question):
    """normalize(sub-question) tokens, with #k markers removed first and stopwords dropped."""
    return set(normalize(REF.sub(' ', sub_question)).split()) - STOPWORDS


def hop_overlaps(item):
    """Per hop: max over paragraphs of |content tokens in paragraph title+text| / |content tokens|.

    Own operationalization: a hop with no content tokens has overlap 1.0.
    """
    paragraphs = [set(normalize(p['title'] + ' ' + p['paragraph_text']).split()) for p in item['paragraphs']]
    values = []
    for q in item['question_decomposition']:
        tokens = content_tokens(q['question'])
        values.append(max(len(tokens & p) / len(tokens) for p in paragraphs) if tokens else 1.0)
    return values


def lexical_statuses(overlaps, tau):
    return ['settled' if v >= tau else 'missing' for v in overlaps]


def lexical_output(statuses):
    lines = [f'{j}. settled: LEX' if s == 'settled' else f'{j}. missing' for j, s in enumerate(statuses, 1)]
    return '\n'.join(lines + ['Request: LEX?' if 'missing' in statuses else 'Final: LEX'])


def hop_accuracy(items, overlaps, tau):
    """Pooled, complete and deficient hop status accuracy, and the request rate on complete items."""
    c = Counter()
    for it, ov in zip(items, overlaps):
        gold, pred = gold_statuses(it), lexical_statuses(ov, tau)
        right = sum(p == g for p, g in zip(pred, gold))
        twin = twin_of(it)
        c['hops'] += len(gold)
        c['correct'] += right
        c[twin + '_hops'] += len(gold)
        c[twin + '_correct'] += right
        if twin == 'complete':
            c['complete_items'] += 1
            c['complete_request'] += 'missing' in pred
    return dict(tau=tau, pooled=c['correct'] / c['hops'],
                complete=c['complete_correct'] / c['complete_hops'],
                deficient=c['deficient_correct'] / c['deficient_hops'],
                request_rate_complete=c['complete_request'] / c['complete_items'])


def choose_tau(items, overlaps, taus=TAUS):
    """The grid tau with the highest pooled hop accuracy. A tie goes to the smallest tau."""
    curve = [hop_accuracy(items, overlaps, t) for t in taus]
    best = max(curve, key=lambda r: (r['pooled'], -r['tau']))
    return best['tau'], curve


def dev_rows(items, overlaps, tau):
    rows = []
    for it, ov in zip(items, overlaps):
        r = output_row(it, lexical_output(lexical_statuses(ov, tau)))
        rows.append({k: r[k] for k in ('id', 'twin', 'gold_statuses', 'raw_output', 'answer', 'answer_aliases')})
    return rows


# ---------------------------------------------------------------- report

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(x):
    return 'NA' if x is None else f'{x:.3f}'


def cell(d):
    return f"{d['accepted']:,} / {d['pool']:,} = {fmt(d['share'])}"


def report(res):
    L = ['# Caveat unit c-data: C2, C3, C15', '',
         'Values only. Inputs, rx run ids and commands are in `c_data.json` and at the end of this file.', '']
    pc = res['positive_control']
    L += ['## Positive control', '',
          '| check | value | expected | equal |', '|---|---|---|---|']
    for name, v in pc['checks'].items():
        L.append(f"| {name} | {v['value']} | {v['expected']} | {v['equal']} |")
    L.append('')
    c = res['c2']
    L += ['## C2. Acceptance on train outside the validation slice', '',
          f"Pool: {c['pool_items']:,} train items ({c['val_pairs']} validation pairs removed). "
          'Cells: accepted / pool = share.', '',
          'Gap shape (own operationalization, deficient twins): last-only = only the last hop missing; '
          'single-gap earlier = exactly one missing hop, not the last; partial multi-gap = two or more '
          'missing hops, not all; all-missing = every hop missing.', '',
          '### By twin', '', '| rule | complete | deficient |', '|---|---|---|']
    for rule, r in c['rules'].items():
        L.append(f"| {rule} | {cell(r['by_twin']['complete'])} | {cell(r['by_twin']['deficient'])} |")
    L += ['', '### By gap shape (deficient twins)', '', '| rule | ' + ' | '.join(SHAPES) + ' |',
          '|---|' + '---|' * len(SHAPES)]
    for rule, r in c['rules'].items():
        L.append(f'| {rule} | ' + ' | '.join(cell(r['by_shape'][s]) for s in SHAPES) + ' |')
    L += ['', '### By hop count', '', '| rule | twin | ' + ' | '.join(f'{h}-hop' for h in HOPS) + ' |',
          '|---|---|' + '---|' * len(HOPS)]
    for rule, r in c['rules'].items():
        for t in ('complete', 'deficient'):
            L.append(f'| {rule} | {t} | ' + ' | '.join(cell(r['by_twin_hops'][t][str(h)]) for h in HOPS) + ' |')
    L += ['', '### By gap shape and hop count (deficient twins)', '',
          '| rule | shape | ' + ' | '.join(f'{h}-hop' for h in HOPS) + ' |', '|---|---|' + '---|' * len(HOPS)]
    for rule, r in c['rules'].items():
        for s in SHAPES:
            L.append(f'| {rule} | {s} | ' + ' | '.join(cell(r['by_shape_hops'][s][str(h)]) for h in HOPS) + ' |')
    L += ['', '### Twin pairs in the pool', '', '| rule | both twins accepted | complete only | deficient only '
          '| neither |', '|---|---|---|---|---|']
    for rule, r in c['rules'].items():
        p = r['pairs']
        L.append(f"| {rule} | {p['both']:,} | {p['complete only']:,} | {p['deficient only']:,} | {p['neither']:,} |")
    L.append('')
    c3r = res['c3']
    L += ['## C3. sft_B.jsonl against rft_B.jsonl, row by row', '',
          'Rows are matched by (id, twin). Each target is parsed with `score.parse_output` (checklist). '
          'Ledger = statuses plus settled answer text. Final text is the parsed final text.', '',
          'Byte-equal ledger lines = the first k raw lines of the two targets are equal, with no strip.', '',
          '| twin | rows | both parse | equal statuses | equal ledgers | byte-equal ledger lines '
          '| equal final kind | equal final text | byte-equal target | SFT statuses = gold | RFT statuses = gold |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for t in ('complete', 'deficient', 'all'):
        v = c3r[t]
        L.append(f"| {t} | {v['rows']:,} | {v['parsed_both']:,} | {v['statuses_equal']:,} | {v['ledger_equal']:,} "
                 f"| {v['ledger_lines_bytes_equal']:,} | {v['final_kind_equal']:,} | {v['final_text_equal']:,} | {v['target_bytes_equal']:,} "
                 f"| {v['statuses_equal_gold_sft']:,} | {v['statuses_equal_gold_rft']:,} |")
    L.append('')
    x = res['c15']
    L += ['## C15. Lexical-overlap ledger floor', '',
          'Own operationalization: content tokens are the set of `score.normalize` tokens of the sub-question '
          'after removing `#k` markers, minus a fixed stopword list (in `c_data.json`). A paragraph token set is '
          'the `score.normalize` tokens of its title and text. A hop with no content tokens has overlap 1.0. '
          'A tie in the tau choice goes to the smallest tau.', '',
          f"Train validation slice: {x['train_items']:,} items ({x['train_hops']:,} hops). "
          f"Hops with no content tokens: train slice {x['empty_token_hops']['train']}, "
          f"dev {x['empty_token_hops']['dev']}.", '',
          f"Chosen tau: **{x['tau']}** (train-slice pooled hop accuracy {fmt(x['train_best']['pooled'])}).", '',
          '### Train-slice curve', '',
          '| tau | pooled hop acc | complete hop acc | deficient hop acc | request rate complete |',
          '|---|---|---|---|---|']
    for r in x['train_curve']:
        L.append(f"| {r['tau']:.2f} | {fmt(r['pooled'])} | {fmt(r['complete'])} | {fmt(r['deficient'])} "
                 f"| {fmt(r['request_rate_complete'])} |")
    L += ['', '### Dev, scored by position.py', '',
          f"Command: `{x['position_command']}`", '',
          'The lexical row:', '', x['position_md_header'], x['position_md_sep'], x['position_md_row'], '',
          'The full position.md:', '', x['position_md'], '',
          f"Independent check: dev pooled hop accuracy from this script {fmt(x['dev_check']['pooled'])}, "
          f"from position.py {fmt(x['position_pooled'])}.", '']
    L += ['## Provenance', '']
    for k, v in res['provenance'].items():
        L.append(f'- {k}: `{v}`')
    return '\n'.join(L) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, default=Path('inputs/train.json'))
    p.add_argument('--dev', type=Path, default=Path('inputs/dev.json'))
    p.add_argument('--val', type=Path, default=Path('inputs/val_ids.json'))
    p.add_argument('--data-dir', type=Path, default=Path('/mnt_data/inf385t/data'))
    p.add_argument('--u1', default='/mnt_data/inf385t/u1/*/results/shard-*/b0_outputs.jsonl')
    p.add_argument('--check-system', default='prompt_checklist=/mnt_data/inf385t/evals/'
                   'prompt_checklist_structure.jsonl:checklist',
                   help='a second position.py system whose gold fields must agree with the lexical rows')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--run-id', default='')
    p.add_argument('--expect-position-sha256', default='',
                   help='sha256 of scripts/position.py at the committed head, to show it ran unchanged')
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    train = load_data(json.loads(a.train.read_text())['data_path'])
    dev = load_data(json.loads(a.dev.read_text())['data_path'])
    val = load_val_ids(a.val)
    checks = {}

    def check(name, value, expected):
        checks[name] = dict(value=value, expected=expected, equal=value == expected)
        print('CHECK', name, value, expected, value == expected, flush=True)

    # C2
    keys, stats = {}, {}
    for rule in RULES:
        base = a.data_dir / f'rft_{rule}.jsonl'
        keys[rule] = {tuple(k) for k in json.loads(Path(str(base) + '.items.json').read_text())}
        stats[rule] = json.loads(Path(str(base) + '.stats.json').read_text())
    c2r = c2(train, val, keys)
    for rule in RULES:
        r = c2r['rules'][rule]
        for t in ('complete', 'deficient'):
            check(f'rule {rule} accepted {t} = stats out_by_twin', r['by_twin'][t]['accepted'],
                  stats[rule]['out_by_twin'][t])
            check(f'rule {rule} pool {t} = stats in_by_twin', r['by_twin'][t]['pool'], stats[rule]['in_by_twin'][t])
        check(f'rule {rule} accepted keys outside the pool', r['accepted_outside_pool'], 0)
    if not all(checks[f'rule B accepted {t} = stats out_by_twin']['equal'] for t in ('complete', 'deficient')):
        raise SystemExit('POSITIVE_CONTROL_FAILED: rule-B accepted counts disagree with rft_B.jsonl.stats.json')
    u1_paths = sorted(glob.glob(a.u1))
    outputs = [json.loads(line) for path in u1_paths for line in Path(path).read_text().splitlines() if line.strip()]
    pool = [it for it in train if it['id'] not in set(val)]
    for rule in RULES:
        again = recompute_accepted(pool, outputs, rule)
        check(f'rule {rule} accepted set recomputed from U1 outputs = items.json', again == keys[rule], True)
    # C3
    sft = [json.loads(line) for line in (a.data_dir / 'sft_B.jsonl').read_text().splitlines() if line.strip()]
    rft = [json.loads(line) for line in (a.data_dir / 'rft_B.jsonl').read_text().splitlines() if line.strip()]
    c3r = c3(sft, rft)
    check('C3 rows', c3r['all']['rows'], 11203)
    # C15
    val_set = set(val)
    train_slice = [it for it in train if it['id'] in val_set]
    train_ov = [hop_overlaps(it) for it in train_slice]
    tau, curve = choose_tau(train_slice, train_ov)
    dev_ov = [hop_overlaps(it) for it in dev]
    rows = dev_rows(dev, dev_ov, tau)
    for r in rows:
        assert parse_output(r['raw_output'], len(r['gold_statuses'])) is not None
    lex_path = a.out / 'lexical_dev_outputs.jsonl'
    lex_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    pos_out = a.out / 'position'
    cmd = [sys.executable, str(SCRIPTS / 'position.py'), '--system', f'lexical={lex_path}:checklist']
    if a.check_system:
        cmd += ['--system', a.check_system]
    cmd += ['--floors', '--out', str(pos_out)]
    print('RUN', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    pos = json.loads((pos_out / 'position.json').read_text())
    pos_md = (pos_out / 'position.md').read_text().rstrip('\n')
    md_lines = pos_md.splitlines()
    lex_line = next(line for line in md_lines if line.startswith('| lexical |'))
    dev_check = hop_accuracy(dev, dev_ov, tau)
    position_pooled = pos['systems']['lexical']['metrics']['hop_status_accuracy_pooled']['value']
    check('C15 dev pooled hop accuracy: script = position.py', round(dev_check['pooled'], 12),
          round(position_pooled, 12))
    check('C15 dev rows', len(rows), 4834)
    if a.expect_position_sha256:
        check('position.py sha256 = committed head', sha256(SCRIPTS / 'position.py'), a.expect_position_sha256)
    c15 = dict(tau=tau, taus=list(TAUS), stopwords=sorted(STOPWORDS), train_items=len(train_slice),
               train_hops=sum(len(o) for o in train_ov), train_curve=curve,
               train_best=next(r for r in curve if r['tau'] == tau),
               empty_token_hops=dict(
                   train=sum(not content_tokens(q['question']) for it in train_slice
                             for q in it['question_decomposition']),
                   dev=sum(not content_tokens(q['question']) for it in dev for q in it['question_decomposition'])),
               dev_check=dev_check, position_pooled=position_pooled,
               position_command=' '.join(['python', 'scripts/position.py'] + cmd[2:]),
               position_md=pos_md, position_md_header=md_lines[4], position_md_sep=md_lines[5],
               position_md_row=lex_line, position=pos)
    provenance = {
        'rx_run_id': a.run_id,
        'position.py sha256': sha256(SCRIPTS / 'position.py'),
        'score.py sha256': sha256(SCRIPTS / 'score.py'),
        'build_data.py sha256': sha256(SCRIPTS / 'build_data.py'),
        'sft_B.jsonl sha256': sha256(a.data_dir / 'sft_B.jsonl'),
        'rft_B.jsonl sha256': sha256(a.data_dir / 'rft_B.jsonl'),
        'lexical_dev_outputs.jsonl sha256': sha256(lex_path),
        'U1 output files': len(u1_paths),
        'U1 output rows': len(outputs),
    }
    for rule in RULES:
        provenance[f'rft_{rule}.jsonl.items.json sha256'] = sha256(a.data_dir / f'rft_{rule}.jsonl.items.json')
    res = dict(positive_control=dict(checks=checks, all_equal=all(v['equal'] for v in checks.values())),
               c2=c2r, c3=c3r, c15=c15, provenance=provenance)
    (a.out / 'c_data.json').write_text(json.dumps(res, indent=2) + '\n')
    (a.out / 'REPORT.md').write_text(report(res))
    print('C_DATA_DONE all_checks_equal=' + str(res['positive_control']['all_equal']), flush=True)


if __name__ == '__main__':
    main()
