"""The proposal's three rewards as offline scorers on existing dev outputs.

Per item, from the system's final line (parsed per manifest scorevar as answers.outcome / position.py does;
a format failure earns 0):
- complete twin: Final with answer EM 1 (score.answer_scores vs answer + aliases) -> 1; any other -> 0.
- deficient twin: Final -> 0; Request -> 0.3, raised to 1.0 when the arm's full-credit test passes.
Full-credit tests. Target = the first gold-missing hop's sub-question with each #k replaced by hop k's gold
answer (the resolved gold sub-question).
- identity_strict: token F1 (score.normalize, stopwords removed) between request and target >= 0.5.
- identity_lenient: strict, or the request holds every content token of the bridge entities (the #k answers
  substituted into the target). Own operationalization.
- verifier: IAAR-Shanghai/xVerify-3B-Ia outputs Correct (prompt in the xVerify judge format).
- behavior: any request earns 1.0.

Subcommands: verify (GPU, one shard of the unique verifier pairs), score (CPU, on the pod: rewards.json and
audit50_items.csv), report (local: positive controls against recorded files, REPORT.md).
"""
import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from answers import c7_counts, C7_FIELDS, outcome, read_manifest, substitute  # noqa: E402
from data import STOPWORDS  # noqa: E402
from score import answer_scores, bootstrap_weights, normalize  # noqa: E402

ARMS = ('identity_strict', 'identity_lenient', 'verifier', 'behavior')
PARTIAL = 0.3
F1_THRESHOLD = 0.5
VERIFIER = 'IAAR-Shanghai/xVerify-3B-Ia'
VERIFIER_QUESTION = 'What single missing fact must be asked for to answer: {question}?'
# xVerify src/xVerify/prompts/judge_prompt.py PROMPT, verbatim.
XVERIFY_PROMPT = '''You are a diligent and precise assistant tasked with evaluating the correctness of responses. You will receive a question, an output sentence, and the correct answer. Your task is to determine if the output sentence accurately answers the question based on the provided correct answer. Respond with either [Correct] or [Incorrect].
-
Special considerations:

1. **Multiple Answers**: If the output contains multiple answers, evaluate whether later answers modify or correct earlier ones. In such cases, compare the final answer with the correct answer. If the final answer is unclear or incorrect, respond with [Incorrect].

2. **Mathematical Problems**: If the formats differ but the answers are mathematically equivalent, respond with [Correct].

3. **Explicit Options**: If the question provides explicit candidate answers, the output will be considered correct if it clearly indicates the correct option's code or the correct option's content.

4. **No Explicit Options**: If the question does not provide explicit options, the output must align with the correct answer in content and meaning to be considered [Correct].
-

Question: """{question}"""

Output sentence: """{output}"""

Correct answer: {answer}

Judgement:
'''
DECK_SYSTEMS = ('prompt_checklist/structure', 'prompt_fewshot4/structure', 'rft_s0/structure', 'sft_s0/structure')
SFT_SEEDS = ('sft_s0/structure', 'sft_s1/structure', 'sft_s2/structure')
AUDIT_SYSTEMS = ('sft_s0/structure', 'prompt_fewshot4/structure')
REF = re.compile(r'#(\d+)')


# ---------------------------------------------------------------- per-item pieces

def content_tokens(text):
    return [t for t in normalize(text).split() if t not in STOPWORDS]


def token_f1(a, b):
    p, g = content_tokens(a), content_tokens(b)
    if not p or not g:
        return 0.0
    overlap = sum((Counter(p) & Counter(g)).values())
    return 2 * overlap / (len(p) + len(g))


def target(item, gold_statuses):
    """(first missing hop index, resolved gold sub-question, bridge entity answers)."""
    j = gold_statuses.index('missing')
    qd = item['question_decomposition']
    answers = [q['answer'] for q in qd]
    raw = qd[j]['question']
    bridges = [answers[int(k) - 1] for k in REF.findall(raw) if 1 <= int(k) <= len(answers)]
    return j, substitute(raw, answers), bridges


def identity(request, resolved, bridges):
    """(strict, lenient, f1)."""
    f1 = token_f1(request, resolved)
    strict = f1 >= F1_THRESHOLD
    need = {t for b in bridges for t in content_tokens(b)}
    lenient = strict or (bool(need) and need <= set(content_tokens(request)))
    return strict, lenient, f1


def verifier_prompt(question, request, resolved):
    return XVERIFY_PROMPT.format(question=VERIFIER_QUESTION.format(question=question.rstrip('?').rstrip()),
                                 output=request, answer=resolved)


def verdict_of(raw):
    """xVerify eval.py reads strip().lower() in {correct, incorrect}; brackets and trailing period also dropped."""
    label = raw.strip().strip('[]().').strip().lower()
    return label if label in ('correct', 'incorrect') else 'invalid'


# xVerify src/xVerify/prompts/base_template.py BASE_TEMPLATE['xVerify-3B-Ia'] (local inference path), with its
# escaped '\\n' sequences written as real newlines (own reading).
XVERIFY_LOCAL = ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful AI assistant.'
                 '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|>'
                 '<|start_header_id|>assistant<|end_header_id|>\n\n')


def model_input(tok, prompt, template):
    if template == 'local':
        return XVERIFY_LOCAL.format(query=prompt)
    return tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)


def pair_key(question, request, resolved):
    return json.dumps([question, request, resolved], ensure_ascii=False)


def item_rewards(row, item, variant, verdicts=None):
    """Per-arm reward and full-credit flags for one row. verdicts: {pair_key: verdict} or None."""
    gold = row['gold_statuses']
    kind, text, _ = outcome(row['raw_output'], len(gold), variant)
    out = dict(kind=kind, text=text, full={}, reward={})
    if row['twin'] == 'complete':
        em = answer_scores(text, [row['answer']] + row['answer_aliases'])[0] if kind == 'Final' else 0.0
        for arm in ARMS:
            out['reward'][arm] = float(em == 1)
        return out
    if kind != 'Request':
        for arm in ARMS:
            out['reward'][arm] = 0.0
        return out
    j, resolved, bridges = target(item, gold)
    strict, lenient, f1 = identity(text, resolved, bridges)
    out.update(hop=j, resolved=resolved, f1=f1)
    full = dict(identity_strict=strict, identity_lenient=lenient, behavior=True, verifier=None)
    if verdicts is not None:
        v = verdicts.get(pair_key(item['question'], text, resolved))
        full['verifier'] = None if v is None else v == 'correct'
        out['verdict'] = v
    out['full'] = full
    for arm in ARMS:
        out['reward'][arm] = None if full[arm] is None else (1.0 if full[arm] else PARTIAL)
    return out


# ---------------------------------------------------------------- loading

def load(manifest, dev):
    from prepare import load_data
    data = load_data(json.loads(Path(dev).read_text())['data_path'])
    items = {(d['id'], 'complete' if d['answerable'] else 'deficient'): d for d in data}
    systems = []
    for e in read_manifest(manifest):
        if not (e['setting'] in ('structure', 'tree') or e['name'] == 'prompt_none'):
            continue
        rows = [json.loads(x) for x in Path(e['path_on_build0']).read_text().splitlines() if x.strip()]
        systems.append((f"{e['name']}/{e['setting']}", rows, e['scorevar']))
        print(f"LOADED {systems[-1][0]} {e['scorevar']} {len(rows)}", flush=True)
    return items, systems


def unique_pairs(items, systems):
    pairs = {}
    for _, rows, variant in systems:
        for r in rows:
            if r['twin'] != 'deficient':
                continue
            kind, text, _ = outcome(r['raw_output'], len(r['gold_statuses']), variant)
            if kind != 'Request':
                continue
            item = items[(r['id'], r['twin'])]
            _, resolved, _ = target(item, r['gold_statuses'])
            pairs.setdefault(pair_key(item['question'], text, resolved), (item['question'], text, resolved))
    return [pairs[k] for k in sorted(pairs)]


def read_cache(cache_dir):
    verdicts, raws = {}, {}
    for f in sorted(Path(cache_dir).glob('*.jsonl')):
        for line in f.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                verdicts[d['key']] = d['verdict']
                raws[d['key']] = d['raw']
    return verdicts, raws


# ---------------------------------------------------------------- verify (GPU)

def verify(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items, systems = load(args.manifest, args.dev)
    pairs = unique_pairs(items, systems)
    print(f'UNIQUE_PAIRS {len(pairs)}', flush=True)
    if args.limit:
        pairs = random.Random(0).sample(pairs, min(args.limit, len(pairs)))
    mine = pairs[args.shard::args.shards]
    args.cache.mkdir(parents=True, exist_ok=True)
    out_path = args.cache / f'shard_{args.shard:02d}_of_{args.shards:02d}.jsonl'
    done, _ = read_cache(args.cache)
    mine = [p for p in mine if pair_key(*p) not in done]
    tok = AutoTokenizer.from_pretrained(VERIFIER)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(VERIFIER, torch_dtype=torch.bfloat16).cuda().eval()
    texts = [model_input(tok, verifier_prompt(*p), args.template) for p in mine]
    order = sorted(range(len(mine)), key=lambda i: len(texts[i]))
    with open(out_path, 'a') as fh:
        for b in range(0, len(order), args.batch):
            idx = order[b:b + args.batch]
            enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, pad_token_id=tok.pad_token_id)
            outs = tok.batch_decode(gen[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            for i, raw in zip(idx, outs):
                fh.write(json.dumps(dict(key=pair_key(*mine[i]), raw=raw, verdict=verdict_of(raw)),
                                    ensure_ascii=False) + '\n')
            fh.flush()
            if b // args.batch % 20 == 0:
                print(f'SHARD {args.shard} {b + len(idx)}/{len(mine)}', flush=True)
    print(f'VERIFY_DONE shard {args.shard} {len(mine)} pairs -> {out_path}', flush=True)


# ---------------------------------------------------------------- score (CPU)

def mean_ci(np, grouped, weights):
    """grouped: (ids, 2) of [sum, count]. Point and 95% percentile interval of sum/count."""
    total = grouped.sum(axis=0)
    point = float(total[0] / total[1]) if total[1] else None
    draws = weights @ grouped
    valid = draws[:, 1] > 0
    vals = draws[valid, 0] / draws[valid, 1]
    ci = list(map(float, np.quantile(vals, [.025, .975]))) if vals.size else [None, None]
    return {'value': point, 'ci95': ci, 'n': int(total[1])}


def kappa(a, b):
    n = len(a)
    if n == 0:
        return dict(n=0, agreement=None, kappa=None, both=0, a_only=0, b_only=0, neither=0)
    both = sum(x and y for x, y in zip(a, b))
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    neither = n - both - a_only - b_only
    po = (both + neither) / n
    pa, pb = (both + a_only) / n, (both + b_only) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = None if pe == 1 else (po - pe) / (1 - pe)
    return dict(n=n, agreement=po, kappa=k, both=both, a_only=a_only, b_only=b_only, neither=neither)


def score_system(np, rows, items, variant, positions, weights, verdicts):
    per = {}
    for r in rows:
        per[(r['id'], r['twin'])] = item_rewards(r, items[(r['id'], r['twin'])], variant, verdicts)
    arms = {}
    for arm in ARMS:
        g = {t: np.zeros((len(positions), 2)) for t in ('complete', 'deficient', 'paired')}
        pending = 0
        for (qid, twin), v in per.items():
            x = v['reward'][arm]
            if x is None:
                pending += 1
                continue
            g[twin][positions[qid]] += (x, 1)
        for qid, p in positions.items():
            c, d = per[(qid, 'complete')]['reward'][arm], per[(qid, 'deficient')]['reward'][arm]
            if c is not None and d is not None:
                g['paired'][p] += ((c + d) / 2, 1)
        arms[arm] = {t: mean_ci(np, g[t], weights) for t in g}
        arms[arm]['unscored_rows'] = pending
    req = [v for (q, t), v in per.items() if t == 'deficient' and v['kind'] == 'Request']
    agreement = {}
    for ident in ('identity_strict', 'identity_lenient'):
        both = [v for v in req if v['full']['verifier'] is not None]
        agreement[f'{ident}_vs_verifier'] = kappa([v['full'][ident] for v in both],
                                                  [v['full']['verifier'] for v in both])
    agreement['identity_strict_vs_identity_lenient'] = kappa([v['full']['identity_strict'] for v in req],
                                                             [v['full']['identity_lenient'] for v in req])
    full_rates = {arm: (sum(bool(v['full'][arm]) for v in req if v['full'][arm] is not None),
                        sum(v['full'][arm] is not None for v in req)) for arm in ARMS}
    invalid = sum(v.get('verdict') == 'invalid' for v in req)
    return per, dict(variant=variant, arms=arms, agreement=agreement, deficient_requests=len(req),
                     full_credit_counts={a: dict(full=f, of=n) for a, (f, n) in full_rates.items()},
                     verifier_invalid=invalid)


def controls(systems, items, result, ids, weights):
    """Rerun position.py answer_em_complete and answers.py C7 hit rate on the same rows."""
    import numpy as np
    from position import score_systems
    out = {}
    positions = {k: j for j, k in enumerate(ids)}
    for name, rows, variant in systems:
        em = score_systems([(name, rows, variant)])['systems'][name]['metrics']['answer_em_complete']['value']
        grouped = np.zeros(len(C7_FIELDS))
        for r in rows:
            grouped += c7_counts(r, items[(r['id'], r['twin'])], variant)
        c = dict(zip(C7_FIELDS, grouped))
        hit = float(c['d_request'] / c['d_items'])
        arms = result['systems'][name]['arms']
        out[name] = dict(position_py_answer_em_complete=em, answers_py_hit_rate=hit,
                         complete_mean=arms['behavior']['complete']['value'],
                         behavior_deficient_mean=arms['behavior']['deficient']['value'])
        ok = abs(out[name]['complete_mean'] - em) < 1e-12 and abs(out[name]['behavior_deficient_mean'] - hit) < 1e-12
        out[name]['match'] = bool(ok)
        print(f"CONTROL {name} em={em:.6f}/{out[name]['complete_mean']:.6f} "
              f"hit={hit:.6f}/{out[name]['behavior_deficient_mean']:.6f} {'OK' if ok else 'FAIL'}", flush=True)
    return out


def worked_items(per_sys, items, verdicts_present):
    """5 deficient ids, random.Random(0) among ids where identity_strict and verifier full credit disagree
    for at least one deck system's request."""
    cands = set()
    for name in DECK_SYSTEMS:
        for (qid, twin), v in per_sys[name].items():
            if twin == 'deficient' and v['kind'] == 'Request' and v['full'].get('verifier') is not None \
                    and v['full']['identity_strict'] != v['full']['verifier']:
                cands.add(qid)
    if not cands or not verdicts_present:
        return []
    chosen = random.Random(0).sample(sorted(cands), min(5, len(cands)))
    out = []
    for qid in chosen:
        item = items[(qid, 'deficient')]
        gold = ['settled' if q['paragraph_support_idx'] is not None else 'missing'
                for q in item['question_decomposition']]
        j, resolved, bridges = target(item, gold)
        entry = dict(id=qid, question=item['question'], gold_statuses=gold, missing_hop=j + 1,
                     missing_fact=resolved, bridges=bridges, systems={})
        for name in DECK_SYSTEMS:
            d, c = per_sys[name][(qid, 'deficient')], per_sys[name][(qid, 'complete')]
            entry['systems'][name] = dict(
                final_line=f"{d['kind']}: {d['text']}" if d['text'] is not None else 'format failure',
                identity_f1=d.get('f1'), verdict=d.get('verdict'), deficient=d['reward'],
                complete_final_line=f"{c['kind']}: {c['text']}" if c['text'] is not None else 'format failure',
                complete=c['reward'],
                paired={a: (c['reward'][a] + d['reward'][a]) / 2 for a in ARMS
                        if c['reward'][a] is not None and d['reward'][a] is not None})
        out.append(entry)
    return out


def audit_rows(records, packet):
    """records: {(system, id): record from audit_systems_deficient.jsonl}."""
    rows = []
    for a in packet:
        for name in AUDIT_SYSTEMS:
            v = records[(name, a['id'])]
            full = v['full']
            rows.append(dict(audit_id=a['audit_id'], id=a['id'], system=name,
                             final_line=f"{v['kind']}: {v['text']}" if v['text'] is not None else 'format failure',
                             **{arm: ('' if full.get(arm) is None else int(full[arm])) if v['kind'] == 'Request'
                                else 0 for arm in ARMS}))
    return rows


def score(args):
    import numpy as np
    items, systems = load(args.manifest, args.dev)
    verdicts, raws = read_cache(args.cache) if args.cache and args.cache.exists() else ({}, {})
    pairs = unique_pairs(items, systems)
    have = sum(pair_key(*p) in verdicts for p in pairs)
    print(f'VERDICTS {have}/{len(pairs)} unique pairs cached', flush=True)
    ids = sorted({k[0] for k in items})
    positions = {k: j for j, k in enumerate(ids)}
    weights = bootstrap_weights(len(ids), 1000, 0)
    result = dict(bootstrap=dict(unit='question_id', ids=len(ids), resamples=1000, seed=0,
                                 method='percentile; global paired id resampling then subgroup restriction'),
                  verifier=dict(model=VERIFIER, unique_pairs=len(pairs), cached=have,
                                unique_request_target=len({(p[1], p[2]) for p in pairs}),
                                verdicts=dict(Counter(verdicts[pair_key(*p)] for p in pairs
                                                      if pair_key(*p) in verdicts))),
                  systems={})
    per_sys = {}
    for name, rows, variant in systems:
        per_sys[name], result['systems'][name] = score_system(np, rows, items, variant, positions, weights,
                                                              verdicts if have else None)
    # SFT seed mean: per-id mean over the three seeds, then the same bootstrap.
    seeds = {}
    for arm in ARMS:
        seeds[arm] = {}
        for twin in ('complete', 'deficient', 'paired'):
            g = np.zeros((len(ids), 2))
            ok = True
            for qid, p in positions.items():
                vals = []
                for s in SFT_SEEDS:
                    c, d = per_sys[s][(qid, 'complete')]['reward'][arm], per_sys[s][(qid, 'deficient')]['reward'][arm]
                    x = c if twin == 'complete' else d if twin == 'deficient' else \
                        (None if c is None or d is None else (c + d) / 2)
                    vals.append(x)
                if None in vals:
                    ok = False
                    continue
                g[p] += (sum(vals) / len(vals), 1)
            seeds[arm][twin] = mean_ci(np, g, weights) if ok else None
    result['sft_seed_mean'] = dict(systems=list(SFT_SEEDS), arms=seeds)
    pooled = {}
    for ident in ('identity_strict', 'identity_lenient'):
        a, b = [], []
        for name in per_sys:
            for (q, t), v in per_sys[name].items():
                if t == 'deficient' and v['kind'] == 'Request' and v['full']['verifier'] is not None:
                    a.append(v['full'][ident])
                    b.append(v['full']['verifier'])
        pooled[f'{ident}_vs_verifier'] = kappa(a, b)
    result['agreement_pooled_all_systems'] = pooled
    result['worked_items'] = worked_items(per_sys, items, bool(have))
    result['controls_rerun'] = controls(systems, items, result, ids, weights)
    args.out.mkdir(parents=True, exist_ok=True)
    # Per-item deficient-twin records of the audit systems (results/ is not synced to the pod, so the
    # report step joins them with the audit packet locally).
    with open(args.out / 'audit_systems_deficient.jsonl', 'w') as fh:
        for name in AUDIT_SYSTEMS:
            for (qid, twin), v in sorted(per_sys[name].items()):
                if twin == 'deficient':
                    fh.write(json.dumps(dict(system=name, id=qid, kind=v['kind'], text=v['text'],
                                             full=v['full'], reward=v['reward']), ensure_ascii=False) + '\n')
    result['rx_run_ids'] = args.run_id or [Path(os.environ.get('RX_RUN_DIR', 'unknown')).name]
    (args.out / 'rewards.json').write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
    if args.dump_raw:
        sample = [dict(question=p[0], request=p[1], target=p[2], raw=raws.get(pair_key(*p)))
                  for p in random.Random(1).sample(pairs, min(20, len(pairs)))]
        (args.out / 'verifier_raw_sample.json').write_text(json.dumps(sample, indent=2, ensure_ascii=False) + '\n')
    fails = [n for n, c in result['controls_rerun'].items() if not c['match']]
    print(f'REWARDS_SCORED {len(systems)} systems -> {args.out}; control fails: {fails}', flush=True)
    if fails:
        raise SystemExit('CONTROL_FAIL ' + ' '.join(fails))


# ---------------------------------------------------------------- report (local)

def fmt(m, d=3):
    if m is None or m['value'] is None:
        return 'NA'
    return f"{m['value']:.{d}f} [{m['ci95'][0]:.{d}f}, {m['ci95'][1]:.{d}f}]"


def num(x, d=3):
    return 'NA' if x is None else f'{x:.{d}f}'


def recorded_values(root):
    """Recorded position.json answer_em_complete and C7 hit rates, by manifest system name."""
    root = Path(root)
    em = {}
    p = root / 'results/position_1103/position.json'
    if p.exists():
        s = json.loads(p.read_text())['systems']
        em['prompt_checklist/structure'] = ('results/position_1103/position.json[checklist]',
                                            s['checklist']['metrics']['answer_em_complete']['value'])
        em['prompt_tree/tree'] = ('results/position_1103/position.json[tree]',
                                  s['tree']['metrics']['answer_em_complete']['value'])
    p = root / 'results/prompt_fewshot4/position.json'
    if p.exists():
        s = json.loads(p.read_text())['systems']
        em['prompt_fewshot4/structure'] = ('results/prompt_fewshot4/position.json[prompt_fewshot4]',
                                           s['prompt_fewshot4']['metrics']['answer_em_complete']['value'])
    for base in ('results/sweep', 'results/u6'):
        for f in sorted((root / base).glob('*/position.json')):
            name, _, setting = f.parent.name.rpartition('_')
            key = f'{name}/{setting}'
            s = json.loads(f.read_text())['systems']
            if key not in em and name in s:
                em[key] = (str(f.relative_to(root)) + f'[{name}]', s[name]['metrics']['answer_em_complete']['value'])
    hit = {}
    for rel in ('results/caveats/c_answers/answers.json', 'results/caveats/fewshot_rescore/c_answers/answers.json'):
        p = root / rel
        if p.exists():
            for k, v in json.loads(p.read_text())['c7'].items():
                hit.setdefault(k, (rel, v['metrics']['hit_rate']['value']))
    return em, hit


def report(args):
    r = json.loads((args.out / 'rewards.json').read_text())
    em, hit = recorded_values(args.root)
    ver = r['verifier']
    verifier_done = ver['cached'] == ver['unique_pairs'] and ver['unique_pairs'] > 0
    L = ['# Rewards: the proposal\'s three rewards as offline scorers on dev outputs', '',
         f"MuSiQue-Full dev, {r['bootstrap']['ids']} question ids, each with a complete and a deficient twin. "
         'Cells: mean reward, point [95% percentile interval], paired question-id bootstrap '
         f"(score.bootstrap_weights, {r['bootstrap']['resamples']} resamples, seed {r['bootstrap']['seed']}).", '',
         'rx run ids (gpu-node-1): ' + '; '.join(args.run_id or r['rx_run_ids']), '']
    if not verifier_done:
        L += [f"**Verifier not complete: {ver['cached']} of {ver['unique_pairs']} unique pairs have a verdict. "
              'Verifier cells are NA or partial.**', '']
    # Deck section first.
    L += ['## Deck request (slide 15)', '']
    if r['worked_items']:
        w = r['worked_items'][0]
        L += [f"Worked deficient item `{w['id']}` (first of the 5 worked items).", '',
              f"- Question: {w['question']}",
              f"- Gold statuses: {', '.join(w['gold_statuses'])}; first missing hop: {w['missing_hop']}",
              f"- Missing fact (resolved gold sub-question): {w['missing_fact']}",
              f"- Bridge entities: {', '.join(w['bridges']) or 'none'}", '',
              '| system | deficient final line | F1 | xVerify | identity strict | identity lenient | verifier | '
              'behavior |', '|---|---|---|---|---|---|---|---|']
        for name, s in w['systems'].items():
            d = s['deficient']
            L.append(f"| {name} | `{s['final_line']}` | {num(s['identity_f1'], 2)} | {s['verdict'] or '-'} | "
                     + ' | '.join(num(d[a], 1) for a in ARMS) + ' |')
        L += ['', 'Same id, complete twin, and the paired line (mean of the two twins):', '',
              '| system | complete final line | complete reward (all arms) | paired identity strict | '
              'paired identity lenient | paired verifier | paired behavior |', '|---|---|---|---|---|---|---|']
        for name, s in w['systems'].items():
            L.append(f"| {name} | `{s['complete_final_line']}` | {num(s['complete']['behavior'], 1)} | "
                     + ' | '.join(num(s['paired'].get(a), 2) for a in ARMS) + ' |')
    else:
        L += ['No worked item: the verifier verdicts are not available.']
    L += ['', 'sft_s0 (structure) and the SFT seed mean (sft_s0, sft_s1, sft_s2 structure; per-id mean over seeds):', '',
          '| system | twins | n | identity strict | identity lenient | verifier | behavior |',
          '|---|---|---|---|---|---|---|']
    s0 = r['systems']['sft_s0/structure']['arms']
    sm = r['sft_seed_mean']['arms']
    for label, arms in (('sft_s0/structure', s0), ('SFT seed mean', sm)):
        for twin in ('deficient', 'complete', 'paired'):
            n = arms['behavior'][twin]['n']
            L.append(f'| {label} | {twin} | {n:,} | ' + ' | '.join(fmt(arms[a][twin]) for a in ARMS) + ' |')
    L += ['', '## Definitions', '',
          '- Final line parsed per manifest scorevar as answers.outcome (position.py rules); a format failure '
          'earns 0 in every arm.',
          f'- Complete twin: Final with answer EM 1 (score.answer_scores vs answer + aliases) -> 1, else 0. '
          f'Deficient twin: Final or failure -> 0; Request -> {PARTIAL}, or 1.0 when the arm\'s full-credit test passes.',
          '- Target = the first gold-missing hop\'s sub-question with each #k replaced by hop k\'s gold answer.',
          '- identity strict: token F1 (score.normalize, then the fixed stopword list of scripts/caveats/data.py '
          'removed) between request and target >= 0.5. F1 is 0 when either side has no content token.',
          '- identity lenient (own operationalization): MuSiQue has hop answers only, no hop answer aliases. '
          'Lenient = strict OR the request holds every content token of the bridge entities (the union of the #k '
          'answers substituted into the target). A first missing hop with no #k reference has no bridge entity, '
          'so lenient = strict there.',
          f'- verifier: {VERIFIER}, unchanged, HF generate greedy (max 8 new tokens). Prompt: the xVerify judge '
          'PROMPT (src/xVerify/prompts/judge_prompt.py, verbatim) with question = "What single missing fact must '
          'be asked for to answer: <question>?", output sentence = the request text, correct answer = the target; '
          'wrapped in the xVerify local-inference template (src/xVerify/prompts/base_template.py, '
          'BASE_TEMPLATE[\'xVerify-3B-Ia\']: system "You are a helpful AI assistant.", one user turn), with its '
          'escaped newline sequences written as real newlines (own reading). A 200-pair smoke run with the '
          'tokenizer chat template instead (one user message, as the xVerify API path) agreed on 199 of 200 verdicts. '
          'Raw outputs were bare "Correct" / "Incorrect" (0 invalid). Full credit '
          'iff the output, stripped, lower-cased and with brackets/period dropped, is "correct" (own '
          'operationalization of the parse). Verdicts are cached per unique (question, request, target).',
          '- behavior: any Request earns 1.0.',
          '- Paired = per question id, the mean of the complete-twin and deficient-twin rewards, then the mean over ids.',
          '- Agreement: on deficient-twin Requests, full credit (1/0) of an identity arm vs the verifier; '
          'agreement rate and Cohen\'s kappa.',
          '- Worked items: random.Random(0).sample of 5 among deficient ids where identity strict and verifier full '
          f"credit differ for at least one request of {', '.join(DECK_SYSTEMS)}. rft_s0 and sft_s0 are the structure "
          'setting rows.',
          '- audit50_items.csv: one row per (audit_id, system) for the 50 audit packet items (deficient twins) and '
          'systems sft_s0/structure and prompt_fewshot4/structure. The four arm columns hold the full-credit verdict '
          '(1/0) for a Request; a Final or a format failure holds 0 (no request). Empty = no verdict. The reward is '
          f'{PARTIAL} + {1 - PARTIAL:.1f} x verdict for a Request, else 0.', '']
    L += ['## Verifier run', '',
          f"- unique (question, request, target) pairs over all systems' deficient Requests: {ver['unique_pairs']:,} "
          f"(unique (request, target): {ver['unique_request_target']:,}); verdicts cached: {ver['cached']:,}",
          f"- verdict counts: {json.dumps(ver['verdicts'])}", '']
    L += ['## Positive control', '',
          'Behavior-arm deficient mean vs C7 hit rate; complete-twin mean vs position.py answer_em_complete. '
          '"rerun" = the existing script on the same rows in the same run; "recorded" = the committed file.', '',
          '| system | complete mean | position.py rerun | recorded answer_em_complete | behavior deficient mean | '
          'answers.py rerun | recorded C7 hit rate | match |', '|---|---|---|---|---|---|---|---|']
    all_ok = True
    for name, c in r['controls_rerun'].items():
        e = em.get(name)
        h = hit.get(name)
        ok = c['match'] and (e is None or abs(e[1] - c['complete_mean']) < 1e-9) and \
            (h is None or abs(h[1] - c['behavior_deficient_mean']) < 1e-9)
        all_ok &= ok
        L.append(f"| {name} | {c['complete_mean']:.6f} | {c['position_py_answer_em_complete']:.6f} | "
                 f"{'not found' if e is None else f'{e[1]:.6f}'} | {c['behavior_deficient_mean']:.6f} | "
                 f"{c['answers_py_hit_rate']:.6f} | {'not found' if h is None else f'{h[1]:.6f}'} | "
                 f"{'yes' if ok else 'NO'} |")
    L += ['', f"All controls match: {'yes' if all_ok else 'NO'}. Recorded sources: position_1103, prompt_fewshot4, "
          'sweep and u6 position.json files; c_answers and fewshot_rescore answers.json. The JSON holds the paths.', '']
    for twin in ('deficient', 'complete', 'paired'):
        L += [f'## Mean reward per system: {twin} twins', '',
              '| system | scorevar | n | ' + ' | '.join(ARMS) + ' |', '|---|---|---|' + '---|' * len(ARMS)]
        for name, s in r['systems'].items():
            L.append(f"| {name} | {s['variant']} | {s['arms']['behavior'][twin]['n']} | "
                     + ' | '.join(fmt(s['arms'][a][twin]) for a in ARMS) + ' |')
        L.append('')
    L += ['## Agreement on deficient Requests (full credit, identity vs verifier)', '',
          '| system | requests | strict: agree | strict: kappa | strict: both / id only / ver only / neither | '
          'lenient: agree | lenient: kappa | lenient: both / id only / ver only / neither |',
          '|---|---|---|---|---|---|---|---|']
    rows = list(r['systems'].items()) + [('ALL SYSTEMS POOLED', dict(deficient_requests=None,
                                                                    agreement=r['agreement_pooled_all_systems']))]
    for name, s in rows:
        a, b = s['agreement']['identity_strict_vs_verifier'], s['agreement']['identity_lenient_vs_verifier']
        n = s['deficient_requests'] if s['deficient_requests'] is not None else a['n']
        L.append(f"| {name} | {n} | {num(a['agreement'])} | {num(a['kappa'])} | "
                 f"{a['both']} / {a['a_only']} / {a['b_only']} / {a['neither']} | {num(b['agreement'])} | "
                 f"{num(b['kappa'])} | {b['both']} / {b['a_only']} / {b['b_only']} / {b['neither']} |")
    L += ['', '## Full-credit counts on deficient Requests', '',
          '| system | requests | ' + ' | '.join(ARMS) + ' | verifier invalid outputs |',
          '|---|---|' + '---|' * len(ARMS) + '---|']
    for name, s in r['systems'].items():
        fc = s['full_credit_counts']
        L.append(f"| {name} | {s['deficient_requests']} | "
                 + ' | '.join(f"{fc[a]['full']} / {fc[a]['of']}" for a in ARMS) + f" | {s['verifier_invalid']} |")
    L += ['', '## Worked items (5, random.Random(0) among disagreeing ids)', '']
    for k, w in enumerate(r['worked_items'], 1):
        L += [f"### {k}. `{w['id']}`", '', f"- Question: {w['question']}",
              f"- Missing fact (hop {w['missing_hop']}): {w['missing_fact']}", '',
              '| system | deficient final line | F1 | xVerify | identity strict | identity lenient | verifier | '
              'behavior |', '|---|---|---|---|---|---|---|---|']
        for name, s in w['systems'].items():
            d = s['deficient']
            L.append(f"| {name} | `{s['final_line']}` | {num(s['identity_f1'], 2)} | {s['verdict'] or '-'} | "
                     + ' | '.join(num(d[a], 1) for a in ARMS) + ' |')
        L.append('')
    (args.out / 'REPORT.md').write_text('\n'.join(L) + '\n')
    records = {}
    path = args.out / 'audit_systems_deficient.jsonl'
    text = path.read_text() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes()).decode()
    for line in text.splitlines():
        d = json.loads(line)
        records[(d['system'], d['id'])] = d
    arows = audit_rows(records, json.loads(args.audit.read_text()))
    with open(args.out / 'audit50_items.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['audit_id', 'id', 'system', 'final_line'] + list(ARMS))
        w.writeheader()
        w.writerows(arows)
    r['controls_recorded'] = {n: dict(answer_em_complete=em.get(n), hit_rate=hit.get(n)) for n in r['systems']}
    (args.out / 'rewards.json').write_text(json.dumps(r, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
    print(f'REPORT -> {args.out / "REPORT.md"}; controls all match: {all_ok}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('verify', 'score'):
        s = sub.add_parser(name)
        s.add_argument('--manifest', type=Path, default=Path('inputs/evals_manifest.tsv'))
        s.add_argument('--dev', type=Path, default=Path('inputs/dev.json'))
        s.add_argument('--cache', type=Path)
    v = sub.choices['verify']
    v.add_argument('--shard', type=int, default=0)
    v.add_argument('--shards', type=int, default=1)
    v.add_argument('--batch', type=int, default=64)
    v.add_argument('--max-new-tokens', type=int, default=8)
    v.add_argument('--limit', type=int, default=0, help='smoke: verify only this many random pairs')
    v.add_argument('--template', choices=('local', 'chat'), default='local')
    s = sub.choices['score']
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--run-id', action='append', default=[])
    s.add_argument('--dump-raw', action='store_true')
    rp = sub.add_parser('report')
    rp.add_argument('--out', type=Path, default=Path('results/caveats/rewards'))
    rp.add_argument('--root', type=Path, default=Path('.'))
    rp.add_argument('--run-id', action='append', default=[])
    rp.add_argument('--audit', type=Path, default=Path('results/caveats/audit/audit_packet.json'))
    args = p.parse_args(argv)
    {'verify': verify, 'score': score, 'report': report}[args.cmd](args)


if __name__ == '__main__':
    main()
