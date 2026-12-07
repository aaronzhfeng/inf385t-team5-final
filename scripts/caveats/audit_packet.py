"""Build the AI-audit packet: a fixed-seed stratified sample of dev deficient items with their requests.

Strata (deficient twins): last_only (only the last hop missing), single_earlier (exactly one missing hop, not last;
half of the draw from leaked hops where possible), multi_gap (two or more missing hops). The packet holds, per item,
the question, sub-questions, gold statuses, each missing hop's gold answer, the kept paragraphs, and the final
lines of sft_s0 and prompt_fewshot4. It also writes a 10-item blind sheet for hand labels.
"""
import argparse
import json
import random
import re
from pathlib import Path

from prepare import load_data
from score import normalize, parse_output


def final_line(raw, k):
    parsed = parse_output(raw, k)
    if parsed is not None:
        return f"{parsed['final_kind']}: {parsed['final_text']}"
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    return 'UNPARSED: ' + (lines[-1] if lines else '')


def leaked(item, j):
    answer = normalize(item['question_decomposition'][j]['answer'])
    if not answer:
        return False
    return any(answer in normalize(p['title'] + ' ' + p['paragraph_text']) for p in item['paragraphs'])


def stratum(statuses):
    missing = [j for j, s in enumerate(statuses) if s is None]
    if missing == [len(statuses) - 1]:
        return 'last_only'
    if len(missing) == 1:
        return 'single_earlier'
    return 'multi_gap'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dev', required=True)
    parser.add_argument('--sft', required=True)
    parser.add_argument('--fewshot', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-stratum', type=int, nargs=3, default=[17, 17, 16])
    args = parser.parse_args()
    items = [r for r in load_data(args.dev) if not r['answerable']]
    outs = {}
    for name, path in (('sft_s0', args.sft), ('prompt_fewshot4', args.fewshot)):
        outs[name] = {r['id']: r for r in map(json.loads, Path(path).read_text().splitlines()) if r['twin'] == 'deficient'}
    rng = random.Random(0)
    by = {'last_only': [], 'single_earlier_leak': [], 'single_earlier_noleak': [], 'multi_gap': []}
    for it in items:
        st = [q['paragraph_support_idx'] for q in it['question_decomposition']]
        s = stratum(st)
        if s == 'single_earlier':
            j = st.index(None)
            s += '_leak' if leaked(it, j) else '_noleak'
        by[s].append(it)
    n_last, n_early, n_multi = args.per_stratum
    pick = rng.sample(by['last_only'], n_last)
    n_leak = n_early // 2
    pick += rng.sample(by['single_earlier_leak'], n_leak) + rng.sample(by['single_earlier_noleak'], n_early - n_leak)
    pick += rng.sample(by['multi_gap'], n_multi)
    packet = []
    for n, it in enumerate(pick, 1):
        dec = it['question_decomposition']
        k = len(dec)
        missing = [j for j, q in enumerate(dec) if q['paragraph_support_idx'] is None]
        s = stratum([q['paragraph_support_idx'] for q in dec])
        packet.append(dict(
            audit_id=f'A{n:02d}', id=it['id'], stratum=s,
            leak=[leaked(it, j) for j in missing],
            question=it['question'],
            sub_questions=[f"{j + 1}. {q['question']}" for j, q in enumerate(dec)],
            gold_statuses=['missing' if q['paragraph_support_idx'] is None else 'settled' for q in dec],
            missing_hops=[dict(hop=j + 1, sub_question=dec[j]['question'], gold_answer=dec[j]['answer']) for j in missing],
            final_answer=it['answer'],
            kept_paragraphs=[f"[{p['title']}] {p['paragraph_text']}" for p in it['paragraphs']],
            requests={name: final_line(outs[name][it['id']]['raw_output'], k) for name in outs}))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'audit_packet.json').write_text(json.dumps(packet, ensure_ascii=False, indent=1) + '\n')
    blind_ids = random.Random(1).sample([p['audit_id'] for p in packet], 10)
    sheet = ['# Blind hand-label sheet (10 items drawn from the 50; no AI labels shown)', '',
             'For each item answer (a) and (b) from the item text alone. Same options as the audit prompt.', '']
    for p in packet:
        if p['audit_id'] not in blind_ids:
            continue
        sheet += [f"## {p['audit_id']} ({p['id']})", '', f"Question: {p['question']}", '', 'Sub-questions:',
                  *[f'- {q}' for q in p['sub_questions']], '',
                  'Gold-missing hop(s): ' + '; '.join(f"hop {m['hop']}: {m['sub_question']} -> {m['gold_answer']}"
                                                    for m in p['missing_hops']), '',
                  'Kept paragraphs:', *[f'- {x}' for x in p['kept_paragraphs']], '',
                  *[f'Request ({name}): {r}' for name, r in sorted(p['requests'].items())], '',
                  '(a) required and absent? [yes / answerable-from-kept / answerable-from-common-knowledge / label-wrong]: ____',
                  '(b) sft_s0 request asks for the missing fact? [yes / partly / no / no-request]: ____',
                  '(b) prompt_fewshot4 request asks for the missing fact? [yes / partly / no / no-request]: ____', '']
    (args.out / 'blind_sheet.md').write_text('\n'.join(sheet))
    counts = {s: sum(p['stratum'] == s for p in packet) for s in ('last_only', 'single_earlier', 'multi_gap')}
    print('AUDIT_PACKET', json.dumps(dict(items=len(packet), strata=counts, blind=sorted(blind_ids),
                                          pools={k: len(v) for k, v in by.items()})), flush=True)


if __name__ == '__main__':
    main()
