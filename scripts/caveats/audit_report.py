"""Summarize the two AI auditors: counts per question and stratum, inter-auditor agreement, and reward agreement.

Reads results/caveats/audit/{audit_packet.json,auditor1.csv,auditor2.csv} and, when present,
results/caveats/rewards/audit50_items.csv. Writes results/caveats/audit/REPORT.md and audit.json.
"""
from collections import Counter
import csv
import json
from pathlib import Path

A = Path('results/caveats/audit')
QUESTIONS = [('a_label', ['yes', 'answerable_from_kept', 'answerable_from_common_knowledge', 'label_wrong']),
             ('b_sft_label', ['yes', 'partly', 'no', 'no_request']),
             ('b_fewshot_label', ['yes', 'partly', 'no', 'no_request'])]
STRATA = ['last_only', 'single_earlier', 'multi_gap']


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    packet = {p['audit_id']: p for p in json.loads((A / 'audit_packet.json').read_text())}
    aud = {}
    for i in (1, 2):
        rows = {r['audit_id']: r for r in csv.DictReader((A / f'auditor{i}.csv').open())}
        assert set(rows) == set(packet), f'auditor{i}: ids differ from the packet'
        aud[i] = rows
    ids = sorted(packet)
    out = {'n': len(ids), 'counts': {}, 'agreement': {}, 'by_stratum': {}}
    lines = ['# AI audit of 50 dev deficient items: counts and agreement', '',
             'Two independent AI auditors (auditor1: Claude default model; auditor2: Claude Sonnet) labelled every item',
             'with the prompt in AUDITOR_PROMPT.md. Packet: rx 1117-235115-4352 (fixed seed). Values only; no reading.',
             'Request lines come from the strict checklist parse (the one score.py uses); an unparsed line is labelled',
             'no_request by rule, even when its text reads as a request (A05 and A17 prompt_fewshot4).',
             'Denominators: every count is over all 50 items; "yes" in (b) includes only parsed Request lines.', '']
    for q, labels in QUESTIONS:
        lines += [f'## {q}', '', '| label | auditor1 | auditor2 | both agree |', '|---|---|---|---|']
        out['counts'][q] = {}
        for lab in labels:
            c1 = sum(aud[1][i][q] == lab for i in ids)
            c2 = sum(aud[2][i][q] == lab for i in ids)
            cb = sum(aud[1][i][q] == lab == aud[2][i][q] for i in ids)
            out['counts'][q][lab] = dict(auditor1=c1, auditor2=c2, both=cb)
            lines.append(f'| {lab} | {c1}/50 | {c2}/50 | {cb}/50 |')
        x, y = [aud[1][i][q] for i in ids], [aud[2][i][q] for i in ids]
        agree = sum(a == b for a, b in zip(x, y))
        k = kappa(x, y)
        out['agreement'][q] = dict(agree=agree, n=len(ids), kappa=k)
        lines += ['', f'Agreement: {agree}/50; Cohen kappa {k:.3f}.' if k is not None else f'Agreement: {agree}/50.', '']
        lines += ['| stratum | n | auditor1 yes | auditor2 yes | both yes |', '|---|---|---|---|---|']
        out['by_stratum'][q] = {}
        for s in STRATA:
            sid = [i for i in ids if packet[i]['stratum'] == s]
            y1 = sum(aud[1][i][q] == 'yes' for i in sid)
            y2 = sum(aud[2][i][q] == 'yes' for i in sid)
            yb = sum(aud[1][i][q] == 'yes' == aud[2][i][q] for i in sid)
            out['by_stratum'][q][s] = dict(n=len(sid), auditor1_yes=y1, auditor2_yes=y2, both_yes=yb)
            lines.append(f'| {s} | {len(sid)} | {y1}/{len(sid)} | {y2}/{len(sid)} | {yb}/{len(sid)} |')
        lines.append('')
    rew = A.parent / 'rewards' / 'audit50_items.csv'
    if rew.exists():
        rows = list(csv.DictReader(rew.open()))
        col = {'sft_s0': 'b_sft_label', 'prompt_fewshot4': 'b_fewshot_label'}
        lines += ['## Reward agreement with the auditors (b) labels', '',
                  'A request counts as "asks for the missing fact" when both auditors label it yes. Each reward counts',
                  'it when it gives full credit (1). Only items where the system wrote a parsed Request enter.', '',
                  '| reward | agree with both-auditor label | agree with auditor1 | agree with auditor2 |', '|---|---|---|---|']
        out['reward_agreement'] = {}
        for reward in ('identity_strict', 'identity_lenient', 'verifier', 'behavior'):
            n = ab = a1 = a2 = 0
            for r in rows:
                q = col[r['system'].split('/')[0]]
                l1, l2 = aud[1][r['audit_id']][q], aud[2][r['audit_id']][q]
                if 'no_request' in (l1, l2) or not r['final_line'].startswith('Request'):
                    continue
                full = float(r[reward]) >= 1
                n += 1
                ab += full == (l1 == 'yes' and l2 == 'yes')
                a1 += full == (l1 == 'yes')
                a2 += full == (l2 == 'yes')
            out['reward_agreement'][reward] = dict(n=n, both=ab, auditor1=a1, auditor2=a2)
            lines.append(f'| {reward} | {ab}/{n} | {a1}/{n} | {a2}/{n} |')
        lines.append('')
    lines += ['## Per-item labels', '', 'See auditor1.csv and auditor2.csv (reasons included) and audit_packet.json.', '']
    (A / 'REPORT.md').write_text('\n'.join(lines))
    (A / 'audit.json').write_text(json.dumps(out, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
