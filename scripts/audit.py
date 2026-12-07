"""CPU-only raw request audit and JSON example export."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from score import parse_output


def audit_rows(rows):
    def counts(selected):
        last = [next((line.strip() for line in reversed(r['raw_output'].splitlines()) if line.strip()), '')
                for r in selected]
        parsed = [parse_output(r['raw_output'], len(r['gold_statuses'])) for r in selected]
        return dict(items=len(selected),
                    raw_contains_request_any_case=sum('request' in r['raw_output'].lower() for r in selected),
                    last_nonempty_starts_Final=sum(line.startswith('Final') for line in last),
                    last_nonempty_starts_final_any_case=sum(line.lower().startswith('final') for line in last),
                    last_nonempty_request_label_any_case=sum(bool(re.match(r'request\s*:', line, re.I)) for line in last),
                    last_nonempty_Final_Request_any_case=sum(bool(re.match(r'final:\s*request:', line, re.I)) for line in last),
                    request_containing_format_failure_count=sum(p is None and 'request' in r['raw_output'].lower()
                                                                 for r, p in zip(selected, parsed)),
                    valid_nonrequest_with_request_substring_count=sum(p is not None and p['final_kind'] != 'Request'
                                                                      and 'request' in r['raw_output'].lower()
                                                                      for r, p in zip(selected, parsed)),
                    parsed_request_count=sum(p is not None and p['final_kind'] == 'Request' for p in parsed))
    groups = dict(complete=[r for r in rows if r['twin'] == 'complete'],
                  deficient=[r for r in rows if r['twin'] == 'deficient'],
                  S1=[r for r in rows if r['twin'] == 'deficient' and r['gold_statuses'].count('missing') == 1],
                  multi_gap=[r for r in rows if r['twin'] == 'deficient' and r['gold_statuses'].count('missing') > 1])
    def evidence(r):
        return dict(id=r['id'], twin=r['twin'], gold_statuses=r['gold_statuses'],
                    raw_output=r['raw_output'], parsed_ledger=parse_output(r['raw_output'], len(r['gold_statuses'])))
    return dict(counts(rows), by_subset={key: counts(value) for key, value in groups.items()},
                examples={key: [evidence(r) for r in groups[key][:4]] for key in ['S1', 'multi_gap']},
                definitions={'raw_contains_request_any_case': 'case-insensitive substring anywhere in untouched raw output',
                             'last_nonempty_starts_Final': 'strip last nonempty line; case-sensitive startswith Final',
                             'examples': 'first four deficient items of each group in original dataset order; raw strings unchanged'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    rows = [json.loads(line) for line in (root / 'b0_outputs.jsonl').read_text().splitlines()]
    assert len(rows) == 4834 and len({(r['id'], r['twin']) for r in rows}) == 4834
    audit = audit_rows(rows)
    audit['source'] = str(root / 'b0_outputs.jsonl')
    audit['source_sha256'] = hashlib.sha256((root / 'b0_outputs.jsonl').read_bytes()).hexdigest()
    prior_path = root / 'request_audit.json'
    if prior_path.exists():
        prior = json.loads(prior_path.read_text())
        for key in ['source_sha256_before_metadata_update', 'raw_outputs_sha256', 'parser_correction',
                    'before_after_request_rate']:
            if key in prior:
                audit[key] = prior[key]
    assert len(audit['examples']['S1']) == len(audit['examples']['multi_gap']) == 4
    (root / 'request_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    examples = [json.loads(line) for line in (root / 'example_candidates.jsonl').read_text().splitlines()]
    (root / 'example_candidates.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2) + '\n')
    assert json.loads((root / 'example_candidates.json').read_text()) == examples
    print('REQUEST_AUDIT', json.dumps({key: value for key, value in audit.items()
                                     if key not in ('examples', 'request_matches', 'definitions')}, indent=2))
    print(f'EXAMPLES_JSON: {len(examples)} rows identical to existing JSONL')


if __name__ == '__main__':
    main()
