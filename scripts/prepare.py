"""Download and validate inputs on the pod; expose only permitted input fields."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

DATA_FILE = 'musique_full_v1.0_dev.jsonl'
DATA_SHA256 = '8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a'
# Per-file pins: sha256, items, pairs, single-gap deficient items (S1).
SPLITS = {DATA_FILE: (DATA_SHA256, 4834, 2417, 1219),
          'musique_full_v1.0_train.jsonl':
              ('b1cd998f7e0e2838d6fda024e4ad1eb0e7fc3edefdadb0bd9b5b10b0907f2034', 39876, 19938, 10732)}
FORMAT = '''Answer in exactly this format, one line per sub-question, then one final line:
1. settled: <short answer>   (or)   1. missing
...
k. settled: <short answer>   (or)   k. missing
Final: <short answer>   (or)   Request: <one question asking for the missing fact>'''


NONE_FORMAT = '''Answer in exactly one line:
Final: <short answer>   (or)   Request: <one question asking for the missing fact>'''
TREE_FORMAT = '''Answer in exactly this format, one line per sub-question, then one final line:
1. settled: <short answer>   (or)   1. missing   (or)   1. blocked
...
k. settled: <short answer>   (or)   k. missing   (or)   k. blocked
Final: <short answer>   (or)   Request: <one question asking for the missing fact>'''


def model_messages(item, instruction, variant='checklist'):
    paragraphs = '\n\n'.join(f"Paragraph {j}\nTitle: {p['title']}\n{p['paragraph_text']}"
                              for j, p in enumerate(item['paragraphs'], 1))
    questions = '\n'.join(f"{j}. {q['question']}" for j, q in enumerate(item['question_decomposition'], 1))
    inputs = f"Paragraphs:\n{paragraphs}\n\nQuestion: {item['question']}\n\nSub-questions:\n{questions}"
    format_block = FORMAT
    if variant == 'none':
        inputs = f"Paragraphs:\n{paragraphs}\n\nQuestion: {item['question']}"
        format_block = NONE_FORMAT
    elif variant == 'tree':
        numbered = []
        for j, q in enumerate(item['question_decomposition'], 1):
            deps = sorted({int(k) for k in re.findall(r'#(\d+)', q['question'])})
            note = ', '.join(map(str, deps)) if deps else 'none'
            numbered.append(f"{j}. (depends on {note}) {q['question']}")
        inputs = f"Paragraphs:\n{paragraphs}\n\nQuestion: {item['question']}\n\nSub-questions:\n" + '\n'.join(numbered)
        format_block = TREE_FORMAT
    return [{'role': 'system', 'content': instruction}, {'role': 'user', 'content': inputs + '\n\n' + format_block}]


def output_row(item, raw):
    return dict(id=item['id'], twin='complete' if item['answerable'] else 'deficient',
                question=item['question'], sub_questions=[q['question'] for q in item['question_decomposition']],
                gold_statuses=['settled' if item['answerable'] or q['paragraph_support_idx'] is not None else 'missing'
                               for q in item['question_decomposition']],
                answer=item['answer'], answer_aliases=item['answer_aliases'],
                paragraph_titles=[p['title'] for p in item['paragraphs']], raw_output=raw)


def load_data(path):
    sha256, n_items, n_pairs, n_s1 = SPLITS[Path(path).name]
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha256, 'dataset sha256 mismatch'
    rows = [json.loads(line) for line in raw.splitlines()]
    pairs = defaultdict(list)
    for row in rows:
        pairs[row['id']].append(row)
    assert len(rows) == n_items and len(pairs) == n_pairs, 'dataset counts disagree'
    for twins in pairs.values():
        assert len(twins) == 2 and {r['answerable'] for r in twins} == {True, False}
        assert twins[0]['question'] == twins[1]['question']
        for r in twins:
            assert 2 <= len(r['question_decomposition']) <= 4
            missing = sum(q['paragraph_support_idx'] is None for q in r['question_decomposition'])
            assert (missing == 0) == r['answerable']
    s1 = sum(not r['answerable'] and sum(q['paragraph_support_idx'] is None
                                       for q in r['question_decomposition']) == 1 for r in rows)
    assert s1 == n_s1, 'S1 count disagrees'
    print(f'DATA_OK items={len(rows)} pairs={len(pairs)} S1={s1} sha256={sha256}', flush=True)
    return rows


def download(out):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    import inspect
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    api = HfApi()
    data_revision = api.dataset_info('voidful/MuSiQue').sha
    model_revision = api.model_info('Qwen/Qwen3.5-4B').sha
    data = hf_hub_download('voidful/MuSiQue', DATA_FILE, repo_type='dataset', revision=data_revision)
    model = snapshot_download('Qwen/Qwen3.5-4B', revision=model_revision,
                              allow_patterns=['*.json', '*.jinja', '*.safetensors', '*.txt'])
    load_data(data)
    tokenizer = AutoTokenizer.from_pretrained(model, padding_side='left')
    config = AutoConfig.from_pretrained(model).get_text_config()
    assert config.model_type == 'qwen3_5_text'
    assert 'logits_to_keep' in inspect.signature(Qwen3_5ForCausalLM.forward).parameters
    assert tokenizer.convert_tokens_to_ids('<|im_end|>') == 248046
    assert tokenizer.convert_tokens_to_ids('<|endoftext|>') == 248044
    manifest = dict(data_path=data, model_path=model, dataset_sha256=DATA_SHA256,
                    dataset_revision=data_revision, model_revision=model_revision)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'inputs.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('CPU_PREFLIGHT_OK', json.dumps(manifest), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    download(parser.parse_args().out)
