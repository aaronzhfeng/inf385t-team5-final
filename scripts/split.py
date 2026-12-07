"""Fixed validation slice of train pairs: the first 500 pair ids in sha256(id) order."""
import argparse
import hashlib
import json
from pathlib import Path

VAL_PAIRS = 500


def val_ids(pair_ids, n=VAL_PAIRS):
    unique = sorted(set(pair_ids), key=lambda i: (hashlib.sha256(i.encode()).hexdigest(), i))
    assert len(unique) >= n, 'not enough pairs for the validation slice'
    return unique[:n]


def load_val_ids(path):
    data = json.loads(Path(path).read_text())
    return data['ids'] if isinstance(data, dict) else data


def main(argv=None):
    from prepare import SPLITS, load_data
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, default=Path('inputs/train.json'))
    parser.add_argument('--out', type=Path, default=Path('inputs/val_ids.json'))
    parser.add_argument('--n', type=int, default=VAL_PAIRS)
    args = parser.parse_args(argv)
    manifest = json.loads(args.inputs.read_text())
    rows = load_data(manifest['data_path'])
    ids = val_ids([r['id'] for r in rows], args.n)
    record = dict(rule='sort train pair ids by sha256(id) hex digest, take the first n',
                  n=len(ids), dataset_sha256=SPLITS[Path(manifest['data_path']).name][0],
                  dataset_revision=manifest['dataset_revision'], ids=ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + '\n')
    print(f'VAL_IDS pairs={len(ids)} items={2 * len(ids)} out={args.out}', flush=True)


if __name__ == '__main__':
    main()
