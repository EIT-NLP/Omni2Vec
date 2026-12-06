"""Build a complete MMEB-V3 submission from the results of one evaluation run."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

INVENTORY = Path(__file__).resolve().parents[1] / 'configs' / 'mmeb_v3_tasks.json'
PAGE_TASKS = ('MMLongBench-page', 'ViDoSeek-page')
METRIC = re.compile(r'(?:hit|ndcg(?:_linear|_exponential)?|precision|recall|f1|map)@\d+|mrr')
COUNTS = {'num_data', 'num_pred', 'queries', 'candidates'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(output, data):
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(output)


def task_metrics(path, family):
    raw = read(path)
    primary = 'ndcg_linear@5' if family in ('text', 'visdoc') else 'hit@1'
    if primary not in raw:
        raise ValueError(f'{path.name} is missing {primary}')
    scores = {}
    for key, value in raw.items():
        if key in COUNTS:
            if type(value) is not int or value <= 0:
                raise ValueError(f'{path.name} has an invalid {key}')
        elif METRIC.fullmatch(key):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 + 1e-12:
                raise ValueError(f'{path.name} has an invalid {key} (expected a fraction)')
        else:
            continue
        scores[key] = value
    if 'num_data' in scores and scores.get('num_pred') != scores['num_data']:
        raise ValueError(f'{path.name} has incomplete predictions')
    return scores


def collect(root, fixed_pages=None):
    expected = read(INVENTORY)
    result, steps = {}, set()
    for family, tasks in expected.items():
        folders = [p for p in [root / family, *root.glob(f'eval_{family}{len(tasks)}_ckpt*')] if p.is_dir()]
        if len(folders) != 1:
            raise ValueError(f'Expected one result directory for {family}, found {len(folders)}')
        folder, = folders
        if folder.name != family:
            steps.add(folder.name.split('_ckpt')[-1])
        files = {}
        for path in sorted(folder.rglob('*_score.json')):
            task = path.name.removesuffix('_score.json')
            if family == 'audio' and task == 'TUTSound-hard':
                task = 'TUTSound(hard)'
            if family == 'visdoc' and task in PAGE_TASKS:
                # Historical directories used these names with the original page judgments.
                # Accept only explicitly versioned scores for the two corrected tasks.
                continue
            if task not in tasks or task in files:
                raise ValueError(f'Unexpected or duplicate {family} score: {task}')
            files[task] = path
        if family == 'visdoc' and fixed_pages is not None:
            for base in PAGE_TASKS:
                name = base + '-fixed'
                path = fixed_pages / (name + '_score.json')
                if name in files or not path.is_file():
                    raise ValueError(f'Expected exactly one corrected score file for {name}')
                files[name] = path
        missing = set(tasks) - files.keys()
        if missing:
            raise ValueError(f'Missing {family} scores: {", ".join(sorted(missing))}')
        result[family] = {task: task_metrics(files[task], family) for task in tasks}
    if len(steps) > 1:
        raise ValueError('The input directories contain different checkpoints')
    return result


def metadata(path):
    raw = read(path)
    raw = raw.get('metadata', raw)
    fields = ('model_name', 'model_backbone', 'model_size', 'embedding_dimension', 'max_length_tokens',
              'model_release_date', 'url', 'contact')
    meta = {key: raw.get(key) for key in fields}
    if not meta['model_name'] or not meta['model_backbone']:
        raise ValueError('Model name and backbone are required')
    for key in ('model_name', 'model_backbone', 'contact'):
        if str(meta[key] or '').startswith(('/', '~', '\\')) or re.search(r'[A-Za-z]:[\\/]', str(meta[key])):
            raise ValueError(f'Expected public metadata in {key}')
    if meta['url']:
        url = urlsplit(meta['url'])
        if url.scheme not in ('https', 'http') or not url.hostname:
            raise ValueError('Expected a public HTTP(S) project or model URL')
    if not math.isfinite(float(meta['model_size'])) or float(meta['model_size']) <= 0:
        raise ValueError('Model size must be a positive number in billions')
    for key in ('embedding_dimension', 'max_length_tokens'):
        if meta[key] is not None and (type(meta[key]) is not int or meta[key] <= 0):
            raise ValueError(f'Invalid {key}')
    if meta['model_release_date']:
        datetime.strptime(meta['model_release_date'], '%Y-%m-%d')
    # The Space parses this field with %Y-%m-%dT%H:%M:%S.%f.
    meta.update(data_source='Self-Reported',
                report_generated_date=datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec='microseconds'))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True, help='Results from a single checkpoint')
    parser.add_argument('--metadata', type=Path, required=True, help='Model metadata or a previous report')
    parser.add_argument('--fixed-pages', type=Path, help='Directory with the two corrected VisDoc score files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metrics = collect(args.results, args.fixed_pages)
    write_json(args.output, dict(metadata=metadata(args.metadata), metrics=metrics))
    print(f'Wrote {sum(map(len, metrics.values()))} task scores to {args.output.name}')


if __name__ == '__main__':
    main()
