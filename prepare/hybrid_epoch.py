"""Prepare global batches of 512 for the Qwen3.5 + audio backbone experiment."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'configs'
BATCH = 512


def prepare(epoch, output, reference_inputs=None):
    index = yaml.safe_load((epoch / 'dataset_config.yaml').read_text())
    templates = {}
    public_rows = {}
    for source, entry in index.items():
        raw = Path(entry['selection_manifest']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['selection_sha256']:
            raise ValueError(f'Selection changed for {source}')
        spec = json.loads(raw)
        rows = spec.pop('selection')
        if reference_inputs is None:
            public_rows[source] = rows
        templates[source] = spec

    if reference_inputs is not None:
        with gzip.open(CONFIG / 'hybrid_passes.json.gz', 'rt') as stream:
            plan = json.load(stream)
        overrides = yaml.safe_load(reference_inputs.read_text()) or {}
        for source, override in overrides.items():
            if source not in plan['sources']:
                raise ValueError(f'Unknown reference source {source}')
            override = dict(override)
            if 'shard_dir' in override:
                directory = Path(override.pop('shard_dir'))
                override['files'] = [str(directory / name) for name in plan['sources'][source]['shards']]
            templates[source] = {**templates.get(source, {}), **override}
        for source, ref in plan['sources'].items():
            spec = templates.get(source, {})
            files = list(map(Path, spec.get('files', [])))
            if [f.name for f in files] != ref['shards'] or not all(f.exists() for f in files):
                raise ValueError(f'Supply the reference shards for {source}, in their original order')
            spec.setdefault('family', ref['family'])
            spec.setdefault('original_parser', ref['parser'])
            spec.setdefault('kind', ref['kind'])
            if ref['parser'] == 'audio_pair':
                spec['original_parser'] = 'audio_pair'
        passes, order = plan['passes'], plan['schedule']
    else:
        passes, order = {}, []
        for source, rows in public_rows.items():
            n = len(rows)
            padded = ((n + BATCH - 1) // BATCH) * BATCH
            passes[source] = dict(source=source, rows=n, padded=padded, seed=templates[source]['seed'])
            order.extend([source] * (padded // BATCH))
        random.Random(20261119).shuffle(order)

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        target = Path(staging) / 'epoch'
        selections = target / 'selections'
        selections.mkdir(parents=True)
        config = {}
        blocks = Counter(order)
        with np.load(CONFIG / 'hybrid_positions.npz', allow_pickle=False) as positions:
            for name, p in passes.items():
                source = p['source']
                if reference_inputs is None:
                    rows = public_rows.pop(source)
                else:
                    rows = positions[p['slot']].T.cumsum(axis=0).tolist()
                if len(rows) != p['rows'] or blocks[name] * BATCH != p['padded']:
                    raise ValueError(f'Pass length differs from the schedule for {name}')
                spec = {**templates[source], 'selection': rows, 'original_source': source, 'name': name,
                        'selected_rows': len(rows), 'padded_rows': p['padded'],
                        'global_batch_size': BATCH, 'seed': p['seed']}
                path = selections / (name.replace('/', '__') + '.json')
                raw = json.dumps(spec, ensure_ascii=False, separators=(',', ':')).encode()
                path.write_bytes(raw)
                config[name] = dict(family=spec['family'], dataset_parser='capped_epoch',
                                    selection_manifest=str(output.resolve() / 'selections' / path.name),
                                    selection_sha256=hashlib.sha256(raw).hexdigest(), weight=len(rows))
        total = sum(p['rows'] for p in passes.values())
        schedule = dict(global_batch_size=BATCH, optimizer_steps=len(order), source_schedule=order,
                        valid_rows=total, padding_rows=len(order) * BATCH - total)
        (target / 'source_schedule.json').write_text(json.dumps(schedule, indent=2) + '\n')
        (target / 'dataset_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        target.rename(output)
    print(f"{len(order)} steps, {total} valid exposures, {schedule['padding_rows']} masked positions")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epoch', type=Path, required=True, help='A prepared Omni2Vec epoch')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-inputs', type=Path, help='YAML binding the historical shards and supplemental sources')
    args = parser.parse_args()
    prepare(args.epoch, args.output, args.reference_inputs)
