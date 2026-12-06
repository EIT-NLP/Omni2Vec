"""Rescore saved global page rankings against the two corrected MMEB-V3 VisDoc test splits."""
import argparse
from collections import defaultdict
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path

import lance
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from prepare.leaderboard import PAGE_TASKS, write_json


def upstream_rows(root, table, columns):
    shards = sorted((root / table).glob('test-*.parquet'))
    if not shards:
        raise FileNotFoundError(f'Missing {table} test shards for {root.name}')
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(columns=columns, batch_size=16):
            yield from batch.to_pylist()


def native_rows(root, table, columns):
    source = lance.dataset(root / (table + '.lance'))
    for batch in source.scanner(columns=columns, batch_size=16).to_batches():
        yield from batch.to_pylist()


def unique(mapping, key, value):
    if key in mapping:
        raise ValueError(f'Duplicate ID {key}')
    mapping[key] = value


def images(root, fixed):
    if fixed:
        for row in upstream_rows(root, 'corpus', ['corpus-id', 'image']):
            yield str(row['corpus-id']), row['image']['bytes']
    else:
        for row in native_rows(root, 'candidates', ['id', 'images']):
            image, = row['images']
            yield str(row['id']), image


def image_hashes(root, fixed, compare_pixels=None):
    hashes = {}
    for cid, image in images(root, fixed):
        if compare_pixels is None:
            value = hashlib.sha256(image).digest()
        elif cid in compare_pixels:
            with Image.open(io.BytesIO(image)) as source:
                rgb = source.convert('RGB')
                value = (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
        else:
            continue
        unique(hashes, cid, value)
    return hashes


def verified_judgments(native, fixed):
    queries, updated = {}, {}
    for row in native_rows(native, 'queries', ['id', 'text']):
        unique(queries, str(row['id']), row['text'])
    for row in upstream_rows(fixed, 'queries', ['query-id', 'query']):
        unique(updated, str(row['query-id']), row['query'])
    # The released Lance bundles prepend one space to every original query.
    if queries.keys() != updated.keys() or not any(
        all(queries[q] == prefix + text for q, text in updated.items()) for prefix in ('', ' ')
    ):
        raise ValueError('Query IDs or texts changed; encode the corrected split')

    original = image_hashes(native, False)
    corrected = image_hashes(fixed, True)
    if original.keys() != corrected.keys():
        raise ValueError('The corrected corpus has different candidate IDs')
    changed = {cid for cid in original if original[cid] != corrected[cid]}
    if changed and image_hashes(native, False, changed) != image_hashes(fixed, True, changed):
        raise ValueError('Candidate page pixels changed; encode the corrected split')

    qrels = defaultdict(dict)
    for row in upstream_rows(fixed, 'qrels', ['query-id', 'corpus-id', 'score']):
        q, c, score = str(row['query-id']), str(row['corpus-id']), row['score']
        if q not in updated or c not in corrected:
            raise ValueError(f'Unknown ID in corrected relevance judgments: {q}, {c}')
        if score > 0:
            qrels[q][c] = max(score, qrels[q].get(c, 0))
    if qrels.keys() != queries.keys():
        raise ValueError('Incomplete corrected relevance judgments')
    return qrels, set(corrected)


def rescore(predictions, qrels, corpus, scorer):
    values = defaultdict(list)
    seen = set()
    with predictions.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            q = str(row['query'])
            ranking = [str(cid) for cid in row['prediction']]
            if q not in qrels or q in seen or len(ranking) != len(corpus) or set(ranking) != corpus:
                raise ValueError(f'Expected one complete global ranking per query: {q}')
            seen.add(q)
            gold = qrels[q]
            case = dict(prediction=ranking, label=list(gold), rel_scores=list(gold.values()))
            for key, value in scorer.evaluate([case]).items():
                values[key].append(value)
    if seen != qrels.keys():
        raise ValueError('Saved predictions do not cover all corrected queries')
    return {**{k: float(np.mean(v)) for k, v in values.items()}, 'num_pred': len(seen), 'num_data': len(qrels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='VisDoc directory with *_pred.jsonl')
    parser.add_argument('--evaluated-data', type=Path, required=True, help='Evaluated visdoc-tasks directory')
    parser.add_argument('--fixed-data', type=Path, required=True, help='Parent of the two *-page-fixed datasets')
    parser.add_argument('--vlm2vec', type=Path, required=True, help='Checkout of the official VLM2Vec repository')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    script = args.vlm2vec / 'src/utils/eval_utils/metrics.py'
    spec = spec_from_file_location('mmeb_ranking_metrics', script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    scorer = module.RankingMetrics(['hit', 'ndcg', 'precision', 'recall', 'f1', 'map', 'mrr'])
    for name in PAGE_TASKS:
        fixed = name + '-fixed'
        gold, corpus = verified_judgments(args.evaluated_data / name, args.fixed_data / fixed)
        scores = rescore(args.predictions / (name + '_pred.jsonl'), gold, corpus, scorer)
        write_json(args.output / (fixed + '_score.json'), scores)
        print(f"{fixed}: {len(gold)} queries, {len(corpus)} pages, nDCG@5 {scores['ndcg_linear@5']:.6f}")


if __name__ == '__main__':
    main()
