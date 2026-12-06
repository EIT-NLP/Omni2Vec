"""Read the six video sources in the reference order, one global batch per step."""
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'configs'


def reference(name):
    with gzip.open(CONFIG / name, 'rt') as stream:
        return json.load(stream)


class VideoEpoch:

    def __init__(self, root):
        index = yaml.safe_load((root / 'dataset_config.yaml').read_text())
        self.order = reference('video_order.json.gz')
        self.files = {}
        for source, count in Counter(self.order).items():
            digest = index[source]['selection_sha256']
            store = pq.ParquetFile(root / 'batches' / (digest + '.parquet'))
            if store.num_row_groups != count or store.metadata.num_rows != count * 64:
                raise ValueError(f'{source} must have {count} packed batches of 64')
            self.files[source] = store
        offsets = Counter()
        self.slots = []
        for source in self.order:
            self.slots.append(offsets[source])
            offsets[source] += 1

    def batch(self, step):
        table = self.files[self.order[step]].read_row_group(self.slots[step]).combine_chunks()
        if table.num_rows != 64:
            raise ValueError(f'Invalid global batch at step {step}')
        return table

    @staticmethod
    def signature(table):
        # Includes texts, frame references, their order, positive IDs and padding masks.
        return hashlib.sha256(table.to_batches()[0].serialize()).hexdigest()


def replay_inputs(pairs):
    plan = reference('video_replay.json.gz')
    sources = {'video/' + r['source'] + '/retrieval' for r in plan['records'].values()}
    texts, videos = {}, {}
    store = pq.ParquetFile(pairs)
    for batch in store.iter_batches(
            columns=['global_dataset_name', 'sampling_group_id', 'query_text', 'pos_image']):
        for row in batch.to_pylist():
            if row['global_dataset_name'] not in sources:
                continue
            source = row['global_dataset_name'].split('/')[1]
            vid = row['sampling_group_id'].split(':', 1)[1]
            text = row['query_text']
            texts[source, hashlib.sha256(text.encode()).hexdigest()] = text
            videos[source, vid] = row['pos_image']
    for row in plan['records'].values():
        src = row['source']
        query = (src, row['query_sha256'])
        if query not in texts:
            raise ValueError(f'Replay query missing from {src} training pairs: {query[1]}')
        row['text'] = texts[query]
        if not set(row['gold']) <= set(row['candidates']) or not all(
            (src, v) in videos for v in row['candidates']):
            raise ValueError(f'Missing training video for {src}')
    return plan, videos


@lru_cache(maxsize=96)
def decoded_candidate(reference_path):
    from src.data.dataset.video_local_dataset import resolve_video_reference
    return resolve_video_reference({'paths': [reference_path]})['bytes']
