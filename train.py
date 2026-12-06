"""Train an Omni2Vec encoder in a single run."""
import argparse
from collections import Counter
from contextlib import nullcontext
from itertools import islice
import json
import os
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import get_linear_schedule_with_warmup
import yaml

from src.loss import TaskAwareContrastiveLoss
from src.model.encoder import load_encoder, model_arguments
from src.model.processor import item_from_pair


def batch_order(plan, steps=None, seed=42):
    offsets = Counter()
    order = []
    for source in plan['source_schedule']:
        order.append((source, offsets[source]))
        offsets[source] += 1
    if not order or len(order) != plan['optimizer_steps']:
        raise ValueError('Packed schedule has an inconsistent number of updates')
    if steps is None or steps == len(order):
        return order
    if steps < 1:
        raise ValueError('optimizer_steps must be positive')
    if steps < len(order):
        return order[:steps]

    # Replay full row groups when possible so masked padding is not oversampled.
    size = plan['global_batch_size']
    counts = plan.get('source_rows', {})
    full = [(source, group) for source, group in order
            if source not in counts or (group + 1) * size <= counts[source]['selected_rows']]
    pool = full or order
    rng = random.Random(seed)
    cycles, remainder = divmod(steps - len(order), len(pool))
    extra = pool * cycles + rng.sample(pool, remainder)
    order.extend(extra)
    rng.shuffle(order)
    return order


def batches(epoch, rank, world, *, steps=None, seed=42):
    plan = json.loads((epoch / 'source_schedule.json').read_text())
    sources = yaml.safe_load((epoch / 'dataset_config.yaml').read_text())
    size = plan['global_batch_size']
    if size % world:
        raise ValueError('The global batch size must be divisible by the world size')
    files = {}
    local = size // world
    for source, group in batch_order(plan, steps, seed):
        if source not in files:
            digest = sources[source]['selection_sha256']
            files[source] = pq.ParquetFile(epoch / 'batches' / (digest + '.parquet'))
        store = files[source]
        if store.metadata.row_group(group).num_rows != size:
            raise ValueError(f'Incomplete global batch for {source}')
        parts = store.iter_batches(row_groups=[group], batch_size=local, use_threads=False)
        batch = next(islice(parts, rank, None))
        if len(batch) != local:
            raise ValueError(f'Incomplete local batch for {source}')
        yield batch.to_pylist()


def sides(batch, rng, device):
    queries, docs, ids, tasks, valid = [], [], [], [], []
    for row in batch:
        queries.append(item_from_pair(row, 'query', rng))
        docs.append(item_from_pair(row, 'pos', rng))
        ids.append(row['pair_id'])
        tasks.append(row['task_id'])
        valid.append(row['valid_record'])
    query_meta = [torch.tensor(x, device=device) for x in (ids, tasks, valid)]
    for row in batch:
        if row['valid_record'] and (row.get('neg_text') or row.get('neg_image')):
            docs.append(item_from_pair(row, 'neg', rng))
            ids.append(row['negative_pair_id'])
            tasks.append(row['task_id'])
            valid.append(True)
    doc_meta = [torch.tensor(x, device=device) for x in (ids, tasks, valid)]
    return queries, docs, query_meta, doc_meta


def backward(model, criterion, batch, rng, device, chunk_size):
    queries, docs, query_meta, doc_meta = sides(batch, rng, device)
    def objective(q, d):
        return criterion(q, d, *query_meta, *doc_meta)

    return cached_backward(model, queries, docs, objective, device, chunk_size, separate_sides=False)


def cached_backward(model, queries, docs, objective, device, chunk_size, separate_sides=True):
    sides = (queries, docs) if separate_sides else (queries + docs,)
    chunks = [side[i:i + chunk_size] for side in sides
              for i in range(0, len(side), chunk_size)]
    states, cached = [], []
    with torch.no_grad():
        for chunk in chunks:
            states.append((torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
            cached.append(model(chunk))
    leaf = torch.cat(cached).requires_grad_()
    q, d = leaf.split([len(queries), len(docs)])
    loss = objective(q, d)
    gradient, = torch.autograd.grad(loss, leaf)
    grads = gradient.split([len(chunk) for chunk in chunks])
    for i, (chunk, grad, (cpu, gpu)) in enumerate(zip(chunks, grads, states)):
        sync = model.no_sync() if hasattr(model, 'no_sync') and i + 1 < len(chunks) else nullcontext()
        with torch.random.fork_rng(devices=[device] if gpu is not None else []), sync:
            torch.set_rng_state(cpu)
            if gpu is not None:
                torch.cuda.set_rng_state(gpu, device)
            model(chunk).backward(grad)
    return loss.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser, hybrid=True)
    parser.add_argument('--recipe', type=Path,
                        default=Path(__file__).resolve().parent / 'configs' / 'omni2vec.yaml',
                        help='Single-stage training recipe for Omni2Vec-3B and Omni2Vec-7B')
    parser.add_argument('--epoch', type=Path, default=Path('data/epoch'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, default=2)
    parser.add_argument('--save-every', type=int, default=2000)
    args = parser.parse_args()
    if min(args.chunk_size, args.save_every) < 1:
        parser.error('chunk size and save interval must be positive')
    hybrid = args.size == 'hybrid'
    schedule = json.loads((args.epoch / 'source_schedule.json').read_text())
    if hybrid:
        recipe = dict(optimizer_steps=schedule['optimizer_steps'], global_batch_size=512,
                      seed=42, learning_rate=1e-5, weight_decay=0., temperature=.02)
    else:
        recipe = yaml.safe_load(args.recipe.read_text())
    steps, seed = recipe['optimizer_steps'], recipe['seed']
    if type(steps) is not int or steps < 1:
        parser.error('optimizer_steps must be a positive integer')
    if schedule['global_batch_size'] != recipe['global_batch_size']:
        parser.error(f"Expected packed batches of {recipe['global_batch_size']}, found {schedule['global_batch_size']}")
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))) if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise FileExistsError(f'Choose an empty output directory: {args.output}')
    if world > 1:
        dist.barrier()
    torch.manual_seed(seed)
    encoder = load_encoder(args, device, training=True)
    model = DistributedDataParallel(encoder, device_ids=[device.index] if device.type == 'cuda' else None,
                                    broadcast_buffers=False) if world > 1 else encoder
    torch.manual_seed(seed + rank)
    rng = random.Random(seed + rank)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=recipe['learning_rate'], weight_decay=recipe['weight_decay'])
    if hybrid:
        from transformers import get_cosine_with_min_lr_schedule_with_warmup
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(opt, min(125, steps-1), steps, min_lr=1e-6)
    else:
        scheduler = get_linear_schedule_with_warmup(opt, min(recipe['warmup_steps'], steps - 1), steps)
    loss_fn = TaskAwareContrastiveLoss(temperature=recipe['temperature'])
    for step, batch in enumerate(batches(args.epoch, rank, world, steps=steps, seed=seed), 1):
        opt.zero_grad(set_to_none=True)
        loss = backward(model, loss_fn, batch, rng, device, args.chunk_size)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if rank == 0 and (step == 1 or step % 10 == 0):
            print(f'step={step}/{steps} loss={loss.item():.4f}', flush=True)
        if rank == 0 and (step == steps or step % args.save_every == 0):
            directory = args.output / ('final' if step == steps else f'step-{step}')
            tmp = directory.with_suffix('.partial')
            encoder.save_adapter(tmp)
            tmp.rename(directory)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
