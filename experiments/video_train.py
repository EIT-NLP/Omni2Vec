"""Train either the controlled video-only ablation or the continuation experiment."""
import argparse
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import get_linear_schedule_with_warmup

from experiments.video_data import VideoEpoch, replay_inputs, decoded_candidate
from experiments.video_loss import inbatch_loss, replay_loss
from experiments.video_teacher import read_scores
from src.model.encoder import Encoder
from src.model.processor import item_from_pair
from train import cached_backward


def inbatch_updates(args, rank, world, device):
    epoch = VideoEpoch(args.epoch)
    teacher = json.loads(
        (args.scores / 'teacher.json').read_text())['key'] if args.objective != 'infonce' else None
    width = 64 // world
    local = slice(rank * width, (rank + 1) * width)
    for step in range(len(epoch.order)):
        table = epoch.batch(step)
        rows = table.to_pylist()
        ids = torch.tensor([r['pair_id'] if r['valid_record'] else -1 for r in rows], device=device)
        scores = None
        if args.objective != 'infonce':
            matrix = read_scores(args.scores / f'{step:05d}.npz', epoch.signature(table), teacher)
            scores = torch.from_numpy(matrix[local]).to(device)
        rng = random.Random(step)
        q = [item_from_pair(r, 'query', rng) for r in rows[local]]
        d = [item_from_pair(r, 'pos', rng) for r in rows[local]]

        def objective(q, d):
            return inbatch_loss(q, d, ids[local], ids, args.objective, scores)

        yield q, d, objective


def replay_updates(args, rank, world, device):
    plan, videos = replay_inputs(args.pairs)
    for block in plan['schedule']:
        batch = [plan['records'][name] for name in block]
        source = batch[0]['source']
        # All ranks share this source-local mapping. A document can be gold for several queries.
        keys = dict.fromkeys(v for row in batch for v in row['candidates'])
        index = {v: i for i, v in enumerate(keys)}
        width = len(batch) // world
        local = batch[rank * width:(rank + 1) * width]
        docs = list(dict.fromkeys(v for r in local for v in r['candidates']))
        local_index = {v: i for i, v in enumerate(docs)}

        def tensor(values):
            return torch.tensor(values, device=device)

        doc_ids = tensor([index[v] for v in docs])
        gold = tensor(sorted({index[v] for r in batch for v in r['gold']}))
        inputs, metadata = [], []
        for r in local:
            inputs.append({'text': r['text']})
            metadata.append(
                dict(gold_ids=tensor([index[v] for v in r['gold']]),
                     pool_indices=tensor([local_index[v] for v in r['candidates']]),
                     pool_gold=tensor([v in r['gold'] for v in r['candidates']]),
                     teacher_logits=tensor(r['teacher_logits'])))
        items = [
            dict(text='Understand the content of the provided video.',
                 video=decoded_candidate(videos[source, v]['paths'][0])) for v in docs
        ]

        def objective(q, d):
            return replay_loss(q, d, doc_ids, metadata, gold, args.objective == 'infonce_kl')

        yield inputs, items, objective


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='experiment', required=True)
    init = sub.add_parser('init', help='Write one fresh LoRA initialization for all three base runs')
    base = sub.add_parser('base')
    base.add_argument('--epoch', type=Path, required=True)
    base.add_argument('--initial-adapter',
                      dest='adapter',
                      type=Path,
                      help='Optional shared, untrained LoRA initialization')
    base.add_argument('--scores', type=Path)
    base.add_argument('--objective', choices=['infonce', 'kl', 'infonce_kl'], required=True)
    replay = sub.add_parser('replay')
    replay.add_argument('--pairs', type=Path, required=True)
    replay.add_argument('--objective', choices=['infonce', 'infonce_kl'], required=True)
    replay.add_argument('--adapter', type=Path, help='Continue the existing unmerged Omni2Vec-7B LoRA')
    for cmd in (init, base, replay):
        cmd.add_argument('--base', help='Qwen2.5-Omni-7B or local checkpoint')
        cmd.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.experiment == 'init':
        if int(os.environ.get('WORLD_SIZE', 1)) != 1 or args.output.exists():
            p.error('Initialize once on one device in a new directory')
        torch.manual_seed(20261128)
        args.size, args.adapter = '7b', None
        encoder = Encoder(args, torch.device('cuda', 0), training=True)
        encoder.save_adapter(args.output)
        return
    scratch = args.experiment == 'base'
    if scratch and args.objective != 'infonce' and not args.scores:
        p.error('KL objectives require --scores')
    if not scratch and not args.adapter:
        cfg = Path(args.base or '') / 'config.json'
        if not cfg.exists() or json.loads(cfg.read_text()).get('model_type') != 'qwen2_5_omni_thinker':
            p.error('Replay requires the trained --adapter or --base pointing to the merged release')
    args.size, args.max_length = '7b', 8192 if scratch else 2048
    args.video_frame_size = None if scratch else 224
    seed, steps, global_size = (20261128, 6543, 64) if scratch else (40638, 128, 8)
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    if global_size % world:
        p.error('World size must divide the global batch size')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Choose an empty run directory: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    torch.manual_seed(seed)
    encoder = Encoder(args, device, training=True)
    if scratch:
        factors = [p for name, p in encoder.named_parameters() if '.lora_B.' in name]
        if not factors or any(torch.count_nonzero(p) for p in factors):
            raise ValueError('Base ablations require a fresh LoRA with zero B factors')
    model = DistributedDataParallel(encoder, device_ids=[device.index],
                                    broadcast_buffers=False) if world > 1 else encoder
    torch.manual_seed(seed + rank)
    params = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5 if scratch else 2e-6, weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(opt, 654 if scratch else 12, steps)
    updates = inbatch_updates if scratch else replay_updates
    for step, (queries, docs, fn) in enumerate(updates(args, rank, world, device), 1):
        opt.zero_grad(set_to_none=True)
        loss = cached_backward(model, queries, docs, fn, device, 4 if scratch else 2)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step == 1 or step % 10 == 0:
            if world > 1:
                dist.all_reduce(loss)
            if rank == 0:
                print(f'step={step}/{steps} loss={loss.item()/world:.6f}', flush=True)
        if rank == 0 and (step == steps or step % (1024 if scratch else 64) == 0):
            final = args.output / ('final' if step == steps else f'step-{step}')
            tmp = final.with_suffix('.partial')
            encoder.save_adapter(tmp)
            tmp.rename(final)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
