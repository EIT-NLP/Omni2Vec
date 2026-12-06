"""Cache WeMM-9B cosine scores for the exact global batches used by all three students."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch

from experiments.video_data import VideoEpoch
from src.model.processor import item_from_pair, open_image


def enable_checked_patch_gemv(patch):
    """Use the historical fast projection only when it agrees with native Conv3d on this device."""
    projection = patch.proj
    if (projection.stride != projection.kernel_size or projection.groups != 1
            or any(projection.padding) or projection.dilation != (1, 1, 1) or projection.bias is None):
        return
    native = patch.forward
    weight = projection.weight.flatten(1)

    def project(inputs):
        patches = inputs.reshape(-1, weight.shape[1]).to(weight.dtype)
        output = projection.bias.expand(len(patches), -1).clone()
        for row, values in zip(output.unbind(), patches.unbind()):
            row.addmv_(weight, values)
        return output

    def qualify(inputs):
        patch.forward = native
        torch.cuda.synchronize(inputs.device)
        start = time.monotonic()
        expected = native(inputs)
        torch.cuda.synchronize(inputs.device)
        native_seconds = time.monotonic() - start
        start = time.monotonic()
        actual = project(inputs)
        torch.cuda.synchronize(inputs.device)
        if time.monotonic() - start < native_seconds and torch.equal(actual, expected):
            tail = inputs[-min(257, len(inputs)):]
            if torch.equal(project(tail), native(tail)):
                patch.forward = project
        return expected

    patch.forward = qualify


class WeMM:

    def __init__(self, model, device):
        from transformers import AutoModel, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True, padding_side='right')
        self.model = AutoModel.from_pretrained(model,
                                               trust_remote_code=True,
                                               dtype=torch.bfloat16,
                                               attn_implementation='sdpa').to(device).eval().requires_grad_(False)
        enable_checked_patch_gemv(self.model.model.visual.patch_embed)
        self.device = device
        self.token = self.processor.tokenizer.convert_tokens_to_ids('<embedding>')

    @torch.inference_mode()
    def encode(self, items):
        from qwen_vl_utils import process_vision_info
        chats = []
        for item in items:
            content = []
            if 'video' in item:
                frames = [open_image(frame) for frame in item['video']]
                if len(frames) != 8:
                    raise ValueError('Expected eight sampled frames')
                content.append(
                    dict(type='video',
                         video=frames,
                         fps=1.,
                         min_frames=8,
                         max_frames=8,
                         min_pixels=4096,
                         max_pixels=1003520 // 8,
                         total_pixels=1003520))
            text = item['text']
            if content:
                for marker in ('<|video_pad|>', '<|vision_start|>', '<|vision_end|>', '<|VIDEO|>',
                               '<|image_pad|>', '<|IMAGE|>'):
                    text = text.replace(marker, '')
            text = text.strip()
            if text or not content:
                content.append(dict(type='text', text=text))
            chats.append([dict(role='user', content=content)])
        prompts = [
            self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in chats
        ]
        images, videos, kwargs = process_vision_info(chats,
                                                     image_patch_size=16,
                                                     return_video_kwargs=True,
                                                     return_video_metadata=True)
        metadata = None
        if videos:
            videos, metadata = map(list, zip(*videos))
        inputs = self.processor(text=prompts,
                                images=images,
                                videos=videos,
                                video_metadata=metadata,
                                padding=True,
                                truncation=False,
                                return_tensors='pt',
                                **kwargs)
        lengths = inputs.attention_mask.sum(1)
        last_token = inputs.input_ids.gather(1, (lengths - 1)[:, None])
        if lengths.max() > 8192 or not (last_token == self.token).all():
            raise ValueError('Invalid sequence length or missing WeMM pooling token')
        grid = inputs.get('video_grid_thw')
        if grid is not None:
            vp = self.processor.video_processor
            if (grid.prod(-1) * vp.temporal_patch_size * vp.patch_size**2
                    > 1003520).any() or (grid[:, 0] * vp.temporal_patch_size != 8).any():
                raise ValueError('Processor exceeded the matched video budget')
            grid = torch.repeat_interleave(grid, grid[:, 0], dim=0)
            grid[:, 0] = 1
            inputs['video_grid_thw'] = grid
        return torch.nn.functional.normalize(
            self.model.embedding(**inputs.to(self.device), use_cache=False).float()).cpu()


def score_batch(model, rows, batch_size):
    valid = [i for i, r in enumerate(rows) if r['valid_record']]
    rng = random.Random(0)

    def encode(side):
        # Some queries share a video or class label. Encode each distinct input once.
        keys, examples = [], {}
        for i in valid:
            row = rows[i]
            texts = row[side + '_text']
            media = row.get(side + '_image') or {}
            refs = tuple(media.get('paths') or ())
            if len(texts) != 1 or (refs and not all(refs)):
                raise ValueError('Expected one text and a frozen video reference per visual input')
            key = (texts[0], refs)
            keys.append(key)
            examples[key] = row
        vectors = {}
        for visual, width in ((False, 32), (True, batch_size)):
            group = [key for key in examples if bool(key[1]) == visual]
            for start in range(0, len(group), width):
                chunk = group[start:start + width]
                inputs = [item_from_pair(examples[key], side, rng) for key in chunk]
                vectors.update(zip(chunk, model.encode(inputs)))
        return torch.stack([vectors[key] for key in keys])

    matrix = np.zeros((len(rows), len(rows)), dtype=np.float32)
    matrix[np.ix_(valid, valid)] = (encode('query') @ encode('pos').T).numpy()
    if not np.isfinite(matrix).all():
        raise ValueError('Non-finite teacher similarity')
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epoch', type=Path, required=True)
    parser.add_argument('--teacher',
                        type=Path,
                        required=True,
                        help='Local tencent/WeMM-Embedding-9B snapshot')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4, help='Video encoding batch size')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    model = WeMM(args.teacher, device)
    epoch = VideoEpoch(args.epoch)
    args.output.mkdir(parents=True, exist_ok=True)
    # Bind the output directory to one model/processor snapshot; all ranks verify the binding.
    manifest = dict(teacher=str(args.teacher.resolve()),
                    files={
                        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                        for p in sorted(args.teacher.iterdir()) if p.is_file()
                    },
                    text_batch_size=32, video_batch_size=args.batch_size,
                    frames=8,
                    pixels=1003520,
                    max_length=8192)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    with tempfile.NamedTemporaryFile(dir=args.output, mode='w', delete=False) as tmp:
        json.dump(dict(key=key, **manifest), tmp)
    try:
        try:
            os.link(tmp.name, args.output / 'teacher.json')
        except FileExistsError:
            if json.loads((args.output / 'teacher.json').read_text())['key'] != key:
                raise ValueError('Output directory belongs to a different teacher')
    finally:
        os.unlink(tmp.name)
    for step in range(rank, len(epoch.order), world):
        table = epoch.batch(step)
        signature = epoch.signature(table)
        output = args.output / f'{step:05d}.npz'
        if output.exists():
            read_scores(output, signature, key)
            continue
        scores = score_batch(model, table.to_pylist(), args.batch_size)
        with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as f:
            np.savez(f, scores=scores, batch=signature, teacher=key)
        os.replace(f.name, output)
        if (step - rank) // world % 10 == 0:
            print(f'rank={rank} scored batch={step + 1}/{len(epoch.order)}', flush=True)


def read_scores(path, signature, teacher):
    with np.load(path, allow_pickle=False) as data:
        if str(data['batch']) != signature or str(data['teacher']) != teacher:
            raise ValueError(f'Stale teacher scores for {path}')
        scores = data['scores']
    if scores.shape != (64, 64) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid similarity matrix in {path}')
    return scores


if __name__ == '__main__':
    main()
