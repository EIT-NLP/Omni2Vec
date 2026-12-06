"""Compute MMEB-V3 Video18 macro Hit@1 at the matched 8-frame evaluation budget."""
import argparse
import json
from pathlib import Path

import torch

from evaluate import evaluate
from src.model.encoder import load_encoder, model_arguments

TASKS = ('SmthSmthV2', 'HMDB51', 'UCF101', 'K700', 'Breakfast', 'MSR-VTT', 'MSVD', 'DiDeMo', 'YouCook2',
         'VATEX', 'QVHighlight', 'Charades-STA', 'MomentSeeker', 'Video-MME', 'NExTQA', 'EgoSchema',
         'MVBench', 'ActivityNetQA')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument('--video-tasks',
                        type=Path,
                        required=True,
                        help='Parent of the 18 MMEB-V3 task directories')
    args = parser.parse_args()
    args.max_length = 8192
    for task in TASKS:
        if not (args.video_tasks / task).is_dir():
            parser.error(f'Missing task directory {task}')
    model = load_encoder(args, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    scores = {}
    for task in TASKS:
        result = evaluate(model, args.video_tasks / task, 'video', batch_size=4)
        scores[task] = result['hit@1'] * 100
    print(
        json.dumps(
            {
                'hit1_percent': scores,
                'video18_macro': sum(scores.values()) / len(TASKS),
                'retrieval3_macro': sum(scores[t] for t in ('DiDeMo', 'MSR-VTT', 'MSVD')) / 3
            },
            indent=2))


if __name__ == '__main__':
    main()
