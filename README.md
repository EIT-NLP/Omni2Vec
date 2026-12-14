<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/omni2vec/omni2vec-dark.svg">
    <img src="docs/omni2vec/omni2vec-light.svg" width="308" alt="Omni2Vec">
  </picture>
</h1>
<p align="center"><strong>A fully open recipe for omni-modal embeddings.</strong></p>
<p align="center">
  <a href="https://lux-1997.github.io/omni2vec/">Project page</a> ·
  <a href="https://arxiv.org/abs/2612.09747v1">Paper</a> ·
  <a href="https://huggingface.co/EIT-NLP/Omni2Vec-3B">3B</a> ·
  <a href="https://huggingface.co/EIT-NLP/Omni2Vec-7B">7B</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#reproduction">Reproduce</a> ·
  <a href="#citation">Citation</a>
</p>

**English** · [简体中文](README.zh-CN.md)

**Omni2Vec** encodes text, images, video and audio in one shared space. We release 3B and 7B weights, training and evaluation code, data sources and sampling ratios, training logs and per-task scores.

**You asked for a photo of a barking dog. Why did you get audio?** On [OmniSET](#omniset), query calibration steers retrieval toward the requested modality by adjusting just the query vector. The encoder and index stay fixed.

![Omni2Vec’s open training resources and a speech-to-image search. Query calibration replaces the audio result with a matching photo. OmniSET Joint@1 rises from 0.70% to 77.64%.](docs/omni2vec/open-omniset-en.gif)

| Experiment | Result | Comparison |
| --- | --- | --- |
| MMEB-V3 | **54.7** | 7B mean over 190 tasks, highest in the paper’s main comparison |
| [OmniSET](#omniset) | **0.70% → 77.64%** | Joint@1 before and after query calibration. Mod@1 reaches 99.42%. |
| Data scaling | **+3.44 points** | 7B on MMEB-V3 from 640K to 3.17M examples seen, including repeats |
| Video18 | **+3.27 pp** | Hit@1 for KL alone vs. InfoNCE at the same training budget |

Start with merged weights or inspect the full training run. [Data preparation](https://github.com/EIT-NLP/Omni2Vec/blob/main/docs/training-data.md) · [Sources](https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/sources.yaml) · [Mixture](https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/train.yaml) · [Logs](https://github.com/EIT-NLP/Omni2Vec/tree/main/training_logs) · [Scores](https://github.com/EIT-NLP/Omni2Vec/tree/main/scores)

<a id="quick-start"></a>

## Quick start

| Weights | Backbone | Dimensions | MMEB-V3 |
| --- | --- | ---: | ---: |
| [Omni2Vec-3B](https://huggingface.co/EIT-NLP/Omni2Vec-3B) | Qwen2.5-Omni-3B Thinker | 2,048 | 52.56 |
| [Omni2Vec-7B](https://huggingface.co/EIT-NLP/Omni2Vec-7B) | Qwen2.5-Omni-7B Thinker | 3,584 | 54.69 |

Use Linux, Python 3.11 and a PyTorch build compatible with your CUDA runtime. Run the examples from the repository root.

```bash
git clone https://github.com/EIT-NLP/Omni2Vec.git
cd Omni2Vec
python -m pip install -r requirements.txt
```

Try a text-only search first. This example ranks three captions by cosine similarity. Set `size` to `"7b"` for the larger model.

```python
from argparse import Namespace

import torch
from huggingface_hub import snapshot_download
from src.model.encoder import encode, load_encoder

size = "3b"  # "3b" or "7b"
path = snapshot_download(repo_id=f"EIT-NLP/Omni2Vec-{size.upper()}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = Namespace(size=size, base=path, adapter=None, max_length=4096)
encoder = load_encoder(config, device)

captions = [
    "A beagle barks in a sunny field.",
    "A musician plays the violin.",
    "A red bus drives down a city street.",
]
with torch.inference_mode():
    index = encode(encoder, [{"text": s} for s in captions])
    query = encode(encoder, [{"text": "Retrieve a caption about a dog making a sound."}])
    scores = (query @ index.T)[0]
    for i in scores.argsort(descending=True).tolist():
        print(f"{float(scores[i]):.3f}  {captions[i]}")
```

Cache the candidate vectors for repeated searches. Both sizes use masked mean pooling and L2 normalization, with a default budget of 4,096 positions including media. For images, document pages, audio and video, see the [Transformers multimodal examples](https://huggingface.co/EIT-NLP/Omni2Vec-7B#multimodal-usage).

## Training recipe

- **Balance the data sources.** Set a sampling budget per source. Cycle through classes for image classification and sample one question per page for PixMo-Docs.
- **Draw each global batch from one source.** All devices use the same scheduled dataset at each update. Batches contain 64 examples, and the source changes across steps.
- **Train with multi-positive contrastive loss.** Sum the probability of all occurrences of the correct target within the same task. With a single positive, this reduces to InfoNCE.
- **Share the adapter.** Freeze the original Qwen2.5-Omni weights and train rank-16 LoRA adapters in the language backbone. The same adapters encode queries and candidates.

<details>
<summary>View the architecture and four example searches</summary>

![Encoder, query calibration and frozen index](docs/omni2vec/architecture.webp)

![Speech to image, image to audio, image to text and text to video](docs/omni2vec/examples.webp)

</details>

<a id="results"></a>

## Results

### MMEB-V3

| Model | Overall | Image | Video | VisDoc | Audio | Text | Agent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Omni2Vec-3B](https://github.com/EIT-NLP/Omni2Vec/blob/main/scores/Omni2Vec-3B.json) | 52.56 | 66.60 | 46.80 | 75.04 | 49.83 | 41.65 | 45.16 |
| [Omni2Vec-7B](https://github.com/EIT-NLP/Omni2Vec/blob/main/scores/Omni2Vec-7B.json) | **54.69** | 67.36 | 49.60 | 77.83 | 53.54 | 43.35 | 47.91 |

The mean weights each of the 190 tasks equally. Text and VisDoc use linear-gain nDCG@5. Other families use Hit@1. Agent covers tools, GUI and memory. Table 1 focuses on models using public data or similar training scales. Appendix E discusses larger training corpora separately.

[Full comparison from Table 1](docs/omni2vec/benchmark.webp)

### Scaling and distillation

- **[Video18](docs/omni2vec/distillation.webp)** · Starting from the same 7B backbone, one epoch on 400k video–text pairs yielded 44.37% for InfoNCE, 46.50% for the mixed objective and 47.64% for KL alone. This is a separate controlled experiment.
- **[Training curves](docs/omni2vec/scaling.webp)** · From update 10,000 to 49,498, the 3B model rose from 50.38 to 52.56 and 7B from 51.25 to 54.69. Both continued to improve, with smaller gains per update later in training.

**What would you try next?** Replace repeats with new examples at a fixed update budget. Or keep the video batches and candidate sets fixed and compare specialist teachers. We welcome results and training recipes built on Omni2Vec.

<a id="omniset"></a>

### OmniSET · Modality-conditioned retrieval

| Method | Mod@1 | Joint@1 |
| --- | ---: | ---: |
| Frozen base | 0.83% | 0.70% |
| Fixed LDA + query calibration | **99.42%** | **77.64%** |

OmniSET uses 202 semantic items across 12 directed modality pairs, yielding 2,424 queries. Mod@1 checks the modality of the first result. Joint@1 checks both modality and semantic identity, improving by **76.94 percentage points**.

For modality control, an instruction reader selects a fixed LDA direction. Adjust the query with strength α = 0.7 and search the unchanged index. The quick start uses only the base encoder. Calibration requires a separate file.

<a id="reproduction"></a>

## Reproduce the experiments

### Prepare data and train

Follow the [data guide](https://github.com/EIT-NLP/Omni2Vec/blob/main/docs/training-data.md) before building the epoch. Both sizes share the same [training recipe](https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/omni2vec.yaml). Across 49,498 updates of 64 examples each, the model sees 3,167,872 examples including repeats. This run uses eight GPUs and rank-16 LoRA.

```bash
python -m prepare.epoch --config configs/train.yaml --check-counts configs/epoch_counts.csv
python -m prepare.pack

size=7b
torchrun --standalone --nproc-per-node=8 train.py --size "$size" \
  --recipe configs/omni2vec.yaml --output "runs/omni2vec-$size"
```

The final adapter lands in `runs/omni2vec-7b/final`. For the smaller run, use `3b` and update all corresponding adapter paths.

### Evaluate an image task

Prepare the assets using the [MMEB-V3 dataset card](https://huggingface.co/datasets/VLM2Vec/MMEB-V3) and unpack them before running N24News.

```bash
python -m prepare.mmeb_eval --metadata data/MMEB-V3/image-query/N24News \
  --images data/MMEB-V3/image-tasks/MMEB --output data/eval/N24News
python evaluate.py --size 7b --adapter runs/omni2vec-7b/final --task data/eval/N24News
```

For merged weights, replace `--adapter ...` with `--base /path/to/Omni2Vec-7B --max-length 4096`.

<details>
<summary>Custom evaluation data</summary>

Supply `queries`, `candidates` and `qrels` as Lance or JSONL tables. Queries and candidates use an `id` and content in `text`, `images`, `video` or `audio`. Resolve media paths from the JSONL task directory. A per-query pool can use the following relevance record.

```json
{"query_id":"q1","mode":"exhaustive","candidate_ids":["c1","c2"],"candidate_scores":[2,0]}
```

Use `global` for full-corpus scoring. Select `--family video` for frames in the Lance `images` field and `--family visdoc` for visual documents. Metrics include Hit@1, linear-gain nDCG@5 and Recall@10.

</details>

### Compare OmniSET with and without calibration

Fit the calibrator on training data. After extraction, point `--data` to the directory with `omniset.jsonl`, `catalog.jsonl`, `val2014/`, `videos/` and `audios/`. The second evaluation adds the calibration file.

```bash
mkdir -p runs/omniset
python -m omniset.train --size 7b --adapter runs/omni2vec-7b/final \
  --epoch data/epoch --output runs/omniset/calibration.pt

hf download VLM2Vec/MMEB-V3 omniset.tar.gz --repo-type dataset --local-dir data
tar -xzf data/omniset.tar.gz -C data

python -m omniset.evaluate --size 7b --adapter runs/omni2vec-7b/final \
  --data data/omniset
python -m omniset.evaluate --size 7b --adapter runs/omni2vec-7b/final \
  --data data/omniset --calibration runs/omniset/calibration.pt
```

[Further experiments](https://github.com/EIT-NLP/Omni2Vec/tree/main/experiments) · [Training logs and checkpoint evaluations](https://github.com/EIT-NLP/Omni2Vec/blob/main/training_logs/README.md) · [Full scores](https://github.com/EIT-NLP/Omni2Vec/tree/main/scores)

<a id="citation"></a>

## Citation

```bibtex
@misc{lu2026omni2vec,
  title = {Omni2Vec: From Omni-Modal Language Models to Unified Embeddings},
  author = {Xuan Lu and Haohang Huang and Qiang Li and Weixiong Lin and Anhao Zhao and Junlong Tong and Yuxuan Zhang and Rui Meng and Xiaoyu Shen},
  year = {2026},
  eprint = {2612.09747},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  url = {https://arxiv.org/abs/2612.09747}
}
```

## License

Code is distributed under [Apache 2.0](https://github.com/EIT-NLP/Omni2Vec/blob/main/LICENSE). Consult the respective upstream terms for model weights, datasets and media.
