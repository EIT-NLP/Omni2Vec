<div align="center">

# Omni2Vec: From Omni-Modal Language Models to Unified Embeddings

**One embedding space for text, images, documents, video, and audio.**

[![Omni2Vec-3B](https://img.shields.io/badge/Hugging_Face-Omni2Vec--3B-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Lux1997/Omni2Vec-3B)
[![Omni2Vec-7B](https://img.shields.io/badge/Hugging_Face-Omni2Vec--7B-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Lux1997/Omni2Vec-7B)
[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB)](LICENSE)

[Models](#models) · [Quick start](#quick-start) · [Results](#results) · [Training](#training) · [Evaluation](#evaluation) · [OmniSET](#omniset)

</div>

![Omni2Vec encodes text, images, document pages, video, and audio into a shared vector space for retrieval.](docs/assets/overview.svg)

Omni2Vec is a family of multimodal embedding models built on the **Qwen2.5-Omni Thinker**. Encode queries and candidates independently, then retrieve by cosine similarity. This repository provides training, evaluation, data preparation, and experiments for **Omni2Vec-3B** and **Omni2Vec-7B**, including tool, GUI, and memory retrieval. **OmniSET** adds instruction-based modality selection to a frozen encoder.

## Models

| Model | Backbone | Embedding dimension | Weights & usage |
| --- | --- | ---: | --- |
| **Omni2Vec-3B** | Qwen2.5-Omni-3B | 2,048 | [Hugging Face](https://huggingface.co/Lux1997/Omni2Vec-3B) |
| **Omni2Vec-7B** | Qwen2.5-Omni-7B | 3,584 | [Hugging Face](https://huggingface.co/Lux1997/Omni2Vec-7B) |

Both releases include merged weights, a tokenizer, and a processor. They use masked mean pooling and L2 normalization, with a **4,096-position default inference profile**. The model cards contain standalone Transformers examples for text, images, document pages, audio, and video.

## Quick start

Use **Python 3.11 on Linux** with a PyTorch installation suitable for your CUDA runtime.

```bash
git clone https://github.com/EIT-NLP/Omni2Vec.git
cd Omni2Vec
python -m pip install -r requirements.txt
```

Download a released checkpoint and encode a query and its candidates:

```python
from argparse import Namespace

import torch
from huggingface_hub import snapshot_download
from src.model.encoder import load_encoder, encode

model_path = snapshot_download("Lux1997/Omni2Vec-3B")
args = Namespace(size="3b", base=model_path, adapter=None, max_length=4096)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_encoder(args, device)

queries = [{"text": "Retrieve a passage that answers the question: Which planet is the largest?"}]
passages = [
    {"text": "Jupiter is the largest planet in the solar system."},
    {"text": "The Pacific is the largest ocean on Earth."},
]
query_embeddings = encode(model, queries)
passage_embeddings = encode(model, passages)
scores = query_embeddings @ passage_embeddings.T
print(scores)  # Cosine similarity, shape: (1, 2)
```

For 7B, change the repository ID to `Lux1997/Omni2Vec-7B` and `size` to `"7b"`. To reuse an existing download, set `model_path` to its local directory. Cache candidate embeddings when searching a fixed corpus.

## Results

Reported **MMEB-V3 results across 190 tasks**. Values are percentages; the overall score is the unweighted mean across tasks.

| Model | Overall | Image | Video | VisDoc | Text | Audio | Agent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Omni2Vec-3B | 52.56 | 66.60 | 46.80 | 75.04 | 41.65 | 49.83 | 45.16 |
| Omni2Vec-7B | 54.69 | 67.36 | 49.60 | 77.83 | 43.35 | 53.54 | 47.91 |

Text and VisDoc use linear-gain nDCG@5; the other families use Hit@1. Agent combines Tool, GUI, and Memory. Per-task reports: [Omni2Vec-3B](scores/Omni2Vec-3B.json) · [Omni2Vec-7B](scores/Omni2Vec-7B.json).

## Training

Prepare the data once for both model sizes using the [data preparation guide](docs/training-data.md) and [source configuration](configs/sources.yaml).

Train either Qwen2.5-Omni backbone for **49,498 optimizer updates** in one run using the [shared recipe](configs/omni2vec.yaml). Each global batch contains 64 examples. The schedule mixes all prepared batches with sampled repeats.

```bash
python -m prepare.epoch --config configs/train.yaml --check-counts configs/epoch_counts.csv
python -m prepare.pack
model_size=3b  # Set to 7b for Omni2Vec-7B.
torchrun --standalone --nproc-per-node=8 train.py --size "$model_size" \
  --recipe configs/omni2vec.yaml --output "runs/omni2vec-$model_size"
```

Prepare the data once for both sizes. Training uses rank-16 LoRA, masked mean pooling, L2 normalization and task-aware multi-positive contrastive loss. The final adapter is saved under the run's `final/` directory. [Training logs](training_logs/README.md)

## Evaluation

The evaluator accepts `queries`, `candidates` and `qrels` tables in Lance or JSONL. For the public MMEB image tasks, prepare the benchmark assets following the [MMEB-V3 dataset card](https://huggingface.co/datasets/VLM2Vec/MMEB-V3), then convert a test split and evaluate.

```bash
python -m prepare.mmeb_eval --metadata data/MMEB-V3/image-query/N24News \
  --images data/MMEB-V3/image-tasks/MMEB --output data/eval/N24News
python evaluate.py --size 3b --adapter runs/omni2vec-3b/final --task data/eval/N24News
```

A query or candidate needs an `id` and content in `text`, `images`, `video` or `audio`. JSONL media paths are relative to the task directory. A qrels row such as `{"query_id":"q1","mode":"exhaustive","candidate_ids":["d1","d2"],"candidate_scores":[2,0]}` defines a per-query pool and graded relevance. Use `mode: global` for full-corpus retrieval. Metrics are Hit@1, linear-gain nDCG@5 and Recall@10. For Lance exports with video frames in `images`, pass `--family video`. Use `--family visdoc` for document task prompts.

To evaluate a released merged checkpoint instead, replace `--adapter ...` with `--base /path/to/Omni2Vec-3B` and add `--max-length 4096`.

## OmniSET

<details>
<summary><b>Train and evaluate OmniSET</b></summary>

Fit shrinkage-LDA directions on distinct positive candidates from the **training epoch** and a four-class reader on instruction templates. The reader selects the requested modality using instruction text alone. Evaluation applies the selected direction to the query and ranks each benchmark pool with the same candidate embeddings. The default strength is 0.7.

```bash
python -m omniset.train --size 3b --adapter runs/omni2vec-3b/final \
  --epoch data/epoch --output runs/omniset/calibration.pt
hf download VLM2Vec/MMEB-V3 omniset.tar.gz --repo-type dataset --local-dir data
tar -xzf data/omniset.tar.gz -C data
python -m omniset.evaluate --size 3b --adapter runs/omni2vec-3b/final \
  --data data/omniset --calibration runs/omniset/calibration.pt
```

Point `--data` at the directory containing `omniset.jsonl`, `catalog.jsonl`, `val2014/`, `videos/` and `audios/`. Omit `--calibration` for base-encoder evaluation. Results cover all twelve directed retrieval tasks across text, image, video and audio.

</details>

## More resources

| Resource | Contents |
| --- | --- |
| [Data preparation](docs/training-data.md) | Sources, manifests, and conversion commands |
| [Experiments](experiments/README.md) | Video distillation, loss comparisons, and the Qwen3.5-9B audio hybrid |
| [Training logs](training_logs/README.md) | Per-step logs, checkpoint evaluations, and loss curves |
| [Score reports](scores/) | Per-task MMEB-V3 results for both released models |

## Citation

If you find Omni2Vec useful in your research, please consider citing our paper:

```bibtex
@misc{lu2026omni2vecomnimodallanguagemodels,
    title={Omni2Vec: From Omni-Modal Language Models to Unified Embeddings},
    author={Xuan Lu and Haohang Huang and Qiang Li and Weixiong Lin and Anhao Zhao and Junlong Tong and Yuxuan Zhang and Rui Meng and Xiaoyu Shen},
    year={2026},
    eprint={2612.09747},
    archivePrefix={arXiv},
    primaryClass={cs.IR},
    url={https://arxiv.org/abs/2612.09747}
}
```

## License

Code is released under [Apache 2.0](LICENSE). Model weights, media, and datasets retain their respective upstream terms.
