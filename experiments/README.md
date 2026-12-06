# Video distillation and the alternative backbone

All commands run from the repository root. Use `requirements.txt` for the Qwen2.5-Omni students and their evaluation. Use a separate Python 3.11 environment with `requirements-qwen35.txt` for WeMM scoring and for the Qwen3.5 + audio experiment. The environments can share the prepared data and score directories. The numbers below come from the original runs.

## Continue training Omni2Vec-7B

The starting point was the unmerged step-40,638 Omni2Vec-7B LoRA on Qwen2.5-Omni-7B. Both runs reset AdamW and use the same 128 batches of eight queries (four devices, two queries per device), a peak learning rate of 2e-6, 12 warmup steps and linear decay. The training input uses eight frames resized to 224 × 224 and a sequence limit of 2,048. The matched Video18 evaluation uses the larger budget below.

Prepare `data/video/pairs/train.parquet` with the video instructions in the [project README](../README.md). The bundled replay plan identifies 755 training queries from DiDeMo, MSR-VTT and MSVD by source and text hash, and their candidate videos by source and media ID. It includes the original student top-ten lists, any missing labeled positives, the WeMM logits for the resulting lists and the order of all 1,024 query exposures. This run reads the frozen scores directly.

```bash
for objective in infonce infonce_kl; do
  torchrun --standalone --nproc-per-node=4 -m experiments.video_train replay \
    --pairs data/video/pairs/train.parquet --base models/Qwen2.5-Omni-7B \
    --adapter checkpoints/omni2vec-7b-step40638 --objective "$objective" \
    --output "runs/replay-$objective"
done
```

The control uses multi-positive InfoNCE at temperature 0.02 over the global batch's gold videos. Repeated occurrences of the same video share probability mass. The second arm adds `0.2 × KL(teacher || student)` over each query's shortlist at temperature 0.05. KL contributes on 848 exposures where the teacher scores a gold above every negative. Its denominator is the total number of queries. Video18 macro Hit@1 (%) was **49.73** for the control and **49.83** with KL, a difference of **+0.10 percentage points** (95% task-bootstrap interval, −0.03 to +0.23). The three training-domain retrieval benchmarks averaged 54.52 and 54.44 respectively.

For the historical start, the adapter weights have SHA-256 `4911daabf68f9b42bb5b67355ceb9185f442ede8f1f2874b0bad3d676918796c`. If only the merged Omni2Vec-7B release is available, point `--base` to its local directory and omit `--adapter` in **both** arms. This starts a new LoRA on the trained encoder and constitutes a new paired experiment. The source archive contains the replay plan; the original adapter and training media must be supplied separately.

## Compare three losses from one base backbone

Prepare the same six video relations as in the main training recipe. Pack them once into batches of 64. The six sources contribute **418,605 valid examples** across **6,543 updates**, with 147 masked padding slots. The released source order reproduces the video batches' order in the original multimodal epoch. Both sides use eight frames with a total video pixel budget of 1,003,520 and a sequence limit of 8,192.

```bash
# Student environment
python -m prepare.epoch --config configs/video_train.yaml --output data/video/epoch
python -m prepare.pack --epoch data/video/epoch
python -m experiments.video_train init --base models/Qwen2.5-Omni-7B --output runs/video-initial

# WeMM environment
hf download tencent/WeMM-Embedding-9B --revision 00c52839de57a6d4fd5b78cf5522ccf0ac8ea482 \
  --local-dir models/WeMM-Embedding-9B
torchrun --standalone --nproc-per-node=8 -m experiments.video_teacher \
  --teacher models/WeMM-Embedding-9B --epoch data/video/epoch --output data/video/wemm
```

WeMM embeds each query and candidate and caches their cosine similarities as a 64 × 64 matrix per batch. Ranks process separate batches. To use more nodes, launch with the usual multi-node `torchrun` rendezvous arguments and share one score directory. A restarted scoring run validates and reuses completed matrices. Keep the same packed epoch, media and teacher snapshot for both KL runs. Complete teacher scoring before launching them. InfoNCE can start independently.

```bash
# Student environment
for objective in infonce kl infonce_kl; do
  torchrun --standalone --nproc-per-node=8 -m experiments.video_train base \
    --base models/Qwen2.5-Omni-7B --initial-adapter runs/video-initial \
    --epoch data/video/epoch --scores data/video/wemm --objective "$objective" \
    --output "runs/video-$objective"
done
```

All three arms start with the same serialized fresh rank-16 LoRA, use a global batch of 64, AdamW at a peak learning rate of 1e-5 and 654 warmup steps followed by linear decay. The student and teacher softmax temperatures are both 0.05. Known positives with the same ID share the positive set. KL matches the teacher distribution over every valid batch candidate. Checkpoints are saved every 1,024 steps and at the end.

| Objective | Video18 macro Hit@1 (%) | Retrieval3 macro Hit@1 (%) |
|---|---:|---:|
| InfoNCE | 44.37 | 49.97 |
| Forward KL | 47.64 | 53.26 |
| 0.5 × InfoNCE + 0.5 × forward KL | 46.50 | 51.77 |

Evaluate each final adapter against its own base. For the merged replay variant, substitute the merged Omni2Vec directory for the base. Supply the MMEB-V3 `video-tasks` tree with queries, candidates and relevance judgments for each task. The evaluator uses the supplied candidate pools for exhaustive judgments, the full corpus for global retrieval, and reports each task plus both unweighted means. Retrieval3 covers DiDeMo, MSR-VTT and MSVD.

```bash
python -m experiments.video_eval --size 7b --base models/Qwen2.5-Omni-7B \
  --adapter runs/video-kl/final --video-tasks data/MMEB-V3/video-tasks
```

## Qwen3.5-9B with the Qwen2.5-Omni audio encoder

This backbone experiment uses the Qwen3.5-9B language and vision model, the frozen audio tower from Qwen2.5-Omni-7B, and a trainable linear projection from 3,584 to 4,096 dimensions. Language LoRA and the projection train together with task-aware InfoNCE at temperature 0.02. The encoder mean-pools non-padding tokens and L2-normalizes the result. Each checkpoint saves the LoRA, projection and configuration needed to reload the encoder.

Prepare a base epoch as described in the main README. For the historical mixture, bind the 11 supplemental prepared sources and any relocated base shards using the [example input map](../configs/hybrid_inputs.example.yaml). Passes use the released shard/row/question positions, shuffle seeds and batch order. Each `shard_dir` must contain the original prepared shards with their original row order. Parser-specific assets such as image archives and audio roots can be set in the same YAML. Raw supplemental media and prepared shards must be provided separately. The complete plan has **90 sources, 187 finite passes, 3,749,652 valid exposures and 7,414 updates**.

```bash
python -m prepare.hybrid_epoch --epoch data/epoch --reference-inputs configs/hybrid_inputs.example.yaml \
  --output data/hybrid-epoch
python -m prepare.pack --epoch data/hybrid-epoch
```

For an architecture experiment on the public data you have prepared, omit `--reference-inputs`. This uses each source's existing selection once, with a global batch of 512 and masked tails. The resulting training budget depends on those selections.

```bash
# Qwen3.5 environment. Set the same rendezvous endpoint and ID on all eight nodes.
torchrun --nnodes=8 --nproc-per-node=8 --rdzv-backend=c10d \
  --rdzv-endpoint="$RDZV_ENDPOINT" --rdzv-id="$RDZV_ID" train.py --size hybrid \
  --epoch data/hybrid-epoch --base models/Qwen3.5-9B --audio-base models/Qwen2.5-Omni-7B \
  --output runs/qwen35-audio

python evaluate.py --size hybrid --base models/Qwen3.5-9B --audio-base models/Qwen2.5-Omni-7B \
  --adapter runs/qwen35-audio/final --task data/eval/your-task
```

The reference uses eight pairs per device across 64 GPUs, 125 warmup steps, a peak learning rate of 1e-5 and cosine decay to 1e-6. Training uses 16 kHz audio, an input limit of 4,096 tokens and up to eight video frames in the 1,003,520-pixel budget.
