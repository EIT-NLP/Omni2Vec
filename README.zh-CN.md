<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/omni2vec/omni2vec-dark.svg">
    <img src="docs/omni2vec/omni2vec-light.svg" width="308" alt="Omni2Vec">
  </picture>
</h1>
<p align="center"><strong>全模态向量模型，开放完整训练流程。</strong></p>
<p align="center">
  <a href="https://lux-1997.github.io/omni2vec/">项目主页</a> ·
  <a href="https://arxiv.org/abs/2612.09747v1">论文</a> ·
  <a href="https://huggingface.co/EIT-NLP/Omni2Vec-3B">3B</a> ·
  <a href="https://huggingface.co/EIT-NLP/Omni2Vec-7B">7B</a> ·
  <a href="#quick-start">快速开始</a> ·
  <a href="#results">结果</a> ·
  <a href="#reproduction">复现</a> ·
  <a href="#citation">引用</a>
</p>

[English](README.md) · **简体中文**

**Omni2Vec** 把文本、图像、视频和音频编码到同一个向量空间。我们开放了 3B 和 7B 模型权重、训练与评测代码、数据来源与采样配比、训练日志和逐任务得分，方便大家复现结果、改进模型。

**想找一张小狗吠叫的照片，为什么搜到的却是狗叫声？** 在 [OmniSET](#omniset) 上，我们只需校准查询向量，就能引导模型返回指定模态的结果，编码器和候选索引保持不变。

![Omni2Vec 开源训练资源与语音找图示例。校准前返回声音，校准后找到匹配的照片。OmniSET 的 Joint@1 从 0.70% 提升至 77.64%。](docs/omni2vec/open-omniset-zh.gif)

| 实验 | 结果 | 比较条件 |
| --- | --- | --- |
| MMEB-V3 | **54.7** | 7B 在 190 项任务上的平均分，居论文主表首位 |
| [OmniSET](#omniset) | **0.70% → 77.64%** | 查询校准前后的 Joint@1，校准后目标模态命中率 Mod@1 达到 99.42% |
| 数据扩展 | **+3.44 分** | 7B 从 64 万到约 317 万条次，MMEB-V3 从 51.25 升至 54.69 |
| Video18 | **+3.27 个百分点** | 固定预算下，纯 KL 蒸馏与 InfoNCE 的 Hit@1 对比 |

可以直接下载权重，也可以从数据准备开始复现。 [数据准备](https://github.com/EIT-NLP/Omni2Vec/blob/main/docs/training-data.md) · [数据来源](https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/sources.yaml) · [数据配比](https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/train.yaml) · [训练日志](https://github.com/EIT-NLP/Omni2Vec/tree/main/training_logs) · [逐项得分](https://github.com/EIT-NLP/Omni2Vec/tree/main/scores)

<a id="quick-start"></a>

## 快速开始

| 模型权重 | 基座 | 向量维度 | MMEB-V3 |
| --- | --- | ---: | ---: |
| [Omni2Vec-3B](https://huggingface.co/EIT-NLP/Omni2Vec-3B) | Qwen2.5-Omni-3B Thinker | 2,048 | 52.56 |
| [Omni2Vec-7B](https://huggingface.co/EIT-NLP/Omni2Vec-7B) | Qwen2.5-Omni-7B Thinker | 3,584 | 54.69 |

推荐使用 Linux、Python 3.11 和与本机 CUDA 兼容的 PyTorch。下列命令在仓库根目录运行。

```bash
git clone https://github.com/EIT-NLP/Omni2Vec.git
cd Omni2Vec
python -m pip install -r requirements.txt
```

先用纯文本检查检索流程。脚本对三个候选描述分别编码，按余弦相似度从高到低打印结果。将 `size` 改为 `"7b"` 即可切换模型。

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

固定语料库只需计算一次候选向量。模型使用掩码均值池化与 L2 归一化，默认推理上限为 4,096 个位置，包含媒体输入。图像、文档页、音频和视频的输入示例见 [Transformers 多模态示例](https://huggingface.co/EIT-NLP/Omni2Vec-7B#multimodal-usage)。

## 如何训练统一向量空间

- **平衡数据来源**。按数据源设定采样预算。图像分类按类别轮流采样，PixMo-Docs 每页抽取一个问题。
- **同源全局批次**。每一步，所有设备都从同一数据源采样，全局批量为 64。训练计划在不同数据源间切换。
- **多正例对比学习**。在任务兼容的候选中，汇总所有与正确目标身份相同的候选概率。只有一个正例时，损失退化为 InfoNCE。
- **共享适配器**。冻结 Qwen2.5-Omni 的原始参数，训练语言主干中的 rank-16 LoRA。查询和候选共享适配器。

<details>
<summary>展开模型架构和四组示例</summary>

![共享编码器、查询校准和固定索引](docs/omni2vec/architecture.webp)

![语音找图、以图找声、以图找文字和文字找视频](docs/omni2vec/examples.webp)

</details>

<a id="results"></a>

## 实验结果

### MMEB-V3

| 模型 | 均分 | Image | Video | VisDoc | Audio | Text | Agent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Omni2Vec-3B](https://github.com/EIT-NLP/Omni2Vec/blob/main/scores/Omni2Vec-3B.json) | 52.56 | 66.60 | 46.80 | 75.04 | 49.83 | 41.65 | 45.16 |
| [Omni2Vec-7B](https://github.com/EIT-NLP/Omni2Vec/blob/main/scores/Omni2Vec-7B.json) | **54.69** | 67.36 | 49.60 | 77.83 | 53.54 | 43.35 | 47.91 |

总分对 190 项任务等权平均。文本和视觉文档用线性增益 nDCG@5，其余任务用 Hit@1。Agent 包含工具、GUI 与记忆检索。论文表 1 比较了使用公开数据或训练规模相近的模型，附录 E 单独讨论更大数据规模的结果。

[论文主表完整对比](docs/omni2vec/benchmark.webp)

### 训练规模和蒸馏

- **[Video18](docs/omni2vec/distillation.webp)** · 从相同的 7B 基座出发，用 40 万视频文本对训练一轮。InfoNCE、InfoNCE + KL、纯 KL 的 Hit@1 分别为 44.37%、46.50%、47.64%。这是独立对照实验。
- **[训练曲线](docs/omni2vec/scaling.webp)** · 从 10,000 步到 49,498 步，3B 从 50.38 提升到 52.56，7B 从 51.25 提升到 54.69。两个模型后期仍有提升，单位步数的平均增益变小。

**下一步可以怎么做？** 欢迎基于 Omni2Vec 固定训练步数，测试用全新样本替换重复样本的效果。也可以保持 Video18 的训练预算和候选集不变，比较不同领域教师模型的蒸馏结果。

<a id="omniset"></a>

### OmniSET · 指定检索结果的模态

| 方法 | Mod@1 | Joint@1 |
| --- | ---: | ---: |
| 冻结基座 | 0.83% | 0.70% |
| 固定 LDA 方向 + 查询校准 | **99.42%** | **77.64%** |

202 组语义内容，12 个有向跨模态组合，共 2,424 条查询。Mod@1 只检查首条结果的模态，Joint@1 同时要求模态与语义正确。后者提高了 **76.94 个百分点**。

查询校准只在检索时调整查询向量，使用固定的 LDA 方向和校准强度 α = 0.7。编码器与候选索引保持不变。快速示例只使用基础编码器，校准文件另行训练。

<a id="reproduction"></a>

## 复现实验

### 准备数据与训练

先按 [数据准备指南](https://github.com/EIT-NLP/Omni2Vec/blob/main/docs/training-data.md) 生成各数据源的文件。两个模型共用同一份 [训练配置](https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/omni2vec.yaml)。全局批量为 64，共 49,498 次更新，合计 3,167,872 次样本曝光，包含重复采样。以下示例使用 8 张 GPU 和 rank-16 LoRA。

```bash
python -m prepare.epoch --config configs/train.yaml --check-counts configs/epoch_counts.csv
python -m prepare.pack

size=7b
torchrun --standalone --nproc-per-node=8 train.py --size "$size" \
  --recipe configs/omni2vec.yaml --output "runs/omni2vec-$size"
```

最终适配器保存到 `runs/omni2vec-7b/final`。复现 3B 时，将训练及评测命令中的规模和相应路径一并改为 `3b`。

### 评测一个图像任务

按 [MMEB-V3 数据集说明](https://huggingface.co/datasets/VLM2Vec/MMEB-V3) 下载并解压数据，再运行 N24News 示例。

```bash
python -m prepare.mmeb_eval --metadata data/MMEB-V3/image-query/N24News \
  --images data/MMEB-V3/image-tasks/MMEB --output data/eval/N24News
python evaluate.py --size 7b --adapter runs/omni2vec-7b/final --task data/eval/N24News
```

若直接评测合并权重，将 `--adapter ...` 替换为 `--base /path/to/Omni2Vec-7B --max-length 4096`。

<details>
<summary>自定义评测集格式</summary>

使用 Lance 或 JSONL 保存 `queries`、`candidates` 和 `qrels` 三张表。查询和候选都包含 `id`，内容字段可以是 `text`、`images`、`video` 或 `audio`。JSONL 的媒体路径相对于任务目录。下面示例指定每条查询独立的候选池。

```json
{"query_id":"q1","mode":"exhaustive","candidate_ids":["c1","c2"],"candidate_scores":[2,0]}
```

全库检索使用 `global` 模式。视频帧存放在 Lance 的 `images` 字段时传入 `--family video`，视觉文档传入 `--family visdoc`。支持 Hit@1、线性增益 nDCG@5 和 Recall@10。

</details>

### 对比校准前后的 OmniSET

先用训练数据拟合校准参数。解压后，`--data` 应指向包含 `omniset.jsonl`、`catalog.jsonl`、`val2014/`、`videos/` 和 `audios/` 的目录。两次评测只有校准文件不同。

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

[更多实验](https://github.com/EIT-NLP/Omni2Vec/tree/main/experiments) · [训练日志与检查点评测](https://github.com/EIT-NLP/Omni2Vec/blob/main/training_logs/README.md) · [完整得分](https://github.com/EIT-NLP/Omni2Vec/tree/main/scores)

<a id="citation"></a>

## 引用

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

## 许可

代码采用 [Apache 2.0](https://github.com/EIT-NLP/Omni2Vec/blob/main/LICENSE)。模型权重、数据集与媒体文件分别遵循各自的上游条款。
