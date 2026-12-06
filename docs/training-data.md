# Preparing training data

Run all commands from the repository root. Prepare the data once for both model sizes.


[Source locations](../configs/sources.yaml) lists public datasets, download patterns, and local directories. [Training configuration](../configs/train.yaml) selects the sources. Fetch only the families you intend to prepare.

```bash
python -m prepare.download image pixmo colpali visrag
python -m prepare.download toolret toolrex evo
python -m prepare.build_toolret_toolrex_mix \
  --toolret-root data/tool/raw/toolret/ToolRet-Training-20w \
  --toolrex-json data/tool/raw/toolrex/Tool-DE_train_retriever_50k.json --output-dir data/tool/pairs
python -m prepare.evo --input data/memory/raw
```

| Family | Preparing training pairs |
|---|---|
| Image | Keep the MMEB training Parquet files and per-task image ZIPs together. The loader resolves members directly inside the ZIPs. |
| Documents | Read the public training shards directly. PixMo supplies multiple questions per page. The epoch selects one deterministically. ColPali and VisRAG pair queries with pages. |
| Text | Fetch `bge promptriever inf-ir` with `prepare.download`. Extract the BGE training archive into `data/text/raw/bge`, run `python -m prepare.bge --input data/text/raw/bge`, then `python -m prepare.build_text_320k_hn25_mix --text-root data/text --output-dir data/text/pairs`. The mixture includes 80,000 examples with supplied negatives. |
| Tool | The command above selects a released positive and negative for ToolRet and the supplied response for Tool-REX. |
| Memory | Evo uses the final user message as the query. The converter concatenates the annotated history turns into **one positive** in evidence-list order, separated by blank lines. It removes repeated indices, excludes the final turn and skips sessions without a query or evidence. |
| GUI | Fetch `gui` with `prepare.download` and place the corresponding screenshots under `data/gui/{AutoWebGLM,WebArena,WebLINX}/images`, preserving each record's relative filename. The recipe reads the three public `original.parquet` files and selects the last screenshot when a side contains several. [Metadata](https://huggingface.co/datasets/iMeanAI/GAE-Bench-lite) |
| Video | Prepare the six training relations described below, then run `python -m prepare.build_video_full_epoch --dataset-root data/video/raw --output-dir data/video/pairs`. |
| Audio | Use the upstream training splits to build one annotation manifest per source, then run `prepare.audio` as described below. |

**Video layout.** Under `data/video/raw`, the `MSR-VTT`, `MSVD` and `DiDeMo` directories each contain `raw_videos/` and their respective annotation file (`msrvtt_train_9k.json`, `msvd_train.json`, `didemo_train.json`). The annotation is a JSON list of objects with `video`, `video_id` and `caption` (string or list). For LLaVA-Hound, fetch `llava-hound`, extract the frame archives and retain the upstream `video_instruction/train/sft` caption and QA JSONL files. For Something-Something V2, use the training videos and action labels. For both sources create a JSONL manifest with `video_id` and `path` (video or frame directory, relative to the manifest). Supply `pos_text` for the action label. Preserve the video IDs used in the annotations.

```bash
python -m prepare.frames --manifest data/video/raw/llava_hound/train.jsonl \
  --output data/video/raw/llava_hound/parquet_8frames/train.parquet
python -m prepare.frames --manifest data/video/raw/SmthSmthV2/train.jsonl \
  --output data/video/raw/SmthSmthV2/parquet_8frames/train.parquet
```

**Audio layout.** Each JSONL record has `id`, `audio` and optional clip times `start` and `end` in seconds. For AudioCaps and Clotho, `texts` lists captions. For classification, `texts` lists labels. For SpeechCOCO and AVE, `images` lists the positive image or ordered video frames. Media paths are relative to the manifest. An AudioCaps example is `{"id":"clip-1","audio":"clips/1.wav","texts":["A dog barks."]}`.

```bash
python -m prepare.audio --source audiocaps --manifest data/audio/raw/audiocaps/train.jsonl \
  --output data/audio/audiocaps/train/train.parquet
```


Return to the [training guide](../README.md#training).
