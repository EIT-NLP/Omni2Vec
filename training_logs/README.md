# Omni2Vec training logs and checkpoint evaluations

[Omni2Vec-3B training log](Omni2Vec-3B.csv) and [Omni2Vec-7B training log](Omni2Vec-7B.csv) contain one row per optimizer update, from step 1 through 49,498. Both models used a global batch of 64. Each row includes the recorded learning rate and gradient norm, the original scalar loss, and a loss on a common reporting scale.

## Reading the loss columns

`loss_raw` preserves the scalar logged by the trainer. The GradCache path divided the detached scalar by the distributed world size of eight before logging it. The standard path logged the scalar directly. For each update, `loss = loss_raw × loss_multiplier`. The multiplier is 8 when `training_path` is `gradcache` and 1 when it is `standard`. All loss figures and window tables use `loss`. This correction applies to reporting only. The trainer rounded the raw loss to four decimal places, so a logged zero stays zero after rescaling.

Runtime records for each retained update were matched against the checkpoint history using the raw loss, learning rate and gradient norm. The table gives the number of updates on each path.

| Model | GradCache | Standard | Total |
|---|---:|---:|---:|
| Omni2Vec-3B | 10,556 | 38,942 | 49,498 |
| Omni2Vec-7B | 11,714 | 37,784 | 49,498 |

For 3B, the last 11,498 updates used the standard path. For 7B, the first 7,000 updates used the standard path. At other steps the route was selected per batch. The per-step CSVs record the observed route.

The [full training loss curve (PDF)](release_gbs64_training_loss.pdf) and [PNG preview](release_gbs64_training_loss.png) show all 49,498 updates. Each point is the arithmetic mean over a consecutive, non-overlapping window of 500 updates, plotted at the last step in the window. The last point covers steps 49,001 through 49,498 (498 updates). The right panel expands the vertical scale for the points from step 5,000 onward. The [plotted values](release_gbs64_training_loss_windows.csv) include the inclusive step bounds and number of updates for every point.

## Loss by task family

The `task_family` column identifies the family scheduled at each update. Both models follow the same family sequence and use different learning-rate schedules. The [early loss figure](loss_by_family_1k_10k.pdf) shows the first 10,000 updates. The [full task-family curves](loss_by_family_49498.pdf) cover Image, Video, VisDoc, Audio, Text, Tool, GUI and Memory. For each family, the left panel shows the full run and the right panel expands the vertical scale from step 5,000 onward.

Each point averages the updates for that family within a non-overlapping window of 1,000 global updates. The point at 5,000 covers steps 4,001–5,000. The final window covers steps 49,001–49,498. The [window data](loss_by_task_windows.csv) give the number of updates and the mean and median loss for each model.

The [comparison at equal numbers of family updates](loss_by_family_equal_updates.csv) measures the relative change from a family's first 100 updates to its 401st–500th updates. Text loss declined by about 99% for both model sizes. The decline was about 85% for video and 71–74% for audio. These are descriptive comparisons of the recorded training objective. Data mixtures, negative examples and interleaving with other families also affect the curves.

To regenerate all training loss figures and their tables from the two per-step CSVs, run `python plot_loss_by_task.py` from this directory with Matplotlib installed.

## MMEB-V3 at steps 1,000 through 10,000

The [checkpoint table](checkpoint_scores_1k_10k.csv) and [score curves](checkpoint_scores_1k_10k.pdf) use all 190 MMEB-V3 datasets at each of the ten checkpoints per model, including MCMR. Each model sees 64,000 training examples per 1,000 updates in this interval, counting repeated exposures.

| Column | Meaning |
|---|---|
| `step` | Cumulative optimizer updates for both models |
| `cumulative_training_examples` | Training examples seen through that step in each run |
| `3b_full190`, `7b_full190` | Unweighted mean of the 190 dataset scores for each model |

[Per-dataset results](checkpoint_tasks_1k_10k.csv) include the model, step, task family, dataset name, evaluated query count and primary metric. Scores are percentages. Text and visual-document tasks use linear-gain nDCG@5. All other families use Hit@1. Dataset scores are rounded to two decimal places, then averaged with equal weight per dataset and rounded to two decimal places. The two fixed page splits and the published document-level judgments are used throughout. The public revisions are [ViDoSeek-page-fixed](https://huggingface.co/datasets/VLM2Vec/ViDoSeek-page-fixed/tree/5f41233e82158a01504473d12894e7b6af2743d6), [MMLongBench-page-fixed](https://huggingface.co/datasets/VLM2Vec/MMLongBench-page-fixed/tree/cd9ed724ff36f61ed699fb5bbbc0986573ffac0d), [ViDoSeek-doc](https://huggingface.co/datasets/VLM2Vec/ViDoSeek/tree/ad7e5f0dfc391c999d517a2111651716f6b101b4), and [MMLongBench-doc](https://huggingface.co/datasets/VLM2Vec/MMLongBench-doc/tree/1c2ee8f611a6c552d4bd90daca3a92d7a55ff806).
