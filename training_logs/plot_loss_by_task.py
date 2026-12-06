"""Generate all training loss curves and window tables from the common-scale step logs."""
import csv
from collections import defaultdict
from itertools import zip_longest
from math import isfinite, nan
from pathlib import Path
from statistics import fmean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
FAMILIES = ["text", "video", "image", "audio", "visdoc", "tool", "gui", "memory"]
LABELS = {"text": "Text", "video": "Video", "image": "Image", "audio": "Audio",
          "visdoc": "VisDoc", "tool": "Tool", "gui": "GUI", "memory": "Memory"}
MODELS = ["3B", "7B"]
COLORS = ["#b45222", "#146990"]
STYLES = ["-", "--"]
END = 49_498
WIDTH = 1_000
WINDOWS = [(s, min(s + WIDTH - 1, END)) for s in range(1, END + 1, WIDTH)]


def load_groups():
    groups = defaultdict(list)
    with (ROOT / "Omni2Vec-3B.csv").open() as a, (ROOT / "Omni2Vec-7B.csv").open() as b:
        for step, (small, large) in enumerate(zip_longest(csv.DictReader(a), csv.DictReader(b)), 1):
            if small is None or large is None:
                raise ValueError("The two log lengths differ")
            family = small["task_family"]
            if (step != int(small["step"]) or step != int(large["step"])
                    or family != large["task_family"]):
                raise ValueError(f"Misaligned logs at step {step}")
            losses = float(small["loss"]), float(large["loss"])
            if family not in FAMILIES or not all(isfinite(v) for v in losses):
                raise ValueError(f"Invalid family or loss at step {step}")
            groups[family].append((step, *losses))
    if sum(map(len, groups.values())) != END:
        raise ValueError("Incomplete training logs")
    return groups


def window_table(groups):
    curves = {}
    with (ROOT / "loss_by_task_windows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["level", "family", "group", "first_step", "last_step", "updates_per_model",
                         "3b_mean_loss", "7b_mean_loss", "3b_median_loss", "7b_median_loss"])
        for family, rows in sorted(groups.items()):
            bins = [[] for _ in WINDOWS]
            for step, small, large in rows:
                bins[(step - 1) // WIDTH].append((small, large))
            means = []
            for bounds, values in zip(WINDOWS, bins):
                if values:
                    small, large = zip(*values)
                    pair = fmean(small), fmean(large)
                    writer.writerow(["family", family, family, *bounds, len(values), *pair, median(small), median(large)])
                    means.append(pair)
                else:
                    writer.writerow(["family", family, family, *bounds, 0, "", "", "", ""])
                    means.append((nan, nan))
            curves[family] = means
    return curves


def exposure_table(groups):
    with (ROOT / "loss_by_family_equal_updates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["family", "model", "global_step_at_family_update_100",
                         "global_step_at_family_update_500", "mean_family_updates_1_100",
                         "mean_family_updates_401_500", "relative_decrease_pct"])
        for family in FAMILIES:
            rows = groups[family]
            for col, model in enumerate(MODELS, 1):
                first = fmean(row[col] for row in rows[:100])
                later = fmean(row[col] for row in rows[400:500])
                writer.writerow([family, model, rows[99][0], rows[499][0],
                                 first, later, 100 * (first - later) / first])


def draw_panel(ax, pairs, start):
    selected = [(b / 1000, pair) for (_, b), pair in zip(WINDOWS, pairs) if b >= start]
    for i, (color, style) in enumerate(zip(COLORS, STYLES)):
        ax.plot([x for x, _ in selected], [v[i] for _, v in selected], color=color,
                linestyle=style, linewidth=1.2, marker=".", markersize=3)
    ax.set_xlim(start / 1000 - 0.45 if start else 0, 50.7)
    ticks = [5 if start else 0, 10, 20, 30, 40, END/1000]
    ax.set_xticks(ticks, ["5k" if start else "0", "10k", "20k", "30k", "40k", "49.5k"])
    ax.grid(axis="y", color="#dce0e2", linewidth=.6)
    ax.tick_params(labelsize=8, length=3)
    if not start:
        ax.set_ylim(bottom=0)
    else:
        bottom, top = ax.get_ylim()
        ax.set_ylim(max(0, bottom), top)


def save_family_figure(groups, curves):
    legend = [Line2D([], [], color=c, linestyle=s, lw=1.6, label=f"Omni2Vec-{m}")
              for c, s, m in zip(COLORS, STYLES, MODELS)]
    with PdfPages(ROOT / "loss_by_family_49498.pdf") as pdf:
        for offset in range(0, len(FAMILIES), 4):
            chosen = FAMILIES[offset:offset + 4]
            fig, axes = plt.subplots(len(chosen), 2, squeeze=False, figsize=(8.3, 9.0))
            fig.subplots_adjust(left=.09, right=.975, top=.846, bottom=.088, hspace=.60, wspace=.27)
            fig.text(.09, .965, "Training loss by task family", fontsize=16, va="top", fontweight="semibold")
            fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.975,.965),
                       ncol=2, frameon=False, handlelength=2.2, fontsize=8.5)
            fig.text(.09, .913, "All updates", fontsize=11, fontweight="semibold")
            fig.text(axes[0, 1].get_position().x0, .913, "From 5,000 updates", fontsize=11,
                     fontweight="semibold")
            for i, (family, row_axes) in enumerate(zip(chosen, axes)):
                row_axes[0].set_title(f"{LABELS[family]}   ·   {len(groups[family]):,} updates", fontsize=9,
                                      loc="left", pad=5)
                for ax, start in zip(row_axes, (0, 5000)):
                    draw_panel(ax, curves[family], start)
                    if i < len(chosen) - 1:
                        ax.tick_params(labelbottom=False)
            fig.text(.52,.040,"Cumulative training updates",ha="center",fontsize=10)
            fig.text(.019,.48,"Mean loss (common scale)",va="center",rotation=90,fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)



def overall_and_early_figures(groups, curves):
    rows = sorted(row for values in groups.values() for row in values)
    windows = []
    for start in range(0, len(rows), 500):
        batch = rows[start:start + 500]
        windows.append((batch[0][0], batch[-1][0], len(batch),
                        fmean(r[1] for r in batch), fmean(r[2] for r in batch)))
    with (ROOT / "release_gbs64_training_loss_windows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["first_step", "last_step", "num_updates", "3b_mean_loss", "7b_mean_loss"])
        writer.writerows(windows)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25), layout="constrained", width_ratios=[1.15, 1])
    for ax, start, title in zip(axes, (0, 5000), ("Full run", "From 5,000 updates")):
        selected = [r for r in windows if r[1] >= start]
        for j, (color, style, model) in enumerate(zip(COLORS, STYLES, MODELS), 3):
            ax.plot([r[1] for r in selected], [r[j] for r in selected], color=color,
                    ls=style, lw=1.55, label=f"Omni2Vec-{model}")
        ticks = [start, 10000, 20000, 30000, 40000, END]
        ax.set_xticks(ticks, ["0" if start == 0 else "5k", "10k", "20k", "30k", "40k", "49.5k"])
        ax.set_xlim(max(0, start - 300), 50500)
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", alpha=.22)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Cumulative training updates", fontsize=9)
        ax.set_ylabel("Mean loss (common scale)", fontsize=9)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[1].margins(y=.12)
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"release_gbs64_training_loss.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(8.3, 6.4), layout="constrained", sharex=True)
    overall = [(fmean(r[1] for r in rows[i:i + WIDTH]), fmean(r[2] for r in rows[i:i + WIDTH]))
               for i in range(0, 10000, WIDTH)]
    panels = [("All updates", overall)]
    for family in ("image", "video", "visdoc", "audio", "text", "tool", "gui", "memory"):
        panels.append((LABELS[family], curves[family][:10]))
    for ax, (label, pairs) in zip(axes.flat, panels):
        for j, (color, style, model) in enumerate(zip(COLORS, STYLES, MODELS)):
            ax.plot(range(1, 11), [pair[j] for pair in pairs], marker=".", color=color,
                    ls=style, lw=1.4, label=f"Omni2Vec-{model}")
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xticks([1, 4, 7, 10])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.22)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Training loss by task family, steps 1–10,000", fontsize=13)
    fig.supxlabel("Cumulative training updates (thousands)", fontsize=10)
    fig.supylabel("Mean loss (common scale)", fontsize=10)
    fig.savefig(ROOT / "loss_by_family_1k_10k.pdf")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.spines.right":False, "axes.spines.top":False})
    groups = load_groups()
    curves = window_table(groups)
    overall_and_early_figures(groups, curves)
    exposure_table(groups)
    save_family_figure(groups, curves)


if __name__ == "__main__":
    main()
