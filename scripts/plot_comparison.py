"""Draw the A vs B comparison figures for the slides.

Reads a folder written by ``scripts/compare_results.py`` (``aggregated.csv``,
``runs.csv``, ``learning_curves.csv``, ``per_suit_combination.csv``) and saves
PNG figures in a ``figures/`` subfolder of it (or in ``--output-dir``):

- ``macro_f1_vs_percentage.png``: test Macro-F1 vs training percentage,
  mean ± sample std over seeds, single seeds as dots.
- ``training_time.png``: total training time per run (minutes, log scale).
- ``inference_time.png``: inference milliseconds per pair.
- ``learning_curves_valid_f1.png``: validation Macro-F1 per epoch, mean ± std.
- ``learning_curves_train_loss.png``: training loss per epoch, mean ± std
  (both approaches minimise the cross-entropy on the outcome).
- ``per_suit_combination.png``: accuracy on the 9 ordered suit combinations.

Requires matplotlib (``pip install matplotlib``); the comparison itself does not.

Usage::

    python scripts/plot_comparison.py results/comparison/<run_folder>
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

APPROACHES = ("A_deepproblog", "B_neural_baseline")
LABELS = {"A_deepproblog": "A · DeepProbLog", "B_neural_baseline": "B · Baseline neurale"}
COLORS = {"A_deepproblog": "#2563eb", "B_neural_baseline": "#ea580c"}
MARKERS = {"A_deepproblog": "o", "B_neural_baseline": "s"}
SUITS = ("hearts", "clubs", "spades")
SUIT_LABELS = {"hearts": "Cuori", "clubs": "Fiori", "spades": "Picche"}
DPI = 200


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found in {path.parent}: run compare_results.py first.")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value: str) -> float | None:
    return float(value) if value not in ("", None) else None


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample std (n-1), the group convention."""
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return mean, std


def _style(ax, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _by_approach(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["approach"]].append(row)
    for approach in grouped:
        grouped[approach].sort(key=lambda r: int(r["training_percentage"]))
    return grouped


def plot_macro_f1(aggregated, runs, split: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    agg = _by_approach(aggregated)
    for approach in APPROACHES:
        rows = agg.get(approach)
        if not rows:
            continue
        x = [int(r["training_percentage"]) for r in rows]
        y = [float(r["macro_f1_mean"]) for r in rows]
        err = [float(r["macro_f1_std"] or 0) for r in rows]
        ax.errorbar(x, y, yerr=err, color=COLORS[approach], marker=MARKERS[approach], markersize=7,
                    linewidth=2, capsize=5, label=LABELS[approach])
        seeds = [r for r in runs if r["approach"] == approach]
        offset = -1.2 if approach == APPROACHES[0] else 1.2
        ax.scatter([int(r["training_percentage"]) + offset for r in seeds], [float(r["macro_f1"]) for r in seeds],
                   color=COLORS[approach], alpha=0.35, s=18, zorder=1)
    ax.set_xticks([20, 50, 100], ["20%", "50%", "100%"])
    split_label = "test" if split == "test" else "validation"
    _style(ax, title=f"Macro-F1 sul {split_label} vs dati di training",
           xlabel="Quota del training set", ylabel="Macro-F1")
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.0, -0.2, "Media ± dev. std campionaria su 3 seed; punti chiari = singoli seed.",
            transform=ax.transAxes, fontsize=8, color="#555")
    return _save(fig, out / "macro_f1_vs_percentage.png")


def _grouped_bars(aggregated, metric: str, scale: float, *, title: str, ylabel: str, log: bool, out_path: Path,
                  fmt: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    agg = _by_approach(aggregated)
    percentages = sorted({int(r["training_percentage"]) for r in aggregated})
    width = 0.38
    for i, approach in enumerate(APPROACHES):
        rows = {int(r["training_percentage"]): r for r in agg.get(approach, [])}
        xs, ys, errs = [], [], []
        for j, pct in enumerate(percentages):
            row = rows.get(pct)
            if row is None or _num(row.get(f"{metric}_mean", "")) is None:
                continue
            xs.append(j + (i - 0.5) * width)
            ys.append(float(row[f"{metric}_mean"]) * scale)
            errs.append(float(row[f"{metric}_std"] or 0) * scale)
        bars = ax.bar(xs, ys, width, yerr=errs, capsize=4, color=COLORS[approach], label=LABELS[approach])
        ax.bar_label(bars, labels=[format(y, fmt) for y in ys], padding=3, fontsize=8)
    ax.set_xticks(range(len(percentages)), [f"{p}%" for p in percentages])
    if log:
        ax.set_yscale("log")
    _style(ax, title=title, xlabel="Quota del training set", ylabel=ylabel)
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, out_path)


def plot_learning_curves(curves, column: str, *, title: str, ylabel: str, out_path: Path) -> Path:
    percentages = sorted({int(r["training_percentage"]) for r in curves})
    fig, axes = plt.subplots(1, len(percentages), figsize=(4.2 * len(percentages), 4), sharey=True)
    if len(percentages) == 1:
        axes = [axes]
    for ax, pct in zip(axes, percentages):
        for approach in APPROACHES:
            per_epoch: dict[int, list[float]] = defaultdict(list)
            for r in curves:
                if r["approach"] == approach and int(r["training_percentage"]) == pct and _num(r[column]) is not None:
                    per_epoch[int(r["epoch"])].append(float(r[column]))
            if not per_epoch:
                continue
            epochs = sorted(per_epoch)
            stats = [_mean_std(per_epoch[e]) for e in epochs]
            mean = [m for m, _ in stats]
            std = [s for _, s in stats]
            ax.plot(epochs, mean, color=COLORS[approach], linewidth=2, label=LABELS[approach])
            ax.fill_between(epochs, [m - s for m, s in stats], [m + s for m, s in stats],
                            color=COLORS[approach], alpha=0.15, linewidth=0)
        ax.set_title(f"{pct}% del training", fontsize=11)
        ax.set_xlabel("Epoca")
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.01, ha="left")
    return _save(fig, out_path)


def plot_suit_combinations(suits, out: Path) -> Path:
    percentages = sorted({int(r["training_percentage"]) for r in suits})
    approaches = [a for a in APPROACHES if any(r["approach"] == a for r in suits)]
    fig, axes = plt.subplots(len(approaches), len(percentages),
                             figsize=(3.3 * len(percentages), 3.1 * len(approaches)), squeeze=False)
    image = None
    for i, approach in enumerate(approaches):
        for j, pct in enumerate(percentages):
            ax = axes[i][j]
            grid = [[float("nan")] * 3 for _ in range(3)]
            for r in suits:
                if r["approach"] == approach and int(r["training_percentage"]) == pct:
                    s1, s2 = r["suit_combination"].split("_vs_")
                    grid[SUITS.index(s1)][SUITS.index(s2)] = float(r["accuracy_mean"])
            image = ax.imshow(grid, vmin=0.5, vmax=1.0, cmap="Blues")
            for a in range(3):
                for b in range(3):
                    value = grid[a][b]
                    if not math.isnan(value):
                        ax.text(b, a, f"{value:.2f}", ha="center", va="center", fontsize=9,
                                color="white" if value > 0.8 else "#111")
            ticks = [SUIT_LABELS[s] for s in SUITS]
            ax.set_xticks(range(3), ticks, fontsize=8)
            ax.set_yticks(range(3), ticks if j == 0 else [""] * 3, fontsize=8)
            if i == len(approaches) - 1:
                ax.set_xlabel("Seme carta 2")
            if j == 0:
                ax.set_ylabel(f"{LABELS[approach]}\nSeme carta 1")
            if i == 0:
                ax.set_title(f"{pct}% del training", fontsize=11)
    fig.suptitle("Accuracy per combinazione di semi (media sui seed)", fontsize=13, fontweight="bold",
                 x=0.01, ha="left")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Accuracy")
    fig.savefig(out / "per_suit_combination.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out / "per_suit_combination.png"


def make_figures(comparison_dir: Path, output_dir: Path | None = None) -> list[Path]:
    """Create every figure and return their paths."""
    aggregated = _read_csv(comparison_dir / "aggregated.csv")
    runs = _read_csv(comparison_dir / "runs.csv")
    curves = _read_csv(comparison_dir / "learning_curves.csv")
    suits = _read_csv(comparison_dir / "per_suit_combination.csv")
    split = runs[0]["split"] if runs else "test"
    out = output_dir or comparison_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_macro_f1(aggregated, runs, split, out),
        _grouped_bars(aggregated, "total_training_seconds", 1 / 60, title="Tempo di training (30 epoche)",
                      ylabel="Minuti (scala log)", log=True, out_path=out / "training_time.png", fmt=".0f"),
        _grouped_bars(aggregated, "eval_ms_per_pair", 1.0, title="Tempo di inferenza per coppia",
                      ylabel="Millisecondi per coppia", log=False, out_path=out / "inference_time.png", fmt=".2f"),
        plot_learning_curves(curves, "valid_macro_f1", title="Macro-F1 sul validation durante il training",
                             ylabel="Macro-F1 (validation)", out_path=out / "learning_curves_valid_f1.png"),
        plot_learning_curves(curves, "train_loss", title="Loss di training (cross-entropy sull'esito)",
                             ylabel="Loss", out_path=out / "learning_curves_train_loss.png"),
    ]
    if suits:
        paths.append(plot_suit_combinations(suits, out))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comparison_dir", type=Path, help="Folder written by compare_results.py.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <comparison_dir>/figures.")
    args = parser.parse_args(argv)
    try:
        paths = make_figures(args.comparison_dir, args.output_dir)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Plotting failed: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
