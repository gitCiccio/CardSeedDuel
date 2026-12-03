"""Compare Approach A (DeepProbLog) and Approach B (neural baseline) training runs.

The script reads the per-seed ``summary.json`` files written by
``scripts/train_deepproblog.py`` and ``scripts/train_baseline.py``, checks
that the runs are comparable (same configuration, same device, test evaluated)
and aggregates them per approach and training percentage (20/50/100%) over
the seeds (mean, sample std with n-1, min, max).

Folder layouts (see docs/VERIFICA_CAMPI_RUN.md, section 3.5):

- A: ``results/runs/deepproblog/<run_id>/summary.json`` (one seed per run).
- B: ``results/runs/baseline/<run_id>/seed_<N>/summary.json`` for multi-seed
  runs, or ``results/runs/baseline/<run_id>/summary.json`` for single-seed
  runs. The aggregated multi-seed ``summary.json`` is ignored because it does
  not contain every field (for example the test ``per_suit_combination``).

Outputs, written to a new timestamped folder under ``--output-root``:

- ``runs.csv``: one row per (approach, percentage, seed) with every metric.
- ``aggregated.csv``: mean/std/min/max per approach and percentage.
- ``comparison.md``: Markdown tables A vs B, ready for the slides.
- ``learning_curves.csv``: per-epoch train/valid loss and valid Macro-F1.
- ``per_suit_combination.csv``: accuracy on the 9 ordered suit combinations.
- ``comparison.json``: everything above plus the list of runs used and warnings.

Only the Python standard library is used, so the comparison can be run on a
machine without PyTorch or DeepProbLog installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEEPPROBLOG_ROOT = PROJECT_ROOT / "results" / "runs" / "deepproblog"
DEFAULT_BASELINE_ROOT = PROJECT_ROOT / "results" / "runs" / "baseline"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "comparison"

APPROACH_A = "A_deepproblog"
APPROACH_B = "B_neural_baseline"
APPROACH_LABELS = {APPROACH_A: "A (DeepProbLog)", APPROACH_B: "B (baseline)"}

# Training pairs per percentage, used when an old run lacks history[].train.sample_count.
TRAIN_PAIRS_BY_PERCENTAGE = {20: 6000, 50: 15000, 100: 30000}

# Settings that must be identical across all runs for a fair comparison.
CONFIG_KEYS = ("image_size", "batch_size", "lr", "epochs")

# Per-run metrics aggregated over seeds (column name -> description in the Markdown table).
AGGREGATED_METRICS = (
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "total_training_seconds",
    "train_ms_per_pair",
    "eval_ms_per_pair",
    "best_epoch",
    "epochs_completed",
    "cache_seconds",
)

RUN_COLUMNS = (
    "approach",
    "training_percentage",
    "seed",
    "run_id",
    "split",
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "loss",
    "total_training_seconds",
    "train_ms_per_pair",
    "eval_ms_per_pair",
    "trainable_parameters",
    "best_epoch",
    "epochs_completed",
    "cache_seconds",
    "device",
    "summary_path",
)


class ComparisonError(Exception):
    """Raised when the runs cannot be compared."""


@dataclass
class RunRecord:
    """One per-seed run of one approach, as read from its summary.json."""

    approach: str
    percentage: int
    seed: int
    run_id: str
    path: Path
    report: dict[str, Any]
    display_path: str = ""


def _display_path(path: Path, root: Path) -> str:
    """Path shown in outputs: relative to the project, else to the runs root (never absolute)."""
    resolved = path.resolve()
    for base in (PROJECT_ROOT.resolve(), root.resolve().parent):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return path.name


@dataclass
class Collection:
    """Runs selected for the comparison plus the warnings raised while reading them."""

    runs: list[RunRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def aggregate(values: Sequence[float]) -> dict[str, float | int]:
    """Mean, sample std (n-1, group convention), min and max over seeds.

    Note: metrics.aggregate_metric_runs and the aggregated baseline summary use the
    population std (n) instead; the group agreed to report the sample std.
    """
    if not values:
        raise ComparisonError("Cannot aggregate an empty sequence of values.")
    floats = [float(v) for v in values]
    n = len(floats)
    mean = sum(floats) / n
    variance = sum((x - mean) ** 2 for x in floats) / (n - 1) if n > 1 else 0.0
    return {"count": n, "mean": mean, "std": math.sqrt(variance), "min": min(floats), "max": max(floats)}


# --------------------------------------------------------------------------- reading


def _is_per_seed_report(report: dict[str, Any]) -> bool:
    """Per-seed reports have a history; the aggregated multi-seed baseline report does not."""
    return "history" in report and "seed" in report and "approach" in report


def discover_runs(roots: Iterable[Path], warnings: list[str]) -> list[RunRecord]:
    """Find every per-seed summary.json below the given roots."""
    records: list[RunRecord] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            warnings.append(f"Folder not found, skipped: {root}")
            continue
        for path in sorted(root.rglob("summary.json")):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                warnings.append(f"Unreadable summary skipped: {path} ({exc})")
                continue
            if not isinstance(report, dict) or not _is_per_seed_report(report):
                continue
            approach = report["approach"]
            if approach not in APPROACH_LABELS:
                warnings.append(f"Unknown approach {approach!r} skipped: {path}")
                continue
            records.append(
                RunRecord(
                    approach=approach,
                    percentage=int(report["training_percentage"]),
                    seed=int(report["seed"]),
                    run_id=str(report.get("run_id", path.parent.name)),
                    path=path,
                    report=report,
                    display_path=_display_path(path, root),
                )
            )
    return records


def select_runs(
    records: list[RunRecord],
    *,
    seeds: Sequence[int] | None,
    percentages: Sequence[int] | None,
    on_duplicate: str,
    warnings: list[str],
) -> list[RunRecord]:
    """Filter by seed/percentage and resolve duplicated (approach, percentage, seed) runs."""
    filtered = [
        r
        for r in records
        if (seeds is None or r.seed in seeds) and (percentages is None or r.percentage in percentages)
    ]
    groups: dict[tuple[str, int, int], list[RunRecord]] = defaultdict(list)
    for record in filtered:
        groups[(record.approach, record.percentage, record.seed)].append(record)

    selected: list[RunRecord] = []
    duplicates: list[str] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r.run_id)
        if len(group) > 1:
            listed = ", ".join(r.display_path for r in group)
            if on_duplicate == "error":
                duplicates.append(f"{key[0]} {key[1]}% seed {key[2]}: {listed}")
                continue
            warnings.append(
                f"Several runs for {key[0]} {key[1]}% seed {key[2]}; using the most recent "
                f"({group[-1].run_id}). Candidates: {listed}"
            )
        selected.append(group[-1])
    if duplicates:
        raise ComparisonError(
            "More than one run for the same approach, percentage and seed. Move the extra runs "
            "out of the folder, filter them, or pass --on-duplicate latest:\n  "
            + "\n  ".join(duplicates)
        )
    return selected


# --------------------------------------------------------------------------- checks


def check_runs(runs: list[RunRecord], *, split: str, warnings: list[str]) -> None:
    """Check that the runs are comparable; problems become warnings, missing data errors."""
    if not runs:
        raise ComparisonError("No per-seed summary.json found for either approach.")

    approaches = {r.approach for r in runs}
    for approach in APPROACH_LABELS:
        if approach not in approaches:
            warnings.append(f"No runs found for {APPROACH_LABELS[approach]}: the comparison is one-sided.")

    if split == "test":
        missing = [r for r in runs if not r.report.get("test_evaluated") or r.report.get("test") is None]
        if missing:
            listed = "\n  ".join(r.display_path for r in missing)
            raise ComparisonError(
                "These runs were not evaluated on the test set (--evaluate-test missing). "
                "Re-run them or use --split valid to compare on validation:\n  " + listed
            )

    for key in CONFIG_KEYS:
        values = {json.dumps(r.report.get(key)) for r in runs}
        if len(values) > 1:
            detail = ", ".join(
                f"{APPROACH_LABELS[r.approach]} {r.percentage}% s{r.seed}={r.report.get(key)}" for r in runs
            )
            warnings.append(f"Configuration '{key}' differs between runs: {detail}")

    devices = {str((r.report.get("hardware") or {}).get("device")) for r in runs}
    if len(devices) > 1:
        warnings.append(f"Runs measured on different devices {sorted(devices)}: timings are not comparable.")
    machines = {
        json.dumps(
            [(r.report.get("hardware") or {}).get(k) for k in ("processor", "cpu_count", "platform")]
        )
        for r in runs
    }
    if len(machines) > 1:
        warnings.append("Runs come from different machines (processor/CPU count/platform differ): timings are not comparable.")

    for r in runs:
        if r.report.get("resumed_from"):
            warnings.append(
                f"{r.display_path} was resumed from a checkpoint: cache_seconds and hardware refer to the last session only."
            )

    by_cell: dict[tuple[str, int], set[int]] = defaultdict(set)
    for r in runs:
        by_cell[(r.approach, r.percentage)].add(r.seed)
    all_seeds = set().union(*by_cell.values())
    for (approach, percentage), seeds in sorted(by_cell.items()):
        if seeds != all_seeds:
            warnings.append(
                f"{APPROACH_LABELS[approach]} {percentage}% has seeds {sorted(seeds)}, expected {sorted(all_seeds)}."
            )


# --------------------------------------------------------------------------- per-run rows


def _train_ms_per_pair(record: RunRecord) -> float | None:
    """Training milliseconds per pair from history (falls back to the known subset sizes)."""
    total_seconds = 0.0
    total_pairs = 0
    for entry in record.report.get("history") or []:
        train = entry.get("train") or {}
        if "elapsed_seconds" not in train:
            return None
        pairs = train.get("sample_count") or TRAIN_PAIRS_BY_PERCENTAGE.get(record.percentage)
        if not pairs:
            return None
        total_seconds += float(train["elapsed_seconds"])
        total_pairs += int(pairs)
    return (total_seconds * 1000.0 / total_pairs) if total_pairs else None


def _evaluation(record: RunRecord, split: str) -> dict[str, Any]:
    """Return the metrics of the selected split (test, or valid at the best epoch)."""
    if split == "test":
        return record.report["test"]
    best_epoch = record.report.get("best_epoch")
    for entry in record.report.get("history") or []:
        if entry.get("epoch") == best_epoch:
            return entry["valid"]
    raise ComparisonError(f"Best epoch {best_epoch} not found in the history of {record.display_path}.")


def build_run_row(record: RunRecord, split: str) -> dict[str, Any]:
    """Flatten one run into a CSV-ready row."""
    metrics = _evaluation(record, split)
    report = record.report
    return {
        "approach": record.approach,
        "training_percentage": record.percentage,
        "seed": record.seed,
        "run_id": record.run_id,
        "split": split,
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "macro_precision": metrics.get("macro_precision"),
        "macro_recall": metrics.get("macro_recall"),
        "loss": metrics.get("loss"),
        "total_training_seconds": report.get("total_training_seconds"),
        "train_ms_per_pair": _train_ms_per_pair(record),
        "eval_ms_per_pair": metrics.get("ms_per_pair"),
        "trainable_parameters": report.get("trainable_parameters"),
        "best_epoch": report.get("best_epoch"),
        "epochs_completed": report.get("epochs_completed"),
        "cache_seconds": report.get("cache_seconds"),
        "device": (report.get("hardware") or {}).get("device"),
        "summary_path": record.display_path,
    }


def build_aggregates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate run rows over seeds for every (approach, percentage)."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["approach"], row["training_percentage"])].append(row)
    aggregates: list[dict[str, Any]] = []
    for (approach, percentage), group in sorted(groups.items()):
        entry: dict[str, Any] = {
            "approach": approach,
            "training_percentage": percentage,
            "seeds": sorted(row["seed"] for row in group),
            "trainable_parameters": group[0]["trainable_parameters"],
            "metrics": {},
        }
        for metric in AGGREGATED_METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            if values:
                entry["metrics"][metric] = aggregate(values)
        aggregates.append(entry)
    return aggregates


def build_learning_curves(runs: list[RunRecord]) -> list[dict[str, Any]]:
    """Long-format per-epoch curves; train loss and valid metrics exist in both approaches."""
    rows: list[dict[str, Any]] = []
    for record in runs:
        for entry in record.report.get("history") or []:
            train = entry.get("train") or {}
            valid = entry.get("valid") or {}
            rows.append(
                {
                    "approach": record.approach,
                    "training_percentage": record.percentage,
                    "seed": record.seed,
                    "epoch": entry.get("epoch"),
                    "train_loss": train.get("loss"),
                    "train_seconds": train.get("elapsed_seconds"),
                    "valid_loss": valid.get("loss"),
                    "valid_accuracy": valid.get("accuracy"),
                    "valid_macro_f1": valid.get("macro_f1"),
                }
            )
    return rows


def build_suit_combinations(runs: list[RunRecord], split: str) -> list[dict[str, Any]]:
    """Mean accuracy per ordered suit combination, per approach and percentage."""
    acc: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for record in runs:
        if split == "test":
            combos = (record.report.get("test") or {}).get("per_suit_combination")
        else:
            combos = record.report.get("best_valid_per_suit_combination")
        for name, values in (combos or {}).items():
            acc[(record.approach, record.percentage, name)].append(float(values["accuracy"]))
    rows = []
    for (approach, percentage, name), values in sorted(acc.items()):
        stats = aggregate(values)
        rows.append(
            {
                "approach": approach,
                "training_percentage": percentage,
                "suit_combination": name,
                "seeds": stats["count"],
                "accuracy_mean": stats["mean"],
                "accuracy_std": stats["std"],
            }
        )
    return rows


def build_suit_diagnostics(runs: list[RunRecord], split: str) -> list[dict[str, Any]]:
    """Approach A only: SuitNet accuracy (direct and up to cyclic rotation)."""
    key = f"{split}_suit_diagnostics"
    groups: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in runs:
        diag = record.report.get(key)
        if record.approach != APPROACH_A or not diag:
            continue
        for metric in ("accuracy", "accuracy_up_to_rotation"):
            if metric in diag:
                groups[record.percentage][metric].append(float(diag[metric]))
    return [
        {"training_percentage": percentage, **{m: aggregate(v) for m, v in metrics.items()}}
        for percentage, metrics in sorted(groups.items())
    ]


# --------------------------------------------------------------------------- output


def _fmt(stats: dict[str, Any] | None, digits: int = 4) -> str:
    if not stats:
        return "n/d"
    if stats["count"] == 1:
        return f"{stats['mean']:.{digits}f}"
    return f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"


def render_markdown(
    aggregates: list[dict[str, Any]],
    suit_diagnostics: list[dict[str, Any]],
    *,
    split: str,
    warnings: list[str],
    runs: list[RunRecord],
) -> str:
    """Human-readable comparison tables."""
    by_key = {(a["approach"], a["training_percentage"]): a for a in aggregates}
    percentages = sorted({a["training_percentage"] for a in aggregates})
    split_label = "test" if split == "test" else "validation (best epoch)"
    lines = [
        "# Confronto Approccio A (DeepProbLog) vs Approccio B (baseline)",
        "",
        f"Split valutato: **{split_label}**. Valori: media ± deviazione standard campionaria (n−1) sui seed.",
        "",
        "## Qualità",
        "",
        "| % train | Approccio | Seed | Accuracy | Macro-F1 | Macro-precision | Macro-recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for percentage in percentages:
        for approach in APPROACH_LABELS:
            agg = by_key.get((approach, percentage))
            if agg is None:
                continue
            m = agg["metrics"]
            lines.append(
                f"| {percentage}% | {APPROACH_LABELS[approach]} | {', '.join(map(str, agg['seeds']))} | "
                f"{_fmt(m.get('accuracy'))} | {_fmt(m.get('macro_f1'))} | "
                f"{_fmt(m.get('macro_precision'))} | {_fmt(m.get('macro_recall'))} |"
            )

    lines += [
        "",
        "## Costo computazionale",
        "",
        "| % train | Approccio | Tempo training (s) | ms/coppia train | ms/coppia inferenza | Best epoch | Cache (s) | Parametri |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for percentage in percentages:
        for approach in APPROACH_LABELS:
            agg = by_key.get((approach, percentage))
            if agg is None:
                continue
            m = agg["metrics"]
            params = agg["trainable_parameters"]
            lines.append(
                f"| {percentage}% | {APPROACH_LABELS[approach]} | {_fmt(m.get('total_training_seconds'), 1)} | "
                f"{_fmt(m.get('train_ms_per_pair'), 2)} | {_fmt(m.get('eval_ms_per_pair'), 2)} | "
                f"{_fmt(m.get('best_epoch'), 1)} | {_fmt(m.get('cache_seconds'), 1)} | "
                f"{params if params is not None else 'n/d'} |"
            )

    lines += [
        "",
        "## Differenze A − B (sulle medie)",
        "",
        "| % train | Δ Accuracy | Δ Macro-F1 | Tempo training A/B | Inferenza A/B |",
        "|---|---|---|---|---|",
    ]
    for percentage in percentages:
        a = by_key.get((APPROACH_A, percentage))
        b = by_key.get((APPROACH_B, percentage))
        if a is None or b is None:
            continue
        lines.append(
            f"| {percentage}% | {_delta(a, b, 'accuracy')} | {_delta(a, b, 'macro_f1')} | "
            f"{_ratio(a, b, 'total_training_seconds')} | {_ratio(a, b, 'eval_ms_per_pair')} |"
        )

    if suit_diagnostics:
        lines += [
            "",
            "## Diagnostica dei semi (solo A, SuitNet)",
            "",
            "| % train | Accuracy diretta | Accuracy a meno della rotazione |",
            "|---|---|---|",
        ]
        for row in suit_diagnostics:
            lines.append(
                f"| {row['training_percentage']}% | {_fmt(row.get('accuracy'))} | "
                f"{_fmt(row.get('accuracy_up_to_rotation'))} |"
            )

    lines += ["", "## Avvisi", ""]
    lines += [f"- {w}" for w in warnings] if warnings else ["- Nessuno."]
    lines += ["", "## Run utilizzati", ""]
    lines += [
        f"- {APPROACH_LABELS[r.approach]} {r.percentage}% seed {r.seed}: `{r.run_id}`"
        for r in sorted(runs, key=lambda r: (r.approach, r.percentage, r.seed))
    ]
    return "\n".join(lines) + "\n"


def _delta(a: dict[str, Any], b: dict[str, Any], metric: str) -> str:
    ma, mb = a["metrics"].get(metric), b["metrics"].get(metric)
    return f"{ma['mean'] - mb['mean']:+.4f}" if ma and mb else "n/d"


def _ratio(a: dict[str, Any], b: dict[str, Any], metric: str) -> str:
    ma, mb = a["metrics"].get(metric), b["metrics"].get(metric)
    if not ma or not mb or mb["mean"] == 0:
        return "n/d"
    return f"{ma['mean'] / mb['mean']:.2f}×"


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _flatten_aggregates(aggregates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    columns = ["approach", "training_percentage", "seeds", "trainable_parameters"]
    for metric in AGGREGATED_METRICS:
        columns += [f"{metric}_{stat}" for stat in ("mean", "std", "min", "max")]
    rows = []
    for agg in aggregates:
        row: dict[str, Any] = {
            "approach": agg["approach"],
            "training_percentage": agg["training_percentage"],
            "seeds": " ".join(map(str, agg["seeds"])),
            "trainable_parameters": agg["trainable_parameters"],
        }
        for metric, stats in agg["metrics"].items():
            for stat in ("mean", "std", "min", "max"):
                row[f"{metric}_{stat}"] = stats[stat]
        rows.append(row)
    return rows, columns


# --------------------------------------------------------------------------- CLI


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deepproblog-root", type=Path, default=DEFAULT_DEEPPROBLOG_ROOT,
                        help="Folder with Approach A runs (default: results/runs/deepproblog).")
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT,
                        help="Folder with Approach B runs (default: results/runs/baseline).")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="Where the timestamped comparison folder is created (default: results/comparison).")
    parser.add_argument("--split", choices=("test", "valid"), default="test",
                        help="Metrics to compare: final test set (default) or validation at the best epoch.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Only use these seeds (default: all found).")
    parser.add_argument("--percentages", type=int, nargs="+", choices=(20, 50, 100), default=None,
                        help="Only use these training percentages (default: all found).")
    parser.add_argument("--on-duplicate", choices=("error", "latest"), default="error",
                        help="What to do when the same approach/percentage/seed has several runs.")
    return parser.parse_args(argv)


def run_comparison(args: argparse.Namespace) -> Path:
    """Run the whole comparison and return the output folder."""
    collection = Collection()
    records = discover_runs([args.deepproblog_root, args.baseline_root], collection.warnings)
    collection.runs = select_runs(
        records,
        seeds=args.seeds,
        percentages=args.percentages,
        on_duplicate=args.on_duplicate,
        warnings=collection.warnings,
    )
    check_runs(collection.runs, split=args.split, warnings=collection.warnings)

    rows = [build_run_row(r, args.split) for r in collection.runs]
    aggregates = build_aggregates(rows)
    curves = build_learning_curves(collection.runs)
    suits = build_suit_combinations(collection.runs, args.split)
    suit_diagnostics = build_suit_diagnostics(collection.runs, args.split)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / f"{timestamp}_{args.split}_{uuid4().hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=False)

    _write_csv(output_dir / "runs.csv", rows, RUN_COLUMNS)
    flat, columns = _flatten_aggregates(aggregates)
    _write_csv(output_dir / "aggregated.csv", flat, columns)
    _write_csv(
        output_dir / "learning_curves.csv",
        curves,
        ("approach", "training_percentage", "seed", "epoch", "train_loss", "train_seconds",
         "valid_loss", "valid_accuracy", "valid_macro_f1"),
    )
    _write_csv(
        output_dir / "per_suit_combination.csv",
        suits,
        ("approach", "training_percentage", "suit_combination", "seeds", "accuracy_mean", "accuracy_std"),
    )
    (output_dir / "comparison.md").write_text(
        render_markdown(aggregates, suit_diagnostics, split=args.split,
                        warnings=collection.warnings, runs=collection.runs),
        encoding="utf-8",
    )
    report = {
        "split": args.split,
        "created_at": timestamp,
        "runs": rows,
        "aggregated": aggregates,
        "per_suit_combination": suits,
        "suit_diagnostics_A": suit_diagnostics,
        "warnings": collection.warnings,
    }
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        output_dir = run_comparison(args)
    except ComparisonError as exc:
        print(f"Comparison failed: {exc}", file=sys.stderr)
        return 1
    print(f"Comparison written to {output_dir}")
    print((output_dir / "comparison.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
