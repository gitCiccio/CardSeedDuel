"""Tests of the A vs B comparison script on synthetic summary.json files."""

import csv
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compare_results.py"
_spec = importlib.util.spec_from_file_location("compare_results", SCRIPT)
compare_results = importlib.util.module_from_spec(_spec)
sys.modules["compare_results"] = compare_results
_spec.loader.exec_module(compare_results)

COMBOS = [f"{a}_vs_{b}" for a in ("hearts", "spades", "clubs") for b in ("hearts", "spades", "clubs")]


def _evaluation(accuracy, macro_f1, ms_per_pair=2.0, loss=0.5):
    return {
        "loss": loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_precision": macro_f1,
        "macro_recall": macro_f1,
        "sample_count": 3000,
        "elapsed_seconds": ms_per_pair * 3,
        "ms_per_pair": ms_per_pair,
        "per_suit_combination": {
            name: {"correct": 300, "support": 333, "accuracy": accuracy} for name in COMBOS
        },
    }


def _report(approach, percentage, seed, accuracy, f1, *, train_seconds=10.0, sample_count=True,
            test=True, device="cpu", epochs=2, run_id=None):
    pairs = {20: 6000, 50: 15000, 100: 30000}[percentage]
    history = []
    for epoch in range(1, epochs + 1):
        train = {"loss": 1.0 / epoch, "elapsed_seconds": train_seconds / epochs}
        if sample_count:
            train["sample_count"] = pairs
        history.append({"epoch": epoch, "train": train, "valid": _evaluation(accuracy, f1, loss=0.6 / epoch)})
    report = {
        "approach": approach,
        "run_id": run_id or f"20261201T00000{seed}Z_p{percentage}_{seed:08d}",
        "training_percentage": percentage,
        "image_size": [64, 64],
        "batch_size": 64,
        "lr": 0.001,
        "seed": seed,
        "epochs": epochs,
        "epochs_completed": epochs,
        "hardware": {"device": device, "processor": "x86", "cpu_count": 8, "platform": "Linux"},
        "cache_seconds": 1.0,
        "best_epoch": epochs,
        "best_valid_macro_f1": f1,
        "best_valid_accuracy": accuracy,
        "best_valid_per_suit_combination": _evaluation(accuracy, f1)["per_suit_combination"],
        "total_training_seconds": train_seconds,
        "trainable_parameters": 1000 if approach.startswith("A") else 5000,
        "history": history,
        "test_evaluated": test,
        "test": _evaluation(accuracy, f1, ms_per_pair=4.0 if approach.startswith("A") else 1.0) if test else None,
    }
    if approach.startswith("A"):
        report["valid_suit_diagnostics"] = {"accuracy": 0.02, "accuracy_up_to_rotation": 0.93}
        report["test_suit_diagnostics"] = {"accuracy": 0.03, "accuracy_up_to_rotation": 0.94} if test else None
    return report


class CompareResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a_root = self.root / "deepproblog"
        self.b_root = self.root / "baseline"
        self.out = self.root / "comparison"

    def write(self, path, report):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")

    def write_grid(self, **kwargs):
        for pct in (20, 50):
            for seed in (0, 1, 2):
                self.write(self.a_root / f"a_p{pct}_s{seed}" / "summary.json",
                           _report("A_deepproblog", pct, seed, 0.80 + seed / 100, 0.78 + seed / 100,
                                   train_seconds=100.0, **kwargs))
            # Baseline multi-seed layout: aggregated summary + seed_<N>/summary.json.
            run = self.b_root / f"b_p{pct}"
            self.write(run / "summary.json", {"approach": "B_neural_baseline", "seeds": [0, 1, 2], "summary": {}})
            for seed in (0, 1, 2):
                self.write(run / f"seed_{seed}" / "summary.json",
                           _report("B_neural_baseline", pct, seed, 0.70, 0.60, train_seconds=20.0, **kwargs))

    def run_script(self, *extra):
        return compare_results.main([
            "--deepproblog-root", str(self.a_root),
            "--baseline-root", str(self.b_root),
            "--output-root", str(self.out),
            *extra,
        ])

    def output_dir(self):
        dirs = list(self.out.iterdir())
        self.assertEqual(len(dirs), 1)
        return dirs[0]

    def test_full_grid_aggregates_over_seeds_and_ignores_baseline_aggregate(self):
        self.write_grid()
        self.assertEqual(self.run_script(), 0)
        out = self.output_dir()
        for name in ("runs.csv", "aggregated.csv", "comparison.md", "learning_curves.csv",
                     "per_suit_combination.csv", "comparison.json"):
            self.assertTrue((out / name).exists(), name)

        with (out / "runs.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12)  # 2 approaches x 2 percentages x 3 seeds
        # No absolute local paths in the outputs: they are meant to be versioned.
        for row in rows:
            self.assertFalse(Path(row["summary_path"]).is_absolute(), row["summary_path"])
            self.assertTrue(row["summary_path"].startswith(("deepproblog/", "baseline/")), row["summary_path"])
        self.assertNotIn(str(self.root), (out / "comparison.json").read_text(encoding="utf-8"))

        report = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
        cell = next(a for a in report["aggregated"]
                    if a["approach"] == "A_deepproblog" and a["training_percentage"] == 20)
        self.assertEqual(cell["seeds"], [0, 1, 2])
        self.assertAlmostEqual(cell["metrics"]["macro_f1"]["mean"], 0.79)
        self.assertAlmostEqual(cell["metrics"]["macro_f1"]["min"], 0.78)
        # Sample std (n-1) of 0.78, 0.79, 0.80 is 0.01 (population std would be ~0.0082).
        self.assertAlmostEqual(cell["metrics"]["macro_f1"]["std"], 0.01)
        # 100 s over 2 epochs x 6000 pairs -> 100000 ms / 12000 pairs.
        self.assertAlmostEqual(cell["metrics"]["train_ms_per_pair"]["mean"], 100000 / 12000)
        self.assertEqual(cell["metrics"]["eval_ms_per_pair"]["mean"], 4.0)
        self.assertEqual(report["warnings"], [])

        markdown = (out / "comparison.md").read_text(encoding="utf-8")
        self.assertIn("| 20% | +0.1100 | +0.1900 | 5.00× | 4.00× |", markdown)
        self.assertIn("Diagnostica dei semi", markdown)

    def test_missing_test_evaluation_fails_unless_valid_split(self):
        self.write_grid(test=False)
        self.assertEqual(self.run_script(), 1)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.run_script("--split", "valid"), 0)
        report = json.loads((self.output_dir() / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(report["split"], "valid")
        self.assertEqual(len(report["runs"]), 12)

    def test_old_runs_without_sample_count_use_subset_size(self):
        self.write_grid(sample_count=False)
        self.assertEqual(self.run_script(), 0)
        report = json.loads((self.output_dir() / "comparison.json").read_text(encoding="utf-8"))
        row = next(r for r in report["runs"] if r["approach"] == "A_deepproblog" and r["training_percentage"] == 50)
        self.assertAlmostEqual(row["train_ms_per_pair"], 100000 / 30000)

    def test_duplicate_runs_error_by_default_and_latest_on_request(self):
        self.write_grid()
        self.write(self.a_root / "newer" / "summary.json",
                   _report("A_deepproblog", 20, 0, 0.99, 0.99, run_id="20261231T000000Z_p20_ffffffff"))
        self.assertEqual(self.run_script(), 1)
        self.assertEqual(self.run_script("--on-duplicate", "latest"), 0)
        report = json.loads((self.output_dir() / "comparison.json").read_text(encoding="utf-8"))
        row = next(r for r in report["runs"]
                   if r["approach"] == "A_deepproblog" and r["training_percentage"] == 20 and r["seed"] == 0)
        self.assertEqual(row["macro_f1"], 0.99)
        self.assertTrue(any("Several runs" in w for w in report["warnings"]))

    def test_config_and_device_mismatch_are_reported(self):
        self.write_grid()
        self.write(self.b_root / "b_p20" / "seed_0" / "summary.json",
                   _report("B_neural_baseline", 20, 0, 0.7, 0.6, device="cuda", epochs=3))
        self.assertEqual(self.run_script(), 0)
        warnings = json.loads((self.output_dir() / "comparison.json").read_text(encoding="utf-8"))["warnings"]
        self.assertTrue(any("'epochs' differs" in w for w in warnings))
        self.assertTrue(any("different devices" in w for w in warnings))

    def test_filters_and_missing_seed_warning(self):
        self.write_grid()
        (self.a_root / "a_p50_s2" / "summary.json").unlink()
        self.assertEqual(self.run_script("--percentages", "50"), 0)
        report = json.loads((self.output_dir() / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual({r["training_percentage"] for r in report["runs"]}, {50})
        self.assertTrue(any("has seeds [0, 1], expected [0, 1, 2]" in w for w in report["warnings"]))

    def test_no_runs_fails(self):
        self.assertEqual(self.run_script(), 1)


if __name__ == "__main__":
    unittest.main()
