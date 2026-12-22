"""Check the nonWF benchmark and both plotted series without a GPU."""
import csv
from pathlib import Path
from statistics import mean
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")

import spatial_benchmark as bench
import wf_stock_speedup_plot as chart


class SpatialScaling(unittest.TestCase):
    def test_constant_model_across_sizes(self):
        script = bench.MODEL.read_text()
        for n in (100, 1000, 10000, 100000):
            trial = bench.trial_for_size(script, n, 42, 140)
            self.assertTrue(trial.is_nonwf)
            self.assertEqual(trial.stock_script, trial.case.script)
            self.assertEqual(trial.arguments(True),
                             ["-s", "42", "-d", f"N={n}", "-d", "RECORD=T", "-d", "FINAL_TICK=140"])

    def test_pair_order_and_validation(self):
        trial = bench.trial_for_size(bench.MODEL.read_text(), 100, 41, 140)
        args = SimpleNamespace(cpu=20, reuse_stock=None, diagnostics=False, gpu=Path("slim_gpu"))
        stock = SimpleNamespace(stdout="same")
        gpu = SimpleNamespace(stdout="same", stderr="GPU 1 tick 1 entries 50")
        runs = {"stock": stock, "gpu": gpu}

        def run(args, trial, record, rep, build, directory):
            return runs[build], {f"{build}_s": "0.1"}

        with patch.object(bench, "run", side_effect=run) as start, \
                patch.object(bench.fuzz_wf, "observations", return_value={"matching_size_ticks": 1}):
            for rep in (1, 2):
                bench.pair(args, trial, False, rep, Path("."))
            self.assertEqual([call.args[4] for call in start.call_args_list], ["stock", "gpu", "gpu", "stock"])
            args.diagnostics = True
            with self.assertRaisesRegex(ValueError, "all 140 ticks"):
                bench.pair(args, trial, False, 1, Path("."))
            stock.stdout = gpu.stdout = "".join(f"CANDIDATES {t} {t+99}\n" for t in range(1, 141))
            gpu.stderr += "".join(f"\nFITNESS_BATCH {t} {t+99} 100" for t in range(1, 141))
            report = bench.pair(args, trial, False, 1, Path("."))
            self.assertEqual(tuple(report), bench.DIAGNOSTIC_FIELDS)
            self.assertNotIn("gpu_s", report)
            self.assertEqual(report["ordinary_gpu_fitness"], 140)
            self.assertEqual(report["partial_batches"], 139)
            self.assertEqual(report["max_candidates"], 239)
            self.assertEqual(report["max_active"], 100)
            gpu.stderr = gpu.stderr.replace("BATCH 2 101 100", "BATCH 2 101 111")
            with self.assertRaisesRegex(ValueError, "111 of 101"):
                bench.pair(args, trial, False, 1, Path("."))
            gpu.stderr = ""
            with self.assertRaisesRegex(ValueError, "initial CUDA"):
                bench.pair(args, trial, False, 1, Path("."))
            gpu.stdout = "different"
            with self.assertRaisesRegex(ValueError, "line 1"):
                bench.pair(args, trial, False, 1, Path("."))

    def test_repetition_and_seed_weighting(self):
        # Two GPU runs for the first seed must still carry half the weight.
        rows = [dict(seed="41", stock_s="1", gpu_s="1"),
                dict(seed="41", stock_s="3", gpu_s="2"),
                dict(seed="42", stock_s="6", gpu_s="5")]
        timing = chart.summarize(rows)
        self.assertAlmostEqual(timing.ratio, mean([2, 6]) / mean([1.5, 5]))
        self.assertEqual(timing.pairs, (1, 1.5, 1.2))
        for row in rows:
            row["stock_archive_s"] = row.pop("stock_s")
        with self.assertRaises(ValueError):
            chart.summarize(rows)
        rows[1]["stock_archive_s"] = "1"
        self.assertAlmostEqual(chart.summarize(rows).ratio, mean([1, 6]) / mean([1.5, 5]))
        self.assertFalse(chart.summarize(rows).pairs)
        with self.assertRaises(ValueError):
            chart.summarize(rows[:2])
        for invalid in ("0", "-3", "nan", "inf"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                chart.summarize([dict(rows[0], gpu_s=invalid), rows[2]])

    def test_reject_mixed_or_incomplete_inputs(self):
        wf = chart.WF / "timings.csv"
        spatial = chart.SPATIAL / "timings.csv"
        with self.assertRaisesRegex(ValueError, "timing columns"):
            chart.measurements(wf, spatial=True)
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            chart.measurements(chart.SPATIAL / "coverage.csv", spatial=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            chart.measurements(spatial, spatial, spatial=True)
        lines = spatial.read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incomplete.csv"
            for sample in (lines[:3], [*lines[:-1], lines[-1].replace(",140,", ",150,", 1)]):
                path.write_text("\n".join(sample))
                with self.assertRaisesRegex(ValueError, "one duration and all sizes"):
                    chart.measurements(path, spatial=True)

    def test_figure_against_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            chart.plot(Path(tmp))
            root = ElementTree.parse(Path(tmp) / "slim_gpu_speedup.svg")
        points = {g.attrib["id"]: g.findtext("{*}title")
                  for g in root.findall(".//{*}g") if g.get("id", "").startswith("speedup-")}
        self.assertEqual(len(points), 16)
        for panel, folder, stock_field in (("wf", chart.WF, "stock_archive_s"),
                                           ("spatial", chart.SPATIAL, "stock_s")):
            with (folder / "timings.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for n in (100, 1000, 10000, 100000):
                for flag, name in enumerate(("off", "on")):
                    group = [r for r in rows if int(r["N"]) == n and int(r["record"]) == flag]
                    # The published matrix is balanced. Pooling it provides an
                    # independent cross-check on the per-seed implementation.
                    self.assertEqual(sum(r["seed"] == "41" for r in group) * 2, len(group))
                    self.assertEqual({r["seed"] for r in group}, {"41", "42"})
                    ratio = sum(float(r[stock_field]) for r in group) / sum(float(r["gpu_s"]) for r in group)
                    label = points[f"speedup-{panel}-{n}-{flag}"]
                    self.assertIn(f"Tree recording {name}", label)
                    self.assertIn(f"{ratio:.2f}×", label)
                    if panel == "spatial":
                        self.assertEqual(len(group), 8)
                        paired = [float(r["stock_s"]) / float(r["gpu_s"]) for r in group]
                        self.assertIn(f"{min(paired):.3f}–{max(paired):.3f}×", label)
                    else:
                        self.assertNotIn("Range", label)


if __name__ == "__main__":
    unittest.main()
