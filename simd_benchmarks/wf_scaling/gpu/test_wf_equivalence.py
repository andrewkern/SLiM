"""Tests of the WF comparison harness. No CUDA device or stock archive needed."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import fuzz_wf as runner
import stock_cache
from wf_suites import HISTORIES, SIZES, randomized, suite


RESULTS = Path(__file__).resolve().parents[1] / "results/gpu_wf_fuzz"
# The digest identifies the reference executable used to produce the checked-in
# case keys. Running the harness itself accepts any compatible serial build.
REFERENCE = "a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f"


def reference_key(trial, record):
    return stock_cache.archive_key(dict(binary=REFERENCE, arguments=trial.arguments(record),
                                        script=trial.stock_script, rep=None, trees=record))


class Plans(unittest.TestCase):
    def test_published_matrix(self):
        expected = set()
        for name in ("cases", "long", "short"):
            with (RESULTS / f"{name}.csv").open() as source:
                expected.update(row["stock_archive_key"] for row in csv.DictReader(source))
        trials = list(suite("full"))
        self.assertEqual({t.n for t in trials}, set(SIZES))
        self.assertEqual(len({t.name for t in trials}), len(trials))
        keys = [reference_key(t, rec) for t in trials for rec in t.recordings]
        self.assertEqual(len(keys), 1514)
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(set(keys), expected)
        self.assertEqual(sum(len(t.modes("both")) * 2 for t in trials if not t.padded), 2830)
        self.assertEqual(sum(len(t.modes("both")) * 2 for t in trials if t.padded), 80)

    def test_fast_is_diverse_and_replayable(self):
        fast = list(suite("fast"))
        self.assertEqual({t.n for t in fast}, {1000})
        self.assertEqual({t.case.family for t in fast}, {
            "selection", "hotspots", "stacks", "crossovers", "fixation", "scaling",
            "maps", "resize", "remember", *HISTORIES})
        self.assertEqual(len(fast), 12)
        self.assertEqual(sum(sum(t.recordings) for t in fast), 6)
        with (RESULTS / "fast.csv").open() as source:
            saved = [(row["case_id"], row["family"], int(row["seed"]), int(row["record"]))
                     for row in csv.DictReader(source)]
        self.assertEqual([(t.name, t.case.family, t.case.seed, int(t.recordings[0])) for t in fast], saved)
        full = {t.name: t for t in suite("full")}
        for t in fast:
            self.assertEqual(t.case, full[t.name].case)
            self.assertEqual(len(t.recordings), 1)
            self.assertEqual(t.records("both"), (False, True))
            self.assertLessEqual(t.case.ticks, 140)
        self.assertEqual(len(list(suite("standard"))), 22)
        self.assertEqual(len(list(suite("smoke"))), 4)

    def test_cli_plans(self):
        def preview(*args):
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(runner.main([*args, "--list"]), 0)
            return text.getvalue()

        self.assertEqual(preview("--fast"), preview("--suite", "fast"))
        with contextlib.redirect_stdout(io.StringIO()) as sizes:
            self.assertEqual(runner.main(["--suite", "full", "--list-sizes"]), 0)
        self.assertEqual(list(map(int, sizes.getvalue().split())), list(SIZES))
        self.assertIn("'same_settings': 12", preview("--fast"))
        self.assertIn("'recorded_comparisons': 6", preview("--fast"))
        self.assertIn("resident-n1000-s7301-i15-t101 selection off fast", preview("--fast"))
        self.assertIn("split-n1000-s7301-i13-t140 split on fast", preview("--fast"))
        self.assertIn("'same_settings': 24", preview("--fast", "--record", "both"))
        self.assertIn("'same_settings': 32", preview("--mode", "fast"))
        self.assertIn("'same_settings': 1", preview("--fast", "--only", next(suite("fast")).name))
        with contextlib.redirect_stderr(io.StringIO()):
            for options in (("--suite", "full", "--cases", "2"), ("--fast", "--population", "10"),
                            ("--fast", "--only", "unknown"), ("--fast", "--suite", "standard")):
                with self.assertRaises(SystemExit) as error:
                    preview(*options)
                self.assertEqual(error.exception.code, 2)


class Comparison(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trial = randomized("resident", 1000, 7301, 5)

    def result(self, change, record):
        args = SimpleNamespace(out=self.root / change, mode="fast")

        def simulate(args, gpu, trial, record, mode, path):
            path.mkdir()
            code = 0
            output = "1.25\n0.2 0.3\nCOMPLETE\n"
            stderr = "WF_LOOP 9 1 9 1 9 0 0 1 2 0 1 0 0 5 2\n"
            target = mode == ("stock" if change.startswith("stock_") else "fast")
            if target:
                if change == "fitness":
                    output = output.replace("1.25", "1.26")
                if change == "rng":
                    output = output.replace("0.3", "0.4")
                if change.endswith("incomplete"):
                    output = output.replace("COMPLETE", "")
                if change.endswith("abort"):
                    code = -6
                if change.endswith("timeout"):
                    code = None
                if change == "missing_report":
                    stderr = ""
                if change == "no_loop":
                    stderr = stderr.replace("WF_LOOP 9", "WF_LOOP 0")
            if record:
                dest = path / "final.trees"
                if target and change.endswith("broken_tree"):
                    dest.write_bytes(b"invalid")
                elif not (target and change.endswith("missing_tree")):
                    tables = runner.tskit.TableCollection(8)
                    tables.nodes.add_row(flags=3 if target and change == "tree" else 1, time=0)
                    tables.provenances.add_row(record=mode)
                    tables.tree_sequence().dump(dest)
            return subprocess.CompletedProcess([], code, output, stderr)

        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "invoke", simulate), \
                contextlib.redirect_stdout(io.StringIO()):
            row, = runner.compare(args, None, self.trial, record, Path(tmp))
        if row["result"] != "ok":
            folder, = (args.out / "failures").iterdir()
            info = json.loads((folder / "failure.json").read_text())
            self.assertEqual(info["arguments"], self.trial.arguments(record))
            self.assertEqual((folder / "model.slim").read_text(), self.trial.case.script)
            self.assertTrue((folder / "stock.stdout").is_file())
        return row["result"]

    def test_output_and_execution_failures(self):
        for change, result in (("original", "ok"), ("fitness", "stdout"), ("rng", "stdout"),
                               ("no_loop", "coverage"), ("missing_report", "missing_report"),
                               ("abort", "gpu_signal_6"), ("stock_abort", "stock_signal_6"),
                               ("timeout", "gpu_timeout"), ("stock_timeout", "stock_timeout"),
                               ("incomplete", "gpu_incomplete"), ("stock_incomplete", "stock_incomplete")):
            with self.subTest(change=change):
                self.assertEqual(self.result(change, False), result)

    @unittest.skipUnless(runner.tskit, "requires Python tskit")
    def test_only_provenance_is_ignored(self):
        for change, result in (("provenance", "ok"), ("tree", "trees"),
                               ("missing_tree", "invalid_trees"), ("broken_tree", "invalid_trees"),
                               ("stock_missing_tree", "stock_invalid_trees"),
                               ("stock_broken_tree", "stock_invalid_trees")):
            with self.subTest(change=change):
                self.assertEqual(self.result(change, True), result)

    def test_unexpected_fallback_and_incomplete_audits(self):
        for history in ("two", "mixed"):
            trial = randomized(history, 1000, 7301, 0)
            bad = dict(steps=0, verified=0, ordinary_gpu_fitness=0)
            self.assertTrue(runner.coverage(trial, "audit", False, bad, ""))
        split = randomized("split", 1000, 7301, 0)
        counts = dict(steps=75, entries=2, verified=75, ordinary_gpu_fitness=127)
        report = "WF_LOOP 22 1\n" * 4 + "WF_LOOP 75 2\n"
        self.assertFalse(runner.coverage(split, "audit", False, counts, report))
        self.assertTrue(runner.coverage(split, "audit", False, counts, report.replace("22", "23")))
        counts["verified"] = 74
        self.assertTrue(runner.coverage(split, "audit", False, counts, report))


class Archive(unittest.TestCase):
    def test_missing_reference_stops_and_names_the_case(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "run") as execute, \
                patch.object(runner.os, "sched_getaffinity", return_value={0}, create=True), \
                patch.object(runner.shutil, "which", return_value="taskset"), \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            stock, gpu, out = (root / name for name in ("stock", "gpu", "out"))
            for exe in (stock, gpu):
                exe.write_text(exe.name)
                exe.chmod(0o755)
            status = runner.main([str(stock), str(gpu), str(out), "--fast", "--record", "off",
                                  "--reuse-stock", str(root / "empty")])
            self.assertEqual(status, 1)
            execute.assert_not_called()
            summary = json.loads((out / "summary.json").read_text())
            self.assertFalse(summary["success"])
            self.assertEqual(summary["results"], {"stock_error": 1})
            failure, = (out / "failures").glob("*/failure.json")
            info = json.loads(failure.read_text())
            self.assertEqual(info["case_id"], next(suite("fast")).name)
            self.assertIn("result.json", info["detail"])

    def test_incomplete_stock_is_never_saved(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "run") as execute:
            root = Path(tmp)
            exe = root / "stock"
            exe.write_bytes(b"stock build")
            args = SimpleNamespace(save_stock=None, reuse_stock=None, stock_cache=root / "archive")
            cmd = ["taskset", "-c", "0", exe, "-s", "41"]
            execute.return_value = subprocess.CompletedProcess(cmd, 0, "partial", "")
            stock_cache.run(args, cmd, "model", {}, stock=True, complete=lambda run: False)
            stock_cache.run(args, cmd, "model", {}, stock=True, trees=True, cwd=root)
            self.assertFalse(args.stock_cache.exists())

    def test_reuse_identity_and_damage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "run") as execute, \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            exe = root / "stock"
            exe.write_bytes(b"stock build")
            args = SimpleNamespace(save_stock=None, reuse_stock=None, stock_cache=root / "archive")
            cmd = ["taskset", "-c", "0", exe, "-s", "41"]
            tree = root / "final.trees"
            tree.write_bytes(b"tree")
            execute.return_value = subprocess.CompletedProcess(cmd, 0, "expected", "")
            stock_cache.run(args, cmd, "model", {}, stock=True, trees=True, cwd=root)
            tree.unlink()
            result, _ = stock_cache.run(args, cmd, "model", {}, stock=True, trees=True, cwd=root)
            self.assertEqual(result.stdout, "expected")
            self.assertEqual(tree.read_bytes(), b"tree")
            self.assertEqual(execute.call_count, 1)
            args.reuse_stock, args.stock_cache = args.stock_cache, None
            with self.assertRaises(FileNotFoundError):
                stock_cache.run(args, cmd, "changed", {}, stock=True, trees=True, cwd=root)
            archive, = args.reuse_stock.iterdir()
            (archive / "final.trees").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Damaged tree"):
                stock_cache.run(args, cmd, "model", {}, stock=True, trees=True, cwd=root)
            saved = archive / "result.json"
            saved.write_text(saved.read_text().replace("expected", "wrong"))
            with self.assertRaisesRegex(ValueError, "Damaged stock"):
                stock_cache.run(args, cmd, "model", {}, stock=True, trees=True, cwd=root)
            self.assertEqual(execute.call_count, 1)


if __name__ == "__main__":
    unittest.main()
