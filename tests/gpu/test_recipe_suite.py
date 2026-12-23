"""CPU-only coverage of the manual recipe driver and its failure cases."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import fuzz_wf
import recipe_inputs
import recipe_suite as recipes


class CatalogTests(unittest.TestCase):
    def test_inventory(self):
        plan = recipes.select()
        self.assertEqual(len(plan), 223)
        self.assertEqual({r.path for r in plan}, set(recipes.RECIPES.glob("*.txt")) |
                         set(recipes.RECIPES.glob("*.py")))
        self.assertEqual(recipes.Counter(r.kind for r in plan),
                         {"slim": 212, "python": 8, "python+slim": 2, "documentation": 1})
        order = [r.name for r in plan]
        for case, (parent, *files) in recipes.DEPENDENCIES.items():
            self.assertLess(order.index(parent), order.index(case))
            self.assertTrue(files)
        data = {f for paths in recipes.DATA.values() for f in paths}
        self.assertEqual(data, {f for files in recipe_inputs.ARCHIVES.values() for f in files})

    def test_select(self):
        self.assertEqual([r.name for r in recipes.select("18.8-III,14.3-II")],
                         ["14.3-I", "14.3-II", "18.8-I", "18.8-II", "18.8-III"])
        self.assertEqual([r.name for r in recipes.select("18.4-II")], ["18.4-II"])
        fast = recipes.select(fast=True)
        self.assertEqual(len(fast), 16)
        self.assertTrue(all(r.kind == "slim" for r in fast))
        self.assertFalse(set(recipes.FAST) & (recipes.DATA.keys() | recipes.GUI | recipes.DEPENDENCIES.keys()))
        standard = recipes.select(standard=True)
        self.assertEqual(len(standard), 123)
        self.assertTrue(set(fast).issubset(standard))
        self.assertTrue(all(r.kind == "slim" for r in standard))
        self.assertFalse(set(recipes.STANDARD) &
                         (recipes.DATA.keys() | recipes.GUI | recipes.DEPENDENCIES.keys() | {"14.7"}))
        with self.assertRaises(ValueError):
            recipes.select("18.9-I", fast=True)
        with self.assertRaises(ValueError):
            recipes.select("5.4")  # two parts, neither may be silently dropped
        with self.assertRaises(ValueError):
            recipes.select("")  # an empty list of quiet cases must not run the whole catalog

    def test_scratch_files_and_opt_in_checks(self):
        cases = recipes.catalog()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "work").mkdir()
            original = cases["9.2"].path.read_text()
            script, _ = recipes.prepare_slim(cases["9.2"], folder, False, False)
            self.assertNotIn("tempdir()", script.read_text())
            self.assertIn("tempdir()", original)
            self.assertEqual(cases["9.2"].path.read_text(), original)
            for case in recipes.GUI:
                script, edits = recipes.prepare_slim(cases[case], folder, False, False)
                self.assertEqual(script.read_bytes(), cases[case].path.read_bytes())
                script, edits = recipes.prepare_slim(cases[case], folder, True, False)
                self.assertIn("skip GUI drawing", edits)
                self.assertIn('if (!exists("slimgui")) return;', script.read_text())
            script, _ = recipes.prepare_slim(cases["18.1"], folder, False, True)
            self.assertIn("20000 late()", script.read_text())
            self.assertIn("5000 late()", cases["18.1"].path.read_text())
            for name in ("9.4", "14.14", "15.8"):
                script, _ = recipes.prepare_slim(cases[name], folder, True, False, state=True)
                self.assertEqual(script.read_text().count("community.tick < community.estimatedLastTick()"), 1)
                self.assertNotIn("recipeSnapshot", cases[name].path.read_text())
            self.assertIn("20000 late() { sim.simulationFinished(); }", script.read_text())

    def test_fixed_run_control_is_opt_in_and_species_specific(self):
        cases = recipes.catalog()
        with tempfile.TemporaryDirectory() as tmp:
            for name, count in (("4.1", 0), ("13.10", 1), ("15.8", 1), ("17.11", 1), ("20.6", 2)):
                recipe = cases[name]
                path, edits = recipes.prepare_slim(recipe, Path(tmp), False, False, fixed_runs=True)
                self.assertEqual("fixed mutation runs" in edits, count > 0)
                self.assertEqual(path.read_text().count("doMutationRunExperiments=F"), count)
                self.assertNotIn("doMutationRunExperiments", recipe.path.read_text())


@unittest.skipUnless(hasattr(os, "sched_getaffinity") and shutil.which("taskset"), "requires Linux")
class DriverTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name) / "path with spaces"
        self.base.mkdir()
        self.stock = self.base / "stock"
        self.gpu = self.base / "candidate"
        self.make_binary(self.stock, 'test -z "$SLIM_GPU" || exit 3')
        self.make_binary(self.gpu, 'test "$SLIM_GPU_LOOP" = 1 || exit 4\necho "TALLY 1 1 0 0 0 0 0" >&2')

    def make_binary(self, path, extra):
        path.write_text('#!/bin/sh\nprintf "seed %s\\n" "$2"\nprintf data > sample.txt\n' + extra + '\n')
        path.chmod(0o755)

    def launch(self, name, *options, only="4.1", expected=0):
        out = self.base / name
        with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, SLIM_GPU="inherited"):
            code = fuzz_wf.main([str(self.stock), str(self.gpu), str(out), "--suite", "recipes",
                                 "--only", only, *options])
        self.assertEqual(code, expected)
        with (out / "results.csv").open() as f:
            return list(csv.DictReader(f))

    def test_metrics_are_separate_and_cache_is_validated(self):
        row, = self.launch("a")
        self.assertEqual(row["result"], "byte_match")
        self.assertEqual(row["stderr_exact"], "False")
        self.assertEqual(row["markers"], "TALLY")
        self.assertGreater(float(row["speedup"]), 0)
        cached = self.base / "a"
        again, = self.launch("b", "--reuse-stock", str(cached))
        self.assertEqual(again["stock_s"], row["stock_s"])
        (cached / "runs/4.1/stock/work/sample.txt").write_text("different")
        bad, = self.launch("c", "--reuse-stock", str(cached), expected=1)
        self.assertEqual(bad["result"], "error")

    def test_cumulative_simplifications_and_startup_report(self):
        self.make_binary(self.gpu, 'echo "WF_SIMPLIFY 0 1" >&2\n'
                         'echo "WF_SIMPLIFY 1 2" >&2\n'
                         'echo "WF_LOOP 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0" >&2')
        row, = self.launch("counters")
        self.assertEqual(row["markers"], "WF_LOOP,WF_SIMPLIFY")
        self.assertEqual(row["gpu_simplifications"], "1")
        self.assertEqual(row["simplifications"], "2")
        self.assertNotIn("resident_steps", row)

    def test_each_observable_matters(self):
        for i, (script, failure) in enumerate((
                ('echo "GPU 1 tick 1 entries 0 runs 1"', "stdout"),
                ('echo "TALLY 1 2" >&2', "stderr"),
                ('echo "warning" >&2', "stderr"),
                ('printf "data\\n" > sample.txt', "Different file"),
                ('touch extra.txt', "Different output paths"),
                ('exit 2', "exit status"))):
            with self.subTest(script=script):
                self.make_binary(self.gpu, script)
                row, = self.launch(str(i), expected=1)
                self.assertEqual(row["result"], "mismatch")
                self.assertIn(failure, row["detail"])
                self.assertEqual(row["speedup"], "")

    def test_paired_metadata_is_required(self):
        self.launch("metadata")
        runs = self.base / "metadata/runs"
        source = json.loads((runs / "4.1/stock/run.json").read_text())
        target = runs / "4.1/gpu/run.json"
        original = json.loads(target.read_text())
        for field, value in (("arm", "stock"), ("binary_sha256", source["binary_sha256"]),
                             ("wrapper_sha256", "other"), ("command", []), ("command", ["candidate", "-s", "99"])):
            with self.subTest(field=field):
                target.write_text(json.dumps({**original, field: value}))
                with self.assertRaises(ValueError):
                    recipes.compare(recipes.catalog()["4.1"], runs)

    def test_python_reference_requires_matching_packages(self):
        (self.base / "config.json").write_text(json.dumps({"packages": {"numpy": "old"}}))
        error = io.StringIO()
        with patch.object(recipes.importlib.metadata, "version", return_value="new"), \
                contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.launch("metadata", "--reuse-stock", str(self.base), only="18.8-I")
        self.assertIn("Different Python packages", error.getvalue())

    def test_error_is_not_equivalence_or_speedup(self):
        self.make_binary(self.stock, "# reference\nexit 1")
        self.make_binary(self.gpu, "exit 1")
        first, second = self.launch("error", only="14.3-II", expected=1)
        self.assertEqual(first["result"], "same_error")
        self.assertFalse(first["speedup"])
        self.assertEqual(second["result"], "blocked")
        self.assertFalse(json.loads((self.base / "error/summary.json").read_text())["success"])

    def test_state_requires_observation(self):
        row, = self.launch("state", "--recipe-state", expected=1)
        self.assertEqual(row["result"], "incomplete")
        self.assertFalse(row["speedup"])

    def test_state_reports_draws_and_population_even_when_other_output_differs(self):
        for i, (text, last, population) in enumerate((("changed", 8, "ok"), ("same", 9, "ok"), ("same", 8, "bad"))):
            for path in (self.stock, self.gpu):
                output, draw, data = ("same", 8, "ok") if path == self.stock else (text, last, population)
                self.make_binary(path, f'echo "{output}RECIPE_END 31 1 2 3 4 5 6 7 {draw}"\n'
                                 f'printf {data} >final_sim.bin')
            row, = self.launch(f"probe{i}", "--recipe-state", expected=1)
            self.assertEqual(row["result"], "mismatch")
            self.assertEqual(row["stock_end_tick"], "31")
            self.assertEqual(row["gpu_end_tick"], "31")
            self.assertEqual(row["draws_exact"], str(last == 8))
            self.assertEqual(row["snapshots_exact"], str(population == "ok"))
            self.assertFalse(row["speedup"])

    def test_banner_only_matches_can_be_replayed_for_state(self):
        for path in (self.stock, self.gpu):
            path.write_text(f"#!/bin/sh\n# {path.name}\nprintf '// Starting run at tick <start>:\\n1 \\n\\n'\n")
        row, = self.launch("banner")
        self.assertEqual(row["quiet"], "True")
        stats = json.loads((self.base / "banner/summary.json").read_text())
        self.assertEqual(stats["quiet_cases"], ["4.1"])

    def test_timeout_does_not_pass(self):
        self.make_binary(self.gpu, "sleep 10")
        row, = self.launch("time", "--timeout", "1", expected=1)
        self.assertIn("timeout", row["detail"])
        self.assertFalse(row["speedup"])

    def test_corresponding_inputs(self):
        for path in (self.stock, self.gpu):
            self.make_binary(path, f'# {path.name}\nif grep -q outputMSSample ../recipe.slim; then\n'
                             '  echo example > ms.txt\nelse\n  cat ms.txt\nfi')
        first, second = self.launch("deps", only="14.3-II")
        self.assertIn("ms.txt", first["output_files"])
        self.assertNotIn("ms.txt", second["output_files"])
        for arm in ("stock", "gpu"):
            self.assertEqual((self.base / "deps/runs/14.3-II" / arm / "stdout").read_text(),
                             "seed 41\nexample\n")


@unittest.skipIf(fuzz_wf.tskit is None, "requires tskit")
class TreeTests(unittest.TestCase):
    def test_trees(self):
        def tree(path, change=False):
            tc = fuzz_wf.tskit.TableCollection(10)
            tc.nodes.add_row(flags=1, time=int(change))
            tc.provenances.add_row(record=json.dumps({"software": {"name": "SLiM"},
                                                     "resources": {"run": str(path)}}))
            tc.tree_sequence().dump(path)

        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.trees"
            b = Path(tmp) / "b.trees"
            tree(a)
            tree(b)
            files = ({"result.trees": a}, {"result.trees": b})
            self.assertEqual(recipes.compare_files(*files), (False, ["result.trees"], ""))
            tree(b, change=True)
            self.assertIn("Different file", recipes.compare_files(*files)[2])
            a.write_bytes(b"plain text checkpoint")
            b.write_bytes(b"different text")
            self.assertIn("Different file", recipes.compare_files(*files)[2])

    def test_changed_edge_index_fails_even_for_identical_rows(self):
        tskit = fuzz_wf.tskit
        tc = tskit.TableCollection(4)
        tc.nodes.add_row(flags=1)
        tc.nodes.add_row(flags=1)
        tc.nodes.add_row(time=1)
        for child in (0, 1):
            tc.edges.add_row(0, 4, 2, child)
        tc.build_index()
        index = tc.indexes
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.trees", Path(tmp) / "b.trees"
            tc.dump(a)
            for order in ("edge_insertion_order", "edge_removal_order"):
                columns = index.asdict()
                columns[order] = columns[order][::-1]
                tc.indexes = tskit.TableCollectionIndexes(**columns)
                tc.dump(b)
                self.assertFalse(recipes.equivalent_trees(a, b))

    def test_reference_metadata_and_corrupt_files(self):
        tc = fuzz_wf.tskit.TableCollection(4)
        tc.nodes.add_row(flags=1, time=0)
        tc.reference_sequence.data = "ACGT"
        tc.metadata = b"original"
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.trees"
            b = Path(tmp) / "b.trees"
            tc.tree_sequence().dump(a)
            tc.reference_sequence.data = "ACGA"
            tc.tree_sequence().dump(b)
            self.assertFalse(recipes.equivalent_trees(a, b))
            tc.reference_sequence.data = "ACGT"
            tc.metadata = b"different"
            tc.tree_sequence().dump(b)
            self.assertFalse(recipes.equivalent_trees(a, b))
            b.write_bytes(recipes.KASTORE)
            with self.assertRaises(ValueError):
                recipes.equivalent_trees(a, b)


if __name__ == "__main__":
    unittest.main()
