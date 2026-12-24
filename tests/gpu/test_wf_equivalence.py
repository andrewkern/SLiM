"""Tests of the WF comparison harness. No CUDA device or stock archive needed."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))

import fuzz_wf as runner
import stock_cache
import wf_loop
from wf_suites import HISTORIES, SIZES, randomized, suite


RESULTS = Path(__file__).resolve().parents[2] / "benchmarks/gpu/results/gpu_wf_fuzz"
# The digest identifies the reference executable used to produce the checked-in
# case keys. Running the harness itself accepts any compatible serial build.
REFERENCE = "a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f"


def reference_key(trial, record):
    return stock_cache.archive_key(dict(binary=REFERENCE, arguments=trial.arguments(record),
                                        script=trial.stock_script, rep=None, trees=record))


class Plans(unittest.TestCase):
    def test_timing_is_opt_in(self):
        with patch.dict(os.environ, {"SLIM_GPU_TREE_TIMING": "1", "SLIM_GPU_VERIFY": "1"}):
            plain = wf_loop.environment()
            self.assertNotIn("SLIM_GPU_TREE_TIMING", plain)
            self.assertNotIn("SLIM_GPU_VERIFY", plain)
            self.assertEqual(wf_loop.environment(tree_timing=True), dict(plain, SLIM_GPU_TREE_TIMING="1"))
            self.assertEqual(plain["SLIM_GPU_SPATIAL"], "1")

    def test_published_matrix(self):
        expected = set()
        for name in ("cases", "long", "short", "demes"):
            with (RESULTS / f"{name}.csv").open() as source:
                expected.update(row["stock_archive_key"] for row in csv.DictReader(source))
        trials = list(suite("full"))
        self.assertEqual({t.n for t in trials}, set(SIZES))
        self.assertEqual(len({t.name for t in trials}), len(trials))
        keys = [reference_key(t, rec) for t in trials for rec in t.recordings]
        self.assertEqual(len(keys), 1532)
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(set(keys), expected)
        self.assertEqual(sum(len(t.modes("both")) * 2 for t in trials if not t.padded), 2866)
        self.assertEqual(sum(len(t.modes("both")) * 2 for t in trials if t.padded), 80)

    def test_runtime_suite_checks_every_cohort(self):
        trials = list(suite("runtime"))
        self.assertEqual({t.scenario for t in trials},
                         {"runtime", "fluctuating", "mixed", "four", "invalidate", "spatial"})
        self.assertGreater(len({t.n for t in trials}), 1)
        for trial in (t for t in trials if t.scenario == "runtime"):
            sizes = runner.RESIZE_PATHS[trial.index]
            period = runner.RESIZE_PERIOD
            self.assertEqual(trial.n, sizes[0])
            self.assertEqual(trial.n, sizes[-1])
            self.assertEqual(trial.case.script.count("setSubpopulationSize("), len(sizes)-1)
            stdout = "".join(f"COHORT {(i+1)*period+1} {n}\n" for i, n in enumerate(sizes))
            trace = "".join(f"FITNESS_BATCH {i*period+1} {n} {n}\nWF_COHORT {i*period+2} {n}\n"
                            for i, n in enumerate(sizes))
            runner.observations(trial, stdout)
            with self.assertRaisesRegex(ValueError, "Expected cohorts"):
                runner.observations(trial, stdout.split("\n", 1)[1])
            steps = trial.case.ticks - len(sizes)
            result = dict(steps=steps, verified=steps)
            self.assertFalse(runner.coverage(trial, "audit", False, result, trace))
            no_seed = trace.split("\n", 1)[1]
            self.assertTrue(runner.coverage(trial, "audit", False, result, no_seed))
            wrong = trace.replace(f"WF_COHORT 2 {trial.n}", "WF_COHORT 2 17")
            self.assertTrue(runner.coverage(trial, "audit", False, result, wrong))
            self.assertTrue(runner.coverage(trial, "audit", False, dict(steps=1, verified=1), trace))

    def test_separate_sexes(self):
        trials = list(suite("sex"))
        self.assertEqual(len({t.name for t in trials}), len(trials))
        self.assertTrue(all("initializeSex();" in t.case.script for t in trials))
        self.assertEqual({t.sex_path for t in trials if not t.is_nonwf},
                         {"weighted", "uniform", "adaptive", "resume", "fallback", "observed",
                          "demes", "growth", "isolated", "isolated_growth", "deme_resume",
                          "selected_demes", "selected_split", "selected_growth"})
        self.assertEqual({t.sex_path for t in trials if t.is_nonwf},
                         {"sparse", "dense", "ordered", "fallback"})
        self.assertTrue(all(t.records(None) == (False, True) for t in trials))
        self.assertTrue(all(t.modes("both") == ("fast", "audit") for t in trials))
        families = {t.case.family: t.case for t in trials}
        self.assertEqual(runner.intermediate_trees(families["deme_neutral_chr21"]), ("middle.trees",))
        self.assertEqual(families["deme_neutral_odd_split"].seed, 81424)
        self.assertIn("46709982", families["deme_selected_chr21"].script)
        self.assertIn("deme_selected_fixations", families)
        self.assertIn("deme_selected_long_runs", families)
        self.assertIn("deme_selected_first_neutral", families)
        self.assertIn("deme_selected_sparse_steps", families)
        self.assertIn("46709982", families["deme_neutral_deep"].script)
        growth = families["deme_selected_queued_growth"]
        self.assertIn("Interval=256", growth.script)
        self.assertIn("setSubpopulationSize(community.tick + 101)", growth.script)
        export = next(t for t in trials if t.case.family == "deme_selected_export")
        reader = next(t for t in trials if t.case.family == "deme_selected_export_read")
        self.assertIn("size(sim.mutations)", reader.case.script)
        steps = export.case.ticks - 1
        done = steps + 96
        probe = dict(steps=steps, verified=0)
        trace = (f"WF_RESTORE {steps + 1} {steps} 105 0\nWF_LOOP {steps} 1\n"
                 f"WF_SEX {done} 0\nWF_DEMES {done} 0 {done} 40000\n")
        exported = trace + f"WF_SAMPLE_EXPORT {done + 2}\n"
        self.assertTrue(runner.coverage(export, "fast", True, probe, exported))
        traced = exported + "WF_FINAL_WEIGHTS 205\n"
        self.assertFalse(runner.coverage(export, "fast", True, probe, traced))
        self.assertTrue(runner.coverage(export, "fast", True, probe, trace))
        self.assertTrue(runner.coverage(reader, "fast", True, probe, traced))
        self.assertFalse(runner.coverage(reader, "fast", True, probe, trace))
        prefix = families["deme_neutral_split_prefix"]
        self.assertEqual(runner.intermediate_trees(prefix), ("middle.trees",))
        self.assertIn('treeSeqOutput("middle.trees", simplify=F)', prefix.script)
        t = next(t for t in trials if t.sex_path == "uniform")
        trace = f"WF_RESTORE {t.case.ticks+1} {t.case.ticks} 63 1\nWF_SEX 0 {t.case.ticks+1}\n"
        result = dict(steps=t.case.ticks, verified=t.case.ticks)
        self.assertFalse(runner.coverage(t, "audit", False, result, trace))
        self.assertTrue(runner.coverage(t, "audit", False, result, trace.replace("63 1", "63 0")))
        self.assertTrue(runner.coverage(t, "audit", False, result, trace.replace("WF_SEX 0", "WF_SEX 1")))
        self.assertTrue(runner.coverage(t, "audit", False, result, ""))
        growing = next(t for t in trials if t.sex_path == "growth")
        done = growing.case.ticks + 1
        result["resident_simplified"] = growing.case.ticks // 11
        growth_trace = trace + f"WF_DEMES {done} 65 {done} 60000\n"
        self.assertFalse(runner.coverage(growing, "audit", True, result, growth_trace))
        extra = dict(result, resident_simplified=result["resident_simplified"] + 1)
        tail = "WF_LOOP 103 1\nWF_RECORDS 10 3000 4000\n"
        self.assertFalse(runner.coverage(growing, "audit", True, extra, growth_trace + tail))
        self.assertTrue(runner.coverage(growing, "audit", True, result, growth_trace + tail))
        self.assertTrue(runner.coverage(growing, "audit", True, result, trace))
        self.assertTrue(runner.coverage(growing, "audit", True, dict(result, resident_simplified=0), growth_trace))
        self.assertTrue(runner.coverage(growing, "audit", True, result, growth_trace.replace(" 65 ", " 0 ")))
        census = "FEMALES 1\nIndividuals:\np1:i0 F 1\np1:i1 M 1\n"
        runner.observations(t, census)
        with self.assertRaisesRegex(ValueError, "boundary"):
            runner.observations(t, census.replace("i1 M", "i1 F"))
        t = next(t for t in trials if t.case.family == "sons_near")
        self.assertIn("SON_SD=0.004", t.arguments(False))
        trace = "SPATIAL_SEX 2 75 32 59 1 1\n"
        self.assertFalse(runner.sex_cases.spatial_coverage(t, "fast", [2], [], trace))
        self.assertTrue(runner.sex_cases.spatial_coverage(t, "audit", [2], [], trace))
        self.assertTrue(runner.sex_cases.spatial_coverage(t, "fast", [2], [], ""))

    def test_population_size_drawn_by_script(self):
        trial = next(t for t in suite("runtime") if t.scenario == "fluctuating")
        self.assertFalse(any(a.startswith("N=") for a in trial.arguments(True)))
        sizes = [trial.n] + list(range(501, 532))
        stdout = "".join(f"TARGET {t} {n}\nSIZE {t} {n}\n" for t, n in enumerate(sizes, 1))
        runner.observations(trial, stdout)
        with self.assertRaisesRegex(ValueError, "random population sizes"):
            runner.observations(trial, stdout.replace("SIZE 2 501", "SIZE 2 510"))
        trace = "".join(f"FITNESS_BATCH {t} {n} {n}\n" for t, n in enumerate(sizes + sizes[-1:], 1))
        trace += "WF_COHORT 34 531\n"
        result = dict(steps=15, verified=15)
        self.assertFalse(runner.coverage(trial, "audit", True, result, trace, stdout=stdout))
        for wrong in (trace.replace("33 531 531", "33 501 501"), trace.replace("34 531", "34 501")):
            self.assertTrue(runner.coverage(trial, "audit", True, result, wrong, stdout=stdout))

    def test_partial_batch_coverage(self):
        trial = next(t for t in suite("runtime") if t.scenario == "invalidate")
        stdout = "".join(f"CANDIDATES {i} 1000\n" for i in range(1, trial.case.ticks + 1))
        for record in (False, True):
            expected = 498 if record else 502
            trace = "GPU 1 tick 1 entries 0 runs 1\nWF_SIMPLIFY 0 1\nFITNESS_BATCH 1 1000 1000\n"
            trace += "".join(f"FITNESS_BATCH {i} 1000 {expected}\n" for i in range(2, trial.case.ticks + 1))
            result = runner.counters(trace, nonwf=True)
            self.assertEqual(result["partial_batches"], trial.case.ticks - 1)
            self.assertEqual(result["min_active"], expected)
            self.assertFalse(runner.coverage(trial, "audit", record, result, trace, stdout=stdout))
            for replacement in ("2 1000 0", "2 1000 500", "2 999 498", "3 1000 498", "2 1000 1001"):
                wrong = trace.replace(f"BATCH 2 1000 {expected}", "BATCH " + replacement)
                self.assertTrue(runner.coverage(trial, "audit", record, result, wrong, stdout=stdout))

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

    def test_multideme_and_nonwf_plans(self):
        full = {t.name: t for t in suite("full")}
        demes = list(suite("demes"))
        self.assertEqual(len(demes), 6)
        for i in (0, 1):
            cases = [t for t in demes if t.index == i]
            self.assertEqual({t.scenario for t in cases}, {"three", "four", "five"})
            self.assertEqual(len({t.case.seed for t in cases}), 1)
            self.assertTrue(all(t.n == 1000 and full[t.name] == t for t in cases))
        probes = [t for t in suite("nonwf") if t.scenario == "nonwf"]
        self.assertEqual(len(probes), 4)
        for first, second in zip(probes[::2], probes[1::2]):
            self.assertEqual(first.case.seed, second.case.seed)
            self.assertEqual((first.case.family, second.case.family), ("overlap", "fixed_cohort"))
        probes.extend(randomized("nonwf", 10000, 7301, i) for i in range(2))
        self.assertFalse(any(t.name in full for t in probes))
        with (RESULTS / "nonwf.csv").open() as source:
            keys = {row["stock_archive_key"] for row in csv.DictReader(source)}
        self.assertEqual({reference_key(t, r) for t in probes for r in t.recordings}, keys)
        self.assertEqual(len(keys), 12)

    def test_spatial_nonwf_plan(self):
        spatial = [t for t in suite("nonwf") if t.scenario == "spatial"]
        self.assertEqual([(t.n, t.index) for t in spatial], [(1000, 0), (1000, 1)])
        spatial.append(randomized("spatial", 10000, 7301, 0))
        for t in spatial:
            self.assertTrue(t.is_nonwf)
            self.assertEqual(t.case.family, "spatial_2d")
            self.assertIsNone(t.archive)
            paired = randomized("nonwf", t.n, t.master, 2 * t.index)
            self.assertEqual(t.case.seed, paired.case.seed)
            self.assertEqual(t.case.defines, paired.case.defines[:-1])
        with (RESULTS / "spatial.csv").open() as source:
            keys = {row["stock_archive_key"] for row in csv.DictReader(source)}
        self.assertEqual(len(keys), 6)
        self.assertEqual({reference_key(t, r) for t in spatial for r in t.recordings}, keys)

    def test_bounded_suite(self):
        cases = {t.case.family: t for t in suite("bounded")}
        self.assertEqual(len(cases), 10)
        self.assertTrue(all(t.is_nonwf and t.records(None) == (False, True) for t in cases.values()))
        self.assertEqual({name for name, t in cases.items() if t.spatial_path == "fallback"},
                         {"extra_draw", "other_radius", "aliased_local"})
        steps = "".join(f"SPATIAL_BOUNDED {tick} 8303 41\n" for tick in range(1, 15))
        trace = steps + "SPATIAL_RESTORE 7 7 6000\nSPATIAL_RESTORE 14 7 8100\nSPATIAL_BROODS 8 4\n"

        def problem(name, log):
            return runner.coverage(cases[name], "fast", False, {}, log)

        self.assertFalse(problem("static_map", trace))
        self.assertTrue(problem("static_map", trace + "SPATIAL_RESTORE 5 5 5100\n"))
        self.assertTrue(problem("retry_movement", trace))
        self.assertFalse(problem("retry_movement", trace + "SPATIAL_RETRY_MOVEMENT 6\n"))
        self.assertTrue(problem("other_radius", trace))
        self.assertFalse(problem("other_radius", "SPATIAL_RANGES 8303 4100\n"))

    def test_spatial_suite(self):
        cases = list(suite("spatial"))
        self.assertEqual(len(cases), 28)
        self.assertEqual(len({t.case.family for t in cases}), 28)
        self.assertEqual(len({t.name for t in cases}), 28)
        self.assertEqual({t.spatial_path for t in cases}, {"resident", "resume", "fallback", "remember"})
        self.assertEqual(sum(len(t.recordings) for t in cases), 56)
        self.assertEqual((min(t.n for t in cases), max(t.n for t in cases)), (127, 1025))
        self.assertTrue(all(t.is_nonwf and t.scenario == "spatial" and t.case.ticks == 103
                            for t in cases))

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
        self.assertIn("'same_settings': 24", preview("--suite", "demes"))
        self.assertIn("'same_settings': 24", preview("--suite", "nonwf"))
        self.assertIn("'same_settings': 112", preview("--suite", "spatial"))
        self.assertIn("spatial-n1000-s7301-i1-t140 spatial_2d off,on fast,audit", preview("--suite", "nonwf"))
        self.assertIn("spatial-n1000-s7301-i0-t87", preview("--scenario", "spatial", "--cases", "1", "--steps", "87"))
        self.assertIn("five-n10000-s7301-i0-t140 hub off,on fast,audit", preview("--suite", "full"))
        self.assertIn("four-n1000-s7301-i0-t87", preview("--scenario", "four", "--cases", "1", "--steps", "87"))
        self.assertIn("'same_settings': 1", preview("--fast", "--only", next(suite("fast")).name))
        with contextlib.redirect_stderr(io.StringIO()):
            for options in (("--suite", "full", "--cases", "2"), ("--fast", "--population", "10"),
                            ("--scenario", "five", "--steps", "86"), ("--scenario", "nonwf", "--steps", "86"),
                            ("--scenario", "spatial", "--steps", "86"), ("--scenario", "mixed", "--steps", "98"),
                            ("--scenario", "split", "--steps", "87"),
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
                    x = 0.75 if target and change == "location" else 0.25
                    ind = tables.individuals.add_row(location=[x, 0.5, 0.0])
                    tables.nodes.add_row(flags=3 if target and change == "tree" else 1, time=0, individual=ind)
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
                               ("location", "trees"),
                               ("missing_tree", "invalid_trees"), ("broken_tree", "invalid_trees"),
                               ("stock_missing_tree", "stock_invalid_trees"),
                               ("stock_broken_tree", "stock_invalid_trees")):
            with self.subTest(change=change):
                self.assertEqual(self.result(change, True), result)

    def test_unexpected_fallback_and_incomplete_audits(self):
        for history, count, resized in (("two", 2, 0), ("mixed", 2, 3), ("three", 3, 0),
                                        ("four", 4, 2), ("five", 5, 0)):
            trial = randomized(history, 1000, 7301, 0)
            counts = dict(steps=139, verified=139, ordinary_gpu_fitness=count)
            trace = f"WF_DEMES 140 {resized} 140 280000\n"
            self.assertFalse(runner.coverage(trial, "audit", False, counts, trace))
            for bad in ("", trace * 2, trace.replace("140 280000", "139 280000")):
                self.assertTrue(runner.coverage(trial, "audit", False, counts, bad))
            for change in (dict(steps=138, verified=138), dict(verified=138), dict(ordinary_gpu_fitness=count+1)):
                self.assertTrue(runner.coverage(trial, "audit", False, dict(counts, **change), trace))
        for history, expected in (("mixed", 183), ("four", 488)):
            trial = randomized(history, 1000, 7301, 0)
            counts = dict(steps=0, verified=0, ordinary_gpu_fitness=expected)
            self.assertFalse(runner.coverage(trial, "audit", False, counts, "", legacy=True))
            self.assertTrue(runner.coverage(trial, "audit", False, counts, ""))
        split = randomized("split", 1000, 7301, 0)
        counts = dict(steps=75, entries=2, verified=75, ordinary_gpu_fitness=127)
        report = "WF_LOOP 22 1\n" * 4 + "WF_LOOP 75 2\n"
        self.assertFalse(runner.coverage(split, "audit", False, counts, report, legacy=True))
        self.assertTrue(runner.coverage(split, "audit", False, counts, report))
        counts = dict(steps=136, entries=5, verified=136, ordinary_gpu_fitness=5)
        report = "".join(f"WF_LOOP {t} 1\n" for t in (22, 47, 83, 83, 136)) + "WF_DEMES 61 0 61 122000\n"
        self.assertFalse(runner.coverage(split, "audit", False, counts, report))
        self.assertTrue(runner.coverage(split, "audit", False, counts, report.replace("22", "23")))
        counts["verified"] = 135
        self.assertTrue(runner.coverage(split, "audit", False, counts, report))

    def test_deme_observations(self):
        trial = randomized("four", 1000, 7301, 0)
        lines = []
        for tick in (24, 50, 86, 141):
            lines.append(f"SNAP {tick}")
            for deme in range(1, 5):
                size = 500 if tick == 86 and deme >= 3 else 1000
                lines.append(f"DEME {deme} {size} {deme}")
        output = "\n".join(lines)
        self.assertEqual(runner.observations(trial, output)["migrants_p4"], 16)
        with self.assertRaisesRegex(ValueError, "Expected deme sizes"):
            runner.observations(trial, output.replace("DEME 3 500", "DEME 3 1000"))
        with self.assertRaisesRegex(ValueError, "Missing deme"):
            runner.observations(trial, output.replace("SNAP 50", ""))

    def test_nonwf_reports_ordinary_batches_without_a_wf_loop(self):
        trial = randomized("nonwf", 1000, 7301, 1)
        stderr = ("GPU 1 tick 1 entries 500 runs 1\nFITNESS_DECLINED 2 high_water 10 runs 1 direct 0\n"
                  "TREE_TIME sort 0.001\nWF_SIMPLIFY 0 1\n")
        values = runner.counters(stderr, nonwf=True)
        self.assertEqual(values["first_declined_tick"], 2)
        self.assertEqual(values["gpu_edge_sorts"], 1)
        self.assertNotIn("ordinary_gpu_fitness", values)
        self.assertFalse(runner.coverage(trial, "audit", True, values, stderr))
        self.assertTrue(runner.coverage(trial, "audit", False, runner.counters("", nonwf=True), ""))
        with self.assertRaises(ValueError):
            runner.counters(stderr)  # A WF model still requires its report.
        lines = [f"CANDIDATES {tick} 1000" for tick in range(1, 141)]
        lines.extend(f"SURVIVORS {tick} 510 231 8" for tick in (24, 50, 86, 140))
        output = "\n".join(lines)
        self.assertEqual(runner.observations(trial, output)["matching_size_ticks"], 140)
        with self.assertRaisesRegex(ValueError, "cohort changed"):
            runner.observations(trial, output.replace("CANDIDATES 2 1000", "CANDIDATES 2 950"))
        with self.assertRaisesRegex(ValueError, "newborn"):
            runner.observations(trial, output.replace("510 231 8", "510 510 0"))

    def test_spatial_path_coverage(self):
        paths = {t.spatial_path: t for t in suite("spatial")}
        n = paths["resident"].n
        ticks = range(1, paths["resident"].case.ticks + 1)
        stdout = "".join(f"CANDIDATES {t} {n}\n" for t in ticks)
        stderr = f"GPU 1 tick 1 entries {n} runs 1\nWF_SIMPLIFY 1 1\n"
        steps = ""
        for tick in ticks:
            if tick > 1:
                stderr += f"SPATIAL_GRID nearest {n}\n"
                steps += f"SPATIAL_STEP {tick} {n}\n"
            stderr += f"SPATIAL_GRID counts {n}\nFITNESS_BATCH {tick} {n} {n}\n"
        complete = stderr + steps + "SPATIAL_RECORDS 17 1\n"
        final_restore = f"SPATIAL_RESTORE {ticks[-1]} 102 {n}\n"
        boundary = f"SPATIAL_RESTORE 41 39 {n}\n"

        def problem(expected, trace, mode="fast"):
            counts = runner.counters(trace, nonwf=True)
            return runner.coverage(paths[expected], mode, True, counts, trace, stdout=stdout)

        self.assertFalse(problem("resident", complete))
        self.assertFalse(problem("resident", complete + final_restore, "audit"))
        self.assertTrue(problem("resident", complete, "audit"))
        self.assertTrue(problem("resident", complete.replace("SPATIAL_STEP 17 ", "")))
        self.assertTrue(problem("resident", stderr + steps))
        self.assertTrue(problem("resident", complete + boundary))
        self.assertFalse(problem("resume", complete + boundary))
        self.assertTrue(problem("resume", complete + final_restore))
        self.assertTrue(problem("resume", stderr + boundary))
        self.assertTrue(problem("resume", complete + boundary + steps))
        remembered = stderr + steps.split("SPATIAL_STEP 30 ")[0] + f"SPATIAL_RESTORE 29 28 {n}\n"
        self.assertFalse(problem("remember", remembered))
        self.assertTrue(problem("remember", remembered + f"SPATIAL_STEP 31 {n}\n"))
        self.assertFalse(problem("fallback", stderr, "audit"))
        self.assertTrue(problem("fallback", complete))

    def test_spatial_nonwf_observations(self):
        trial = randomized("spatial", 1000, 7301, 0)
        lines = [f"CANDIDATES {tick} 1000" for tick in range(1, 141)]
        for tick in (24, 50, 86, 140):
            lines.extend([f"SURVIVORS {tick} 2 1 3", f"XY {tick} 0 0.5 0.75 1"])
        output = "\n".join(lines + ["WRAPPED_BIRTHS 12"])
        counts = runner.observations(trial, output)
        self.assertEqual((counts["xy_positions"], counts["wrapped_births"]), (8, 12))
        for old, new, error in (("XY 50", "XY 51", "Missing spatial"),
                                ("0.75 1", "0.75", "XY pairs"),
                                ("0.75 1", "0.75 1.01", "outside"),
                                ("0.75 1", "nan 1", "outside"),
                                ("0.75 1", "0 1", "spatial axis"),
                                ("0.75 1", "0.75 0.5", "spatial axis"),
                                ("WRAPPED_BIRTHS 12", "WRAPPED_BIRTHS 0", "periodic boundary")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, error):
                runner.observations(trial, output.replace(old, new, 1))


class Archive(unittest.TestCase):
    def test_runtime_reuses_one_executable_for_every_size(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(runner.os, "sched_getaffinity", return_value={0}, create=True), \
                patch.object(runner.shutil, "which", return_value="taskset"), \
                patch.object(runner, "compare", return_value=[{"result": "ok"}]) as compare, \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            stock, gpu = root / "stock", root / "slim_gpu"
            for exe in (stock, gpu):
                exe.write_text(exe.name)
                exe.chmod(0o755)
            options = ["--suite", "runtime", "--mode", "fast", "--record", "off"]
            out = root / "out"
            self.assertEqual(runner.main([str(stock), str(gpu), str(out), *options]), 0)
            trials = list(suite("runtime"))
            self.assertEqual([c.args[1] for c in compare.call_args_list], [gpu.resolve()] * len(trials))
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["gpu_sha256"], {str(t.n): stock_cache.digest(gpu) for t in trials})
            with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                runner.main([str(stock), str(root), str(root / "other"), *options])
            self.assertIn("one slim_gpu executable", errors.getvalue())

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
