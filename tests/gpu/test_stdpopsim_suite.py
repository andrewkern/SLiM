"""CPU-only tests for the optional stdpopsim catalog."""
import contextlib
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import configure_stdpopsim as setup
import fuzz_wf
import stdpopsim_cases as cases
import stdpopsim_suite as suite


class CatalogTests(unittest.TestCase):
    def test_plans(self):
        plan = cases.select()
        self.assertEqual(len({c.name for c in plan}), 47)
        self.assertEqual(len({c.species for c in plan}), 14)
        self.assertEqual(len({(c.species, c.model) for c in plan}), 35)
        self.assertEqual(len({(c.species, c.dfe) for c in plan if c.dfe}), 12)
        self.assertEqual(len(cases.select(standard=True)), 46)
        self.assertEqual({c.name for c in cases.select(fast=True)}, set(cases.FAST))
        self.assertEqual(len(cases.select(fast=True)), 6)
        long_case, = set(plan) - set(cases.select(standard=True))
        self.assertEqual((long_case.species, long_case.scale), ("CanFam", 1))
        with self.assertRaises(ValueError):
            cases.select(long_case.name, standard=True)
        with self.assertRaises(ValueError):
            cases.select("HomSap.typo")
        self.assertEqual(len(cases.select(",".join(cases.FAST[:2]))), 2)

    def test_plan_overrides(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = fuzz_wf.main(["--suite", "stdpopsim", "--only", cases.FAST[0], "--list",
                                   "--stdpopsim-scale", "2", "--stdpopsim-length", "100000",
                                   "--stdpopsim-burn-in", "0.5"])
        self.assertEqual(result, 0)
        self.assertIn(cases.FAST[0] + " 2 100000 0.5", output.getvalue())
        for args in (["--suite", "stdpopsim-fast", "--stdpopsim-scale", "0"],
                     ["--suite", "stdpopsim", "--stdpopsim-scale", "2"],
                     ["--suite", "stdpopsim", "--stdpopsim-burn-in", "nan"],
                     ["--suite", "recipes", "--stdpopsim-scale", "5"],
                     ["--suite", "stdpopsim", "--recipe-state"],
                     ["--suite", "stdpopsim", "--record", "off"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    fuzz_wf.main([*args, "--list"])

    def test_detect_catalog_drift(self):
        species = []
        for name in {p.species for p in cases.DEMOGRAPHIES}:
            species.append(SimpleNamespace(
                id=name, demographic_models=[SimpleNamespace(id=p.model) for p in cases.DEMOGRAPHIES if p.species == name],
                dfes=[SimpleNamespace(id=p.dfe) for p in cases.SELECTION if p.species == name]))
        cases.verify_catalog(species)
        species[0].dfes.append(SimpleNamespace(id="new"))
        with self.assertRaisesRegex(ValueError, "new"):
            cases.verify_catalog(species)

    def test_configure_does_not_touch_global_or_unexpected_code(self):
        with patch.object(setup.sys, "prefix", setup.sys.base_prefix):
            with self.assertRaisesRegex(ValueError, "venv"):
                setup.location()
        with tempfile.TemporaryDirectory() as tmp:
            engine, link = Path(tmp) / "slim_engine.py", Path(tmp) / "slim_gpu"
            engine.write_text("local edits")
            with patch.object(setup, "location", return_value=(engine, link)):
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    setup.configure(Path(setup.sys.executable))
            self.assertEqual(engine.read_text(), "local edits")
            self.assertFalse(link.is_symlink())

    def test_worker_removes_shell_overrides(self):
        case = cases.select(fast=True)[0]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SLIM="other", SLIM_GPU="1"):
            args = SimpleNamespace(cpu=1, seed=41, out=Path(tmp), timeout=10, reuse_stock=None)
            with patch.object(suite, "launch") as launch:
                for arm in ("stock", "gpu"):
                    suite.run_one(case, arm, Path(setup.sys.executable), args, {})
                    _, _, command, env, *_ = launch.call_args.args
                    self.assertEqual(command[-3], arm)
                    self.assertNotIn("SLIM", env)
                    self.assertNotIn("SLIM_GPU", env)


@unittest.skipIf(fuzz_wf.tskit is None, "requires tskit")
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)
        self.case = cases.select(fast=True)[0]
        for arm, elapsed in (("stock", 4), ("gpu", 2)):
            target = self.runs / self.case.name / arm
            work = target / "work"
            work.mkdir(parents=True)
            info = dict(case=asdict(self.case), seed=41, cpu=1, device=None, binary_sha256=arm,
                        arm=arm, wall_s=elapsed + 2, returncode=0, timeout=False)
            (target / "run.json").write_text(json.dumps(info))
            for name in ("stdout", "stderr"):
                (target / name).touch()
            timing = dict(command=[arm, "-s", "41", "model.slim"], exit=0, slim_s=elapsed,
                          workflow_s=elapsed + 1, ticks=10, raw_samples=2, raw_mutations=0,
                          final_samples=2, final_mutations=0)
            (work / "timing.json").write_text(json.dumps(timing))
            (work / "model.slim").write_text("initialize() {}\n")
            (work / "slim.stdout").write_text("result\n")
            (work / "slim.stderr").write_text("WF_SIMPLIFY 1 2\n" if arm == "gpu" else "")
            for stage in ("raw", "final"):
                self.write_tree(work / (stage + ".trees"))
        self.gpu = self.runs / self.case.name / "gpu/work"

    def write_tree(self, path, *, x=0.0, dimensionality="", time=0, seed=41, entries=()):
        tc = fuzz_wf.tskit.TableCollection(100)
        tc.metadata_schema = fuzz_wf.tskit.MetadataSchema.permissive_json()
        tc.metadata = {"SLiM": {"spatial_dimensionality": dimensionality, "tick": 10 * self.case.scale},
                       "SLiM_mutation_list": list(entries),
                       "stdpopsim": {"DFEs": [{"id": "recapitation",
                                              "mutation_types": [{"slim_mutation_type_id": [0]}]}]}}
        ind = tc.individuals.add_row(location=[x, 0, 0])
        tc.nodes.add_row(flags=1, time=time, individual=ind)
        tc.provenances.add_row(record=json.dumps({"software": {"name": "SLiM"},
                                                  "parameters": {"command": [str(path), "-s", seed]}}))
        tc.tree_sequence().dump(path)

    def test_strict_pass_and_both_timings(self):
        with (self.gpu / "slim.stderr").open("a") as stream:
            stream.write("WF_SEX 500 35\nWF_DEMES 32 18 27 6000000000\n")
        row = suite.compare(self.case, self.runs)
        self.assertEqual(row["result"], "tables_match")
        self.assertEqual(row["slim_speedup"], 2)
        self.assertEqual(row["workflow_speedup"], 5 / 3)
        self.assertEqual(row["gpu_simplifications"], 1)
        self.assertEqual(row["simplifications"], 2)
        self.assertEqual(row["wf_sex_weighted"], 500)
        self.assertEqual(row["wf_sex_uniform"], 35)
        self.assertEqual(row["wf_deme_steps"], 32)
        self.assertEqual(row["wf_resize_steps"], 18)
        self.assertEqual(row["wf_migration_steps"], 27)
        self.assertEqual(row["wf_deme_births"], 6000000000)
        self.assertEqual(suite.summary([row, row])["wf_deme_births"], 12000000000)
        self.assertTrue(row["diagnostics_match"])
        self.assertFalse(row["stderr_exact"])
        self.assertTrue(row["final_variants_match"])
        self.assertTrue(suite.summary([row])["success"])

    def test_sampled_variants_include_alleles_positions_and_genotypes(self):
        def variant(filename, *, position=1, allele="C", sample=0):
            tables = fuzz_wf.tskit.TableCollection(10)
            for _ in range(2):
                tables.nodes.add_row(flags=1, time=0)
            tables.sites.add_row(position=position, ancestral_state="A")
            tables.mutations.add_row(site=0, node=sample, derived_state=allele)
            path = self.runs / filename
            tables.tree_sequence().dump(path)
            return path

        a = variant("a")
        self.assertTrue(suite.sampled_variants_match(a, variant("b")))
        for change in (dict(position=2), dict(allele="T"), dict(sample=1)):
            with self.subTest(change=change):
                self.assertFalse(suite.sampled_variants_match(a, variant("b", **change)))

    def test_both_trees_and_provenance_are_required(self):
        for stage in ("raw", "final"):
            path = self.gpu / (stage + ".trees")
            for args in (dict(time=1), dict(seed=43), dict(x=2.0, time=1), dict(x=2.0, dimensionality="xy")):
                self.write_tree(path, **args)
                row = suite.compare(self.case, self.runs)
                self.assertEqual(row["result"], "mismatch")
                self.assertEqual(row["detail"], stage + "_tables_match")
                self.assertNotIn("slim_speedup", row)
                self.assertNotIn("workflow_speedup", row)
            self.write_tree(path)

    def test_unused_locations_fail_strict_comparison(self):
        self.write_tree(self.gpu / "raw.trees", x=float("nan"))
        row = suite.compare(self.case, self.runs)
        self.assertEqual(row["result"], "location_mismatch")
        self.assertEqual(row["raw_unused_coordinates"], 1)
        self.assertFalse(suite.summary([row])["success"])
        self.assertNotIn("slim_speedup", row)

    def test_identical_broken_overlays_cannot_pass(self):
        entry = {"mutation_id": 4, "mutation_type": 0}
        for arm in ("stock", "gpu"):
            self.write_tree(self.runs / self.case.name / arm / "work/final.trees", entries=(entry, entry))
        with self.assertRaisesRegex(ValueError, "Duplicate mutation ID"):
            suite.compare(self.case, self.runs)

    def test_script_outputs_and_diagnostics_are_required(self):
        for path, check in (("model.slim", "script_exact"), ("slim.stdout", "stdout_exact"),
                            ("slim.stderr", "diagnostics_match"), ("../stderr", "python_stderr_exact")):
            with (self.gpu / path).open("a") as out:
                out.write("unexpected output\n")
            row = suite.compare(self.case, self.runs)
            self.assertEqual(row["result"], "mismatch")
            self.assertIn(check, row["detail"])
        info = self.gpu.parent / "run.json"
        info.write_text(json.dumps(dict(json.loads(info.read_text()), timeout=True)))
        row = suite.compare(self.case, self.runs)
        self.assertEqual(row["result"], "error")
        self.assertNotIn("workflow_speedup", row)


if __name__ == "__main__":
    unittest.main()
