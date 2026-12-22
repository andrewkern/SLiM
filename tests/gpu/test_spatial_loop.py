"""Exercise the spatial batch and stream protocols without CUDA or a stock archive."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/gpu"))

import spatial_benchmark as bench
import spatial_summary


class Summaries(unittest.TestCase):
    def test_batch_means_include_each_process_once(self):
        rows = [dict(N="10000", ticks="140", record="0", seed=str(41+i), repeat="3", gpu_run=rep,
                     stock_s="20", job=str(i+1), jobs="2", batch_wall_s=wall, job_s="0.03",
                     stdout_sha256="a"*64, first_gpu_fitness_tick="1")
                for rep, wall in (("1", "0.125"), ("2", "0.375")) for i in range(2)]
        summary, = spatial_summary.summaries(rows)
        self.assertEqual(summary[:10], (10000, 140, 0, "default", "batch", 2, 2, 40, 0.25, 160))
        for bad in (rows[1:], rows + rows, [dict(rows[0], jobs="1", gpu_s="0.2")],
                    [dict(r, batch_wall_s="0") for r in rows],
                    [dict(rows[0], job="2"), *rows[1:]], [dict(rows[0], batch_wall_s="1"), *rows[1:]]):
            with self.assertRaises(ValueError):
                list(spatial_summary.summaries(bad))

    def test_standalone_and_z_controls_are_separate(self):
        case = dict(N="10000", ticks="2200", record="1", seed="41", repeat="1",
                    stock_s="700", gpu_s="3", stdout_sha256="b"*64, first_gpu_fitness_tick="1")
        rows = [case, dict(case, seed="42", gpu_s="4"), dict(case, initialize_z="1", gpu_s="2")]
        first, second = spatial_summary.summaries(rows)
        self.assertEqual(first[3:10], ("default", "single", 1, 2, 700, 3.5, 200))
        self.assertEqual(second[3:10], ("explicit-z", "single", 1, 1, 700, 2, 350))
        for bad in ([], [{}], [dict(case, gpu_s="nan")], [dict(case, first_gpu_fitness_tick="")]):
            with self.assertRaises(ValueError):
                list(spatial_summary.summaries(bad))


class Replicates(unittest.TestCase):
    def test_job_sequence_and_repeated_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve() / "jobs"

            def invoke(cmd, *, input, env, stderr, cwd, stdout):
                lines = Path(env["SLIM_GPU_REPLICATES"]).read_text().splitlines()
                self.assertEqual(lines, [f"7\t{out / '1-7'}", f"7\t{out / '2-7'}"])
                self.assertEqual(cwd, out)
                self.assertEqual(input, b"model")
                self.assertEqual(cmd[-2:], ["-d", "N=123"])
                self.assertNotIn("-s", cmd)
                self.assertIs(stderr, stdout)
                stderr.write(b"SPATIAL_REPLICATE 1 7 0.23\nSPATIAL_REPLICATE 2 7 0.13\n")
                return SimpleNamespace(returncode=0)

            with patch.object(bench.subprocess, "run", side_effect=invoke):
                wall, jobs = bench.spatial_replicates.run(__file__, b"model", out, iter([7, 7]), ["N=123"])
                self.assertEqual(jobs, [0.23, 0.13])
                self.assertGreaterEqual(wall, 0)
                with self.assertRaises(FileExistsError):
                    bench.spatial_replicates.run(__file__, b"model", out, [7], [])
            with patch.object(bench.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
                with self.assertRaisesRegex(RuntimeError, "Replicate 1"):
                    bench.spatial_replicates.run(__file__, b"model", out / "missing", [7], [])
            for bad in ([], [-1], [2**63], [1.5]):
                with self.assertRaises(ValueError):
                    bench.spatial_replicates.run(__file__, b"model", out / "invalid", bad, [])

    @unittest.skipUnless(sys.platform == "linux", "streaming requires Linux file descriptors")
    def test_stream_pulls_one_seed_at_a_time(self):
        # Use the actual pipes and file descriptors, with a stand-in
        # that implements the executable's line protocol without CUDA.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu = root / "worker"
            gpu.write_text("""#!/usr/bin/env python3
import os, pathlib, sys
assert sys.stdin.read() == 'model'
with open(os.environ['SLIM_GPU_REPLICATES']) as f:
    for job, line in enumerate(f, 1):
        seed, name = line.rstrip('\\n').split('\\t')
        dest = pathlib.Path(name)
        dest.mkdir()
        if seed == '17':
            (dest / 'stderr').write_text('simulation failed')
            sys.exit(1)
        (dest / 'stdout').write_text(seed)
        print('SPATIAL_REPLICATE', job, seed, 0.01, file=sys.stderr)
""")
            gpu.chmod(0o700)

            def submit(name, seeds):
                return bench.spatial_replicates.stream(gpu, b"model", root / name, seeds, [])

            seeds = iter([11, 12, 13])
            runs = submit("early", seeds)
            directory, elapsed = next(runs)
            self.assertEqual((directory / "stdout").read_text(), "11")
            self.assertEqual(elapsed, 0.01)
            runs.close()
            self.assertEqual(list(seeds), [12, 13])
            self.assertEqual([d.name for d, _ in submit("full", [7, 7])], ["1-7", "2-7"])
            with self.assertRaisesRegex(RuntimeError, "simulation failed"):
                list(submit("error", [7, 17]))
            with self.assertRaises(ValueError):
                list(submit("invalid", [7, -1]))

    def test_batch_checks_every_reference_and_keeps_total_wall(self):
        args = SimpleNamespace(cpu=20, reuse_stock=True, diagnostics=False, gpu=Path("slim_gpu"))
        trials = [bench.trial_for_size(bench.MODEL.read_text(), 100, seed, 140) for seed in (41, 42)]

        def replicate(binary, script, jobs, seeds, defines, cpu):
            self.assertEqual(seeds, [41, 42])
            self.assertEqual(defines, ["N=100", "RECORD=F", "FINAL_TICK=140"])
            for i, seed in enumerate(seeds, 1):
                folder = jobs / f"{i}-{seed}"
                folder.mkdir(parents=True)
                (folder / "stdout").write_text(str(seed))
                (folder / "stderr").write_text("GPU 1 tick 1 entries 50\n")
            return 0.8, [0.54, 0.11]  # process cleanup is in the batch total

        def stock(args, trial, record, rep, build, path):
            self.assertEqual(build, "stock")
            return SimpleNamespace(stdout=str(trial.case.seed)), {"stock_s": "1.0"}

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(bench.spatial_replicates, "run", side_effect=replicate), \
                patch.object(bench, "run", side_effect=stock), \
                patch.object(bench.fuzz_wf, "observations", return_value={}):
            rows = bench.batch(args, trials, False, 3, Path(tmp))
            self.assertEqual([r["job"] for r in rows], [1, 2])
            self.assertEqual([r["seed"] for r in rows], [41, 42])
            self.assertEqual([float(r["job_s"]) for r in rows], [0.54, 0.11])
            self.assertEqual({float(r["batch_wall_s"]) for r in rows}, {0.8})
            self.assertFalse(any("gpu_s" in r for r in rows))
            (Path(tmp) / "gpu/2-42/stdout").write_text("wrong")
            with patch.object(bench.spatial_replicates, "run", return_value=(0.8, [0.54, 0.11])):
                with self.assertRaisesRegex(ValueError, "line 1"):
                    bench.batch(args, trials, False, 3, Path(tmp))

    @unittest.skipIf(bench.fuzz_wf.tskit is None, "requires tskit")
    def test_uninitialized_coordinate_is_still_a_mismatch(self):
        tskit = bench.fuzz_wf.tskit
        a, b = tskit.TableCollection(1), tskit.TableCollection(1)
        a.individuals.add_row(location=[0.2, 0.7, 0.])
        b.individuals.add_row(location=[0.2, 0.7, 1.e-300])
        self.assertFalse(a.equals(b, ignore_provenance=True))
        self.assertIn("X=0, Y=0, Z=1", bench.fuzz_wf.tree_difference(a, b))


if __name__ == "__main__":
    unittest.main()
