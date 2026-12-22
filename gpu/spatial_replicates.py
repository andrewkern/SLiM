"""Run independent nonWF replicates in one slim_gpu process, keeping a single CUDA context."""
import argparse
from contextlib import closing
from itertools import chain
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import wf_loop


def _valid(seed):
    return type(seed) is int and 0 <= seed < 2**63


def _prepare(binary, out, defines, cpu, trace, check_trees):
    out = Path(out).resolve()
    if any(c in str(out) for c in "\t\r\n"):
        raise ValueError("Use a path without line breaks or tabs")
    executable = Path(binary).resolve(strict=True)
    out.mkdir(parents=True, exist_ok=False)
    cmd = [] if cpu is None else ["taskset", "-c", str(cpu)]
    cmd.append(str(executable))
    for define in defines:
        cmd.extend(["-d", define])
    env = wf_loop.environment(tree_timing=trace, trace_batches=trace, check_trees=check_trees)
    return out, cmd, env


def _failure(out, job, seed, status):
    detail = out / f"{job}-{seed}" / "stderr"
    if not detail.is_file():
        detail = out / "batch.log"
    return RuntimeError(f"Replicate {job} failed or returned out of order (exit {status})\n"
                        f"{detail.read_text(errors='replace')[-1200:]}")


def run(binary, model, out, seeds, defines, *, cpu=None, trace=False, check_trees=False):
    """Return end-to-end batch wall time and per-job times, including setup and cleanup."""
    seeds = list(seeds)
    if not seeds or not all(map(_valid, seeds)):
        raise ValueError("Provide nonnegative 63-bit integer seeds")
    out, cmd, env = _prepare(binary, out, defines, cpu, trace, check_trees)
    jobs = out / "jobs.tsv"
    with jobs.open("x") as f:
        for number, seed in enumerate(seeds, 1):
            print(seed, out / f"{number}-{seed}", sep="\t", file=f)
    env["SLIM_GPU_REPLICATES"] = str(jobs)
    with (out / "batch.log").open("wb") as log:
        start = time.perf_counter()
        result = subprocess.run(cmd, input=model, env=env, stderr=log, cwd=out, stdout=log)
        wall = time.perf_counter() - start
    elapsed = re.findall(r"^SPATIAL_REPLICATE (\d+) (\d+) ([0-9.]+)$",
                         (out / "batch.log").read_text(), re.M)
    if result.returncode or [(int(i), int(s)) for i, s, t in elapsed] != list(enumerate(seeds, 1)):
        job = min(len(elapsed) + 1, len(seeds))
        raise _failure(out, job, seeds[job-1], result.returncode)
    return wall, [float(t) for i, s, t in elapsed]


def stream(binary, model, out, seeds, defines, *, cpu=None, trace=False, check_trees=False):
    """Yield (directory, seconds) before consuming the next seed. Close the iterator if stopping early."""
    seeds = iter(seeds)
    first = next(seeds, None)
    if not _valid(first):
        raise ValueError("Provide nonnegative 63-bit integer seeds")
    out, cmd, env = _prepare(binary, out, defines, cpu, trace, check_trees)
    # The executable takes the model on stdin. A private pipe in place
    # of the manifest lets the caller provide the next job on demand.
    with tempfile.TemporaryFile() as script, (out / "batch.log").open("wb") as log, \
            (out / "jobs.tsv").open("x") as jobs:
        script.write(model)
        script.seek(0)
        r, w = os.pipe()
        env["SLIM_GPU_REPLICATES"] = f"/dev/fd/{r}"
        with os.fdopen(r, "rb") as reader, os.fdopen(w, "wb", buffering=0) as writer, \
                subprocess.Popen(cmd, cwd=out, env=env, stdin=script, stdout=log, stderr=subprocess.PIPE,
                                 pass_fds=(r,)) as proc:
            reader.close()
            try:
                for number, seed in enumerate(chain([first], seeds), 1):
                    if not _valid(seed):
                        raise ValueError("Provide nonnegative 63-bit integer seeds")
                    folder = out / f"{number}-{seed}"
                    request = f"{seed}\t{folder}\n"
                    jobs.write(request)
                    jobs.flush()
                    try:
                        data = request.encode()
                        if writer.write(data) != len(data):
                            raise OSError("Short write to replicate worker")
                    except BrokenPipeError:
                        pass  # Read the worker's error and exit status below.
                    for line in proc.stderr:
                        log.write(line)
                        log.flush()
                        match = re.fullmatch(rb"SPATIAL_REPLICATE (\d+) (\d+) ([0-9.]+)\n", line)
                        if match:
                            if (int(match[1]), int(match[2])) != (number, seed):
                                raise RuntimeError(f"Out-of-order response for replicate {number}")
                            yield folder, float(match[3])
                            break
                    else:
                        raise _failure(out, number, seed, proc.wait())
            finally:
                # Deliver EOF before waiting, even if the caller stops
                # after one yield or its seed generator raises.
                writer.close()
                for line in proc.stderr:
                    log.write(line)
        if proc.returncode:
            raise _failure(out, number, seed, proc.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path, help="new directory, one subdirectory per seed")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seeds", type=int, nargs="+")
    source.add_argument("--stdin-seeds", action="store_true",
                        help="read one seed per line and report each result as it finishes")
    parser.add_argument("-d", "--define", action="append", default=[], metavar="NAME=EXPR")
    parser.add_argument("--cpu", type=int, help="pin the process to this logical CPU")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--check-trees", action="store_true")
    args = parser.parse_args()
    model = args.model.read_bytes()
    options = dict(cpu=args.cpu, trace=args.trace, check_trees=args.check_trees)
    if args.stdin_seeds:
        seeds = (int(line) for line in sys.stdin if line.strip())
        with closing(stream(args.binary, model, args.out, seeds, args.define, **options)) as runs:
            for folder, elapsed in runs:
                print(f"{folder}\t{elapsed:.9f}", flush=True)
        return
    wall, jobs = run(args.binary, model, args.out, args.seeds, args.define, **options)
    print(f"{len(jobs)} replicates in {wall:.6f} s ({wall / len(jobs):.6f} s each including startup)")


if __name__ == "__main__":
    main()
