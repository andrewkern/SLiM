"""Process isolation, diagnostics and reference archives for model catalogs."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
import stock_cache
import wf_loop


def environment(gpu):
    env = wf_loop.environment() if gpu else {
        k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONHASHSEED="0", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    return env


def execute(command, env, directory, timeout):
    """Measure startup through exit, including any nested SLiM invocation."""
    def expire():
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            expired.set()

    expired = threading.Event()
    with (directory / "stdout").open("wb") as out, (directory / "stderr").open("wb") as err:
        start = time.perf_counter()
        with subprocess.Popen(command, cwd=directory / "work", env=env, stdin=subprocess.DEVNULL,
                              stdout=out, stderr=err, start_new_session=True) as process:
            timer = threading.Timer(timeout, expire)
            timer.start()
            try:
                code = process.wait()
                elapsed = time.perf_counter() - start
            except BaseException:
                expire()
                raise
            finally:
                timer.cancel()
                timer.join()
    return dict(returncode=code, timeout=expired.is_set(), wall_s=elapsed)


def fingerprints(directory):
    files = [directory / "stdout", directory / "stderr"]
    files.extend(p for p in (directory / "work").rglob("*") if p.is_file())
    return {str(p.relative_to(directory)): stock_cache.digest(p) for p in files}


def launch(directory, info, command, env, timeout, reuse_stock):
    """Save both streams and the working directory. Validate all cached files."""
    # glibc's diagnostic fill pattern can change unused location bytes
    # serialized by release builds. Keep diagnostic controls out of the cache
    # for ordinary runs, and vice versa.
    info["malloc_perturb"] = env.get("MALLOC_PERTURB_")
    if info["arm"] == "stock" and reuse_stock:
        cached = reuse_stock / "runs" / directory.parent.name / "stock"
        previous = json.loads((cached / "run.json").read_text())
        if (not isinstance(previous, dict) or any(previous.get(k) != v for k, v in info.items() if k != "cpu")
                or previous.get("timeout", True) or previous.get("returncode") != 0
                or previous.get("files") != fingerprints(cached)):
            raise ValueError(f"Invalid or mismatched stock reference in {cached}")
        for filename in previous["files"]:
            target = directory / filename
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(cached / filename, target)
        info = dict(previous, reused=str(cached))
    else:
        info.update(execute(command, env, directory, timeout))
        info["files"] = fingerprints(directory)
    (directory / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


# Only remove complete, well-formed engine counters from the candidate's
# diagnostic stream. Never normalize model stdout or ordinary output files.
COUNTERS = re.compile(
    rb"(?:GPU \d+ tick \d+ entries \d+ runs \d+|"
    rb"TALLY \d+ \d+ [\d.e+-]+ [\d.e+-]+(?: \d+){3}|"
    rb"COST \d+(?: [\d.e+-]+){3} \d+|"
    rb"(?:DIRECT|EARLY_GPU|RUN_COUNTS) \d+|"
    rb"(?:MAPPED|PARENTS|TOKENS|WF_POSITIONS|WF_SIMPLIFY|WF_SEX)(?: \d+){2}|"
    rb"(?:RESIDENT|WF_RECORDS|WINDOW_ROWS)(?: \d+){3}|"
    rb"(?:GAMETE_BATCH|RESIDENT_EDITS|STATE_ROWS|WF_DEMES)(?: \d+){4}|"
    rb"WF_LOOP(?: \d+){15})\n")
MEMORY = re.compile(rb"// \*+ (?:Initial|Peak) memory usage: \d+ bytes \(.*\)\n")


def diagnostics(path, *, gpu, nested):
    markers = set()
    accelerated = calls = 0
    weighted = uniform = 0
    demes = resized = migration = births = 0
    lines = []
    with path.open("rb") as stream:
        for line in stream:
            if gpu and COUNTERS.fullmatch(line):
                name, values = line.split(maxsplit=1)
                markers.add(name.decode())
                if name == b"WF_SIMPLIFY":
                    # The last report is cumulative. WF_LOOP, in contrast,
                    # only runs before first() and may only report startup.
                    accelerated, calls = map(int, values.split())
                elif name == b"WF_SEX":
                    # A nested driver can run more than one simulation.
                    w, u = map(int, values.split())
                    weighted += w
                    uniform += u
                elif name == b"WF_DEMES":
                    d, r, m, b = map(int, values.split())
                    demes += d
                    resized += r
                    migration += m
                    births += b
            elif nested and MEMORY.fullmatch(line):
                # The two Python drivers pass -m. Keep the message but ignore
                # process memory consumption when comparing the diagnostics.
                lines.append(line.split(b":", 1)[0] + b"\n")
            else:
                lines.append(line)
    return b"".join(lines), dict(markers=",".join(sorted(markers)),
                                 gpu_simplifications=accelerated, simplifications=calls,
                                 wf_sex_weighted=weighted, wf_sex_uniform=uniform,
                                 wf_deme_steps=demes, wf_resize_steps=resized,
                                 wf_migration_steps=migration, wf_deme_births=births)


def validate_options(parser, args):
    if (args.population or args.list_sizes or args.mode or args.record or args.scenario
            or any(v is not None for v in (args.steps, args.cases, args.start))):
        parser.error("Catalog models specify their own populations, durations and recording settings")
    if args.save_stock or args.stock_cache:
        parser.error("Catalog runs always save stock in OUT. Use --reuse-stock PREVIOUS_OUT to replay")


def validate_run(parser, args, timeout):
    if not (args.stock and args.gpu and args.out):
        parser.error("Supply STOCK GPU OUT, or use --list to inspect the plan")
    if not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        parser.error("Running simulations requires Linux with taskset")
    if args.cpu is None:
        args.cpu = min(os.sched_getaffinity(0))
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("CPU unavailable to this process")
    args.timeout = timeout if args.timeout is None else args.timeout
    args.seed = 41 if args.seed is None else args.seed
    if args.timeout < 1 or not 0 <= args.seed < 2**63:
        parser.error("Use a positive timeout and a nonnegative signed 64-bit seed")
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f"Choose a new directory, {args.out} exists")
    args.stock, args.gpu = args.stock.resolve(), args.gpu.resolve()
    for binary in (args.stock, args.gpu):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"Missing executable {binary}")
    stock_sha, gpu_sha = map(stock_cache.digest, (args.stock, args.gpu))
    if stock_sha == gpu_sha:
        parser.error("Use an independent serial stock binary")
    return stock_sha, gpu_sha
