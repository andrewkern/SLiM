"""Compare plain slim_gpu invocations with a serial slim from the same SLiM release."""
import argparse
import filecmp
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
WF = (HERE / "wf_sexual.slim").read_bytes()
SPATIAL = (HERE / "nonwf_sexual.slim").read_bytes()
FILE = "model with spaces.slim"
SEED = ("-s", "41")
# Compiling the same release from two checkouts changes these build identifiers.
COMMIT = re.compile(rb"^(Git commit SHA-1: )[0-9a-f]{40}$", re.M)
BUILD = re.compile(rb"^(SLiM version [^,\n]+, built )\w{3} [ \d]\d \d{4} \d\d:\d\d:\d\d", re.M)
TIMES = re.compile(rb"^// \*+ (?:User CPU time|System CPU time): [\d.+e-]+\n", re.M)
RESOURCES = re.compile(
    rb"^(// \*+ (?:CPU time used|Wall time used): )[\d.+e-]+$"
    rb"|^(// \*+ (?:Initial|Peak) memory usage: )\d+ bytes \([^)\n]+\)$"
    rb"|^((?:initial_mem|peak_mem) <- |   )\d+(?=,?$)", re.M
)


def compare(label, expected, observed):
    if expected != observed:
        start = next((i for i, (x, y) in enumerate(zip(expected, observed)) if x != y),
                     min(len(observed), len(expected)))
        raise AssertionError(f"{label} differs at byte {start}\n"
                             f"stock {expected[start:start+240]!r}\n"
                             f"GPU   {observed[start:start+240]!r}")


def terminal_run(binary, directory, options, settings):
    # Keep only the short progress stream on the tty. Normal model output
    # goes through a pipe so it cannot fill the terminal buffer.
    master, slave = os.openpty()
    try:
        if not options:
            return subprocess.run([binary], stdin=slave, capture_output=True,
                                  cwd=directory, env=settings, timeout=10)
        run = subprocess.run([binary, *options], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=slave,
                             cwd=directory, env=settings, timeout=90)
        os.set_blocking(master, False)
        output = bytearray()
        try:
            while chunk := os.read(master, 4096):
                output.extend(chunk)
        except BlockingIOError:
            pass
        run.stderr = bytes(output)
        return run
    finally:
        os.close(slave)
        os.close(master)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--device", action="store_true", help="also require CUDA execution")
    parser.add_argument("--install", nargs=2, metavar=("CMAKE", "BUILD"),
                        help="test the standalone installation in a temporary prefix")
    args = parser.parse_args()
    stock, gpu = args.stock.resolve(), args.gpu.resolve()
    if stock.samefile(gpu):
        parser.error("Use two distinct executables")
    if args.install:
        cmake, build = args.install
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root) / "standalone install"
            env = os.environ.copy()
            env.pop("DESTDIR", None)
            subprocess.run([cmake, "--install", build, "--component", "slim-gpu",
                            "--prefix", prefix], check=True, env=env)
            installed = prefix / "bin" / "slim"
            if not filecmp.cmp(gpu, installed, shallow=False):
                raise AssertionError("The standalone install should contain the accelerated binary")
            check(stock, installed, args.device)
    else:
        check(stock, gpu, args.device)


def check(stock, gpu, device):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
    if not device:
        env["CUDA_VISIBLE_DEVICES"] = ""

    def run(binary, directory, options, script, trace=False, record=False, tty=False):
        settings = env.copy()
        if trace:
            # Observe the native defaults without the launcher's stage switches.
            settings["SLIM_GPU_TRACE_BATCHES"] = "1"
        if record:
            # Stock serializes unused location slots for nonspatial models.
            settings["MALLOC_PERTURB_"] = "255"
        if tty:
            return terminal_run(binary, directory, options, settings)
        return subprocess.run([binary, *options], input=script, env=settings,
                              cwd=directory, capture_output=True, timeout=90)

    def pair(options, script=b"", *, banner=False, resources=False, record=False, marker=None, tty=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "stock", root / "candidate"
            for wd in (first, second):
                wd.mkdir()
                (wd / FILE).write_bytes(WF)
            a = run(stock, first, options, script, record=record, tty=tty)
            b = run(gpu, second, options, script, record=record, tty=tty)
            label = " ".join(options) or "stdin"
            if a.returncode < 0 or b.returncode != a.returncode:
                raise AssertionError(f"{label}: exit codes {a.returncode} and {b.returncode}\n"
                                     f"{a.stderr[-300:]!r}\n{b.stderr[-300:]!r}")

            def output(data):
                if banner:
                    data = COMMIT.sub(rb"\1<commit>", BUILD.sub(rb"\1<build>", data))
                return data

            def diagnostics(data):
                if resources:
                    # User and system times are omitted when rounded to zero.
                    data = RESOURCES.sub(rb"\1\2\3<measured>", TIMES.sub(b"", data))
                return data

            compare(label + " stdout", output(a.stdout), output(b.stdout))
            compare(label + " stderr", diagnostics(a.stderr), diagnostics(b.stderr))
            if not device and (banner or "-c" in options or "--check" in options):
                # A driver probe here would add a trace line with no GPU visible.
                traced = run(gpu, second, options, script, trace=True, tty=tty)
                compare(label + " preflight stderr", a.stderr, traced.stderr)
            if record:
                trees = (first / "final.trees", second / "final.trees")
                if not all(path.stat().st_size for path in trees):
                    raise AssertionError(f"{label}: empty tree output")
                try:
                    import tskit  # noqa: F401
                except ImportError:
                    print("Skipping tree table comparison because tskit is unavailable")
                else:
                    from tree_compare import equivalent_trees
                    if not equivalent_trees(*trees):
                        raise AssertionError(f"{label}: tree tables differ")
            if marker:
                if a.returncode or b"COMPLETE" not in a.stdout.splitlines():
                    raise AssertionError(f"{label}: model failed to complete")
                trace = root / "trace"
                trace.mkdir()
                (trace / FILE).write_bytes(WF)
                probe = run(gpu, trace, options, script, trace=True, record=record)
                expected = marker + rb"[1-9]\d*\b" if device else b"CUDA unavailable"
                if probe.returncode or not re.search(b"^" + expected, probe.stderr, re.M):
                    raise AssertionError(f"{label}: missing {expected!r} in {probe.stderr[-600:]!r}")
                compare(label + " traced stdout", a.stdout, probe.stdout)
            return a

    for option in ("-u", "--usage", "-?", "-h", "--help", "-v", "--version"):
        pair((option,), banner=True)
    for options in (("-d",), ("-s",), ("--unknown",), ("--gpu",), ("does-not-exist.slim",),
                    ("-l", "3", FILE), ("-s", "0", FILE), ("-s", "41", "-d", "x=", FILE),
                    ("--check", FILE), ("-c", "-l", "2", "-t", "-m", FILE)):
        pair(options)
    if hasattr(os, "openpty"):
        pair((), banner=True, tty=True)
        progress = pair((*SEED, "-p", "-d", "N=64", "-d", "FINAL_TICK=6", FILE), tty=True)
        if b"tick " not in progress.stderr:
            raise AssertionError("The terminal check did not exercise the progress display")
    pair(("-c",), WF)
    pair(("--check",), b"initialize( {")
    pair(SEED, b'initialize() { stop("test error"); }')
    pair((*SEED, "-l", "0", "-d", "N=129", FILE))
    pair(("--seed", "41", "--long", "2", "--define", "N=128", "-x"), WF)
    pair((*SEED, "-t", "-m", "-p", "-d", "N=100", FILE), resources=True)
    pair((*SEED, "-M", "-d", "N=100", FILE), resources=True)
    pair((*SEED, "-d", "N=512", FILE), marker=b"WF_LOOP ")
    # GPU policy must stay private when the model starts a child process.
    if os.name == "posix":
        child = WF.replace(b'catn("COMPLETE");',
                           b'catn("FLAGS " + system("env | grep -c ^SLIM_GPU || true"));')
        result = pair((*SEED, "-d", "N=64"), child)
        if result.returncode or b"FLAGS 0" not in result.stdout.splitlines():
            raise AssertionError("Unexpected accelerator settings in an Eidos child process")
    pair((*SEED, "-d", "N=256", "-d", "FINAL_TICK=55"), SPATIAL, marker=b"SPATIAL_STEP ")
    pair((*SEED, "-d", "RECORD=T", FILE), record=True, marker=b"WF_SIMPLIFY ")
    print("Direct command-line checks passed", "with CUDA" if device else "without a visible GPU")


if __name__ == "__main__":
    main()
