"""Exercise resident entry, fallback and re-entry from CTest without Python tskit."""
import platform
import sys
import tempfile
from pathlib import Path

from check_sex_boundaries import compare
import fuzz_wf
import recipe_suite
import wf_suites


def check(stock, gpu, suite):
    if suite == "tally":
        # Timing can change which partition SLiM chooses. Check who owns
        # the timed tally directly instead of requiring a particular choice.
        recipe = recipe_suite.catalog()["15.9"].path.read_text() + "\n8 late() { sim.simulationFinished(); }\n"
        for fixed in (False, True):
            script = recipe_suite.fixed_trait_runs(recipe) if fixed else recipe
            a, b = compare(stock, gpu, script, 41)
            if a.returncode or ("TALLY " in b.stderr) != fixed:
                raise RuntimeError(f"Unexpected tally with fixed={fixed}\n{b.stderr}")
        return 0
    options = ["--suite", suite, "--record", "off", "--mode", "fast"]
    if suite == "sex":
        # Founders have not had a fitness update. Require GPU entry on tick one.
        case = next(t for t in wf_suites.suite(suite) if t.case.family == "uniform_no_edits")
        options += ["--only", case.name]
    else:
        features = Path("/proc/cpuinfo").read_text().split()
        if platform.libc_ver()[0] != "glibc" or not {"avx2", "fma"}.issubset(features):
            return 77  # The weighted loop requires both host math implementations.
    with tempfile.TemporaryDirectory() as tmp:
        return fuzz_wf.main([stock, gpu, str(Path(tmp) / suite), *options])


if __name__ == "__main__":
    raise SystemExit(check(*sys.argv[1:]))
