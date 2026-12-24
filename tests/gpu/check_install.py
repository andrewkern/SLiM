"""Check the installed command from outside the source and build trees."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


def main(cmake, build):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "DESTDIR"):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    source = Path(__file__).resolve().with_name("slim-wf-compare")
    with tempfile.TemporaryDirectory() as work:
        prefix = Path(work) / "install"
        subprocess.run([cmake, "--install", build, "--component", "wf-equivalence",
                        "--prefix", prefix], check=True, cwd=work, env=env)
        installed = prefix / "bin/slim-wf-compare"

        def plan(command, suite):
            return subprocess.check_output([command, "--suite", suite, "--list"],
                                           cwd=work, env=env)

        # Each suite loads different model files. Plan inspection needs
        # neither a reference executable nor a CUDA device.
        for suite in ("fast", "full", "runtime", "nonwf", "spatial", "bounded", "sex",
                      "recipes", "recipes-fast", "recipes-standard", "stdpopsim", "stdpopsim-standard", "stdpopsim-fast"):
            expected = plan(source, suite)
            if not expected or plan(installed, suite) != expected:
                raise RuntimeError(f"Installed {suite} plan differs from the checkout")
        contents = prefix / "share/slim/wf-equivalence"
        subprocess.run([sys.executable, contents / "benchmarks/gpu/spatial_standard.py", "--help"],
                       cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
        modules = contents / "tests/gpu"
        for name in ("check_sex_boundaries.py", "recipe_inputs.py", "recipe_python.py", "requirements-recipes.txt",
                     "configure_stdpopsim.py", "stdpopsim_slim6.patch", "stdpopsim_worker.py",
                     "requirements-stdpopsim.txt"):
            if (modules / name).read_bytes() != (source.parent / name).read_bytes():
                raise RuntimeError(f"Installed {name} differs from the checkout")


if __name__ == "__main__":
    main(*sys.argv[1:])
