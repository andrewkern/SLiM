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
        for suite in ("fast", "full", "runtime", "nonwf", "spatial"):
            expected = plan(source, suite)
            if not expected or plan(installed, suite) != expected:
                raise RuntimeError(f"Installed {suite} plan differs from the checkout")


if __name__ == "__main__":
    main(*sys.argv[1:])
