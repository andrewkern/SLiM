"""Adapt the pinned stdpopsim venv for a local SLiM 6.0 GPU build."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from stock_cache import digest


HERE = Path(__file__).resolve().parent
SETTINGS = HERE.parents[1] / "gpu/wf_loop.py"
ORIGINAL = "022f6515acb748a66290f34bee8c3b99bcb483b182e399c182d3489f3ec7bb06"
PATCHED = "4b8cc718fd7e049f11f36446acfb7833750e1a2fb85eb0247397a6030c819067"


def location():
    prefix = Path(sys.prefix).resolve()
    if prefix == Path(sys.base_prefix).resolve():
        raise ValueError("Use a dedicated Python venv with requirements-stdpopsim.txt")
    spec = importlib.util.find_spec("stdpopsim")
    if not spec or not spec.origin:
        raise ValueError("Install requirements-stdpopsim.txt in this venv first")
    package = Path(spec.origin).resolve().parent
    engine = package / "slim_engine.py"
    launcher = prefix / "bin/slim_gpu"
    if (not engine.resolve().is_relative_to(prefix) or engine.is_symlink()
            or not launcher.parent.resolve().is_relative_to(prefix)):
        raise ValueError("The stdpopsim installation and bin directory must be inside this venv")
    return engine, launcher


def check_install(binary):
    engine, launcher = location()
    settings = engine.with_name("_gpu_settings.py")
    if (digest(engine) != PATCHED or not launcher.is_symlink() or launcher.resolve() != binary
            or not settings.is_file() or digest(settings) != digest(SETTINGS)):
        raise ValueError("Run configure_stdpopsim.py with the requested GPU executable in this venv")


def configure(binary):
    engine, launcher = location()
    settings = engine.with_name("_gpu_settings.py")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"Missing executable {binary}")
    if launcher.exists() and not launcher.is_symlink():
        raise ValueError(f"Refusing to replace an existing executable at {launcher}")
    current = digest(engine)
    if current not in (ORIGINAL, PATCHED):
        raise ValueError("Unexpected slim_engine.py. Use the pinned requirements-stdpopsim.txt")
    if settings.is_symlink() or (settings.exists() and current == ORIGINAL):
        raise ValueError(f"Unexpected file at {settings}")

    with tempfile.TemporaryDirectory(dir=engine.parent) as work:
        candidate = Path(work) / engine.name
        if current == ORIGINAL:
            shutil.copyfile(engine, candidate)
            subprocess.run(["patch", "--batch", "--fuzz=0", "-i", HERE / "stdpopsim_slim6.patch",
                            candidate], cwd=work, check=True)
            if digest(candidate) != PATCHED:
                raise ValueError("Unexpected result from stdpopsim patch")
        helper = Path(work) / settings.name
        shutil.copyfile(SETTINGS, helper)
        helper.replace(settings)
        if current == ORIGINAL:
            candidate.replace(engine)
        link = Path(work) / "slim_gpu"
        link.symlink_to(binary)
        link.replace(launcher)
    check_install(binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", type=Path, help="path to build/gpu/slim_gpu")
    args = parser.parse_args()
    try:
        configure(args.gpu.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print("Default SLiM for", sys.prefix, "is", args.gpu.resolve())
