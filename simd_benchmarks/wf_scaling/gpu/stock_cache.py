"""Opt-in stock process archive. Reuse is strict to avoid mixing timing cohorts."""
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-stock", type=Path, help="archive new stock runs in this directory")
    group.add_argument("--reuse-stock", type=Path, help="require matching archived stock runs")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, cmd, script, env, *, stock, cwd=None, trees=False, snapshot=None, rep=None):
    directory = args.save_stock or args.reuse_stock
    if stock and directory:
        key = dict(binary=digest(cmd[3]), arguments=cmd[4:], script=script, rep=rep, trees=trees)
        if snapshot:
            key["snapshot"] = digest(snapshot)
            key["arguments"] = [f"FILE='{snapshot.name}'" if a.startswith("FILE=") else a
                                for a in key["arguments"]]
        case = directory / hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        if trees:
            tree = Path(cwd) / "final.trees"
        if args.reuse_stock:
            data = json.loads((case / "result.json").read_text())
            if data["key"] != key:
                raise ValueError(f"Stock archive mismatch in {case}")
            if trees:
                source = case / "final.trees"
                if digest(source) != data["tree_sha256"]:
                    raise ValueError(f"Damaged tree archive in {case}")
                shutil.copyfile(source, tree)
            print("Reusing stock", case, flush=True)
            return subprocess.CompletedProcess(cmd, 0, data["stdout"], data["stderr"]), data["wall_s"]
        if case.exists():
            raise FileExistsError(f"Use --reuse-stock or choose a fresh directory for {case}")

    start = time.perf_counter()
    result = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, cwd=cwd)
    wall = time.perf_counter() - start
    if stock and args.save_stock and result.returncode == 0:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            data = dict(key=key, host=platform.node(), cpu=cmd[2], timestamp=time.time(),
                        stdout=result.stdout, stderr=result.stderr, wall_s=wall)
            if trees:
                shutil.copyfile(tree, Path(tmp) / "final.trees")
                data["tree_sha256"] = digest(tree)
            (Path(tmp) / "result.json").write_text(json.dumps(data, indent=2))
            Path(tmp).rename(case)
    return result, wall
