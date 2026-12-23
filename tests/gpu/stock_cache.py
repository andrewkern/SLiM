"""Opt-in stock process archive. Reuse is strict to avoid mixing timing cohorts."""
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def add_options(parser, *, incremental=False):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-stock", type=Path, help="archive new stock runs in this directory")
    group.add_argument("--reuse-stock", type=Path, help="require matching archived stock runs")
    if incremental:
        group.add_argument("--stock-cache", type=Path, help="reuse matching stock runs and save missing ones")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def archive_key(key):
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def run(args, cmd, script, env, *, stock, cwd=None, trees=False, snapshot=None, rep=None,
        timeout=None, legacy=None, complete=None, extra_trees=()):
    cache = getattr(args, "stock_cache", None)
    directory = args.save_stock or args.reuse_stock or cache
    if stock and directory:
        key = dict(binary=digest(cmd[3]), arguments=cmd[4:], script=script, rep=rep, trees=trees)
        if trees and extra_trees:
            key["extra_trees"] = list(extra_trees)
        if snapshot:
            key["snapshot"] = digest(snapshot)
            key["arguments"] = [f"FILE='{snapshot.name}'" if a.startswith("FILE=") else a
                                for a in key["arguments"]]
        case = directory / archive_key(key)
        # Earlier WF campaigns split the archive by benchmark. New entries
        # use a single directory, but an existing reference stays reusable.
        if legacy and not args.save_stock and not case.exists():
            previous = directory / legacy / case.name
            if previous.exists():
                case = previous
        if trees:
            tree = Path(cwd) / "final.trees"
        if args.reuse_stock or (cache and case.exists()):
            data = json.loads((case / "result.json").read_text())
            if not isinstance(data, dict) or data.get("key") != key:
                raise ValueError(f"Stock archive mismatch in {case}")
            if not all(isinstance(data.get(field), str) for field in ("stdout", "stderr")) or "wall_s" not in data:
                raise ValueError(f"Incomplete stock archive in {case}")
            if "stdout_sha256" in data and hashlib.sha256(data["stdout"].encode()).hexdigest() != data["stdout_sha256"]:
                raise ValueError(f"Damaged stock output in {case}")
            if trees:
                source = case / "final.trees"
                if digest(source) != data.get("tree_sha256"):
                    raise ValueError(f"Damaged tree archive in {case}")
                shutil.copyfile(source, tree)
                for name in extra_trees:
                    if digest(case / name) != data.get("extra_sha256", {}).get(name):
                        raise ValueError(f"Damaged tree archive {name} in {case}")
                    shutil.copyfile(case / name, Path(cwd) / name)
            print("Reusing stock", case, flush=True)
            return subprocess.CompletedProcess(cmd, 0, data["stdout"], data["stderr"]), data["wall_s"]
        if case.exists():
            raise FileExistsError(f"Use --reuse-stock or choose a fresh directory for {case}")

    start = time.perf_counter()
    result = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, cwd=cwd, timeout=timeout)
    wall = time.perf_counter() - start
    if (stock and (args.save_stock or cache) and result.returncode == 0 and
            (not trees or tree.is_file()) and (complete is None or complete(result))):
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            data = dict(key=key, host=platform.node(), cpu=cmd[2], timestamp=time.time(),
                        stdout=result.stdout, stderr=result.stderr, wall_s=wall,
                        stdout_sha256=hashlib.sha256(result.stdout.encode()).hexdigest())
            if trees:
                shutil.copyfile(tree, Path(tmp) / "final.trees")
                data["tree_sha256"] = digest(tree)
                for name in extra_trees:
                    source = Path(cwd) / name
                    shutil.copyfile(source, Path(tmp) / name)
                    data.setdefault("extra_sha256", {})[name] = digest(source)
            (Path(tmp) / "result.json").write_text(json.dumps(data, indent=2))
            Path(tmp).rename(case)
    return result, wall
