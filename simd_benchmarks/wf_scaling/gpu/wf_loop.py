"""Run a serial slim_gpu benchmark binary with the WF and spatial nonWF loops enabled."""
import argparse
import os
import re
from typing import NamedTuple


BASE_FLAGS = ("", "_PERSIST", "_TALLY", "_FILTER", "_MAP", "_PARENTS", "_TOKENS",
              "_EDITS", "_FLAT", "_RESIDENT_EDITS", "_STRIPED", "_DIRECT", "_PACKED",
              "_WIDE", "_OVERLAP")
LOOP_FLAGS = ("_LOOP", "_TREES", "_PRUNE", "_COMPACT", "_SIMPLIFY", "_WINDOW", "_SPATIAL")


def environment(*, check=False, check_trees=False, depth=None, trace_batches=False, tree_timing=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
    env.update({"SLIM_GPU" + flag: "1" for flag in BASE_FLAGS + LOOP_FLAGS})
    if check:
        env["SLIM_GPU_CHECK_LOOP"] = "1"
    if trace_batches:
        env["SLIM_GPU_TRACE_BATCHES"] = "1"
    if tree_timing:
        env["SLIM_GPU_TREE_TIMING"] = "1"
    if check_trees:
        env["SLIM_GPU_CHECK_TREES"] = "1"
    if depth is not None:
        env["SLIM_GPU_LOOP_DEPTH"] = str(depth)
    return env


class Report(NamedTuple):
    resident_steps: int
    entries_to_loop: int
    longest_residency: int
    seed_fitness_batches: int
    resident_fitness_batches: int
    serial_alias: int
    verified_generations: int
    registry_drains: int
    max_pending: int
    fixations: int
    rng_spans: int
    other_tallies: int
    other_parents: int
    graph_launches: int
    longest_graph: int


def report(stderr):
    rows = re.findall(r"^WF_LOOP (.+)$", stderr, re.M)
    if not rows:
        raise ValueError("No resident WF report before first(). Check build flags and model eligibility.")
    return Report(*map(int, rows[-1].split()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-loop", action="store_true", help="audit RNG, parent tables and registry")
    parser.add_argument("--check-trees", action="store_true", help="compare each simplification with tskit")
    parser.add_argument("--trace-batches", action="store_true",
                        help="report cohort sizes and the number of phenotypes recalculated on CUDA")
    parser.add_argument("--tree-timing", action="store_true",
                        help="write generation and tree stage times to standard error")
    parser.add_argument("--loop-depth", type=int, choices=range(1, 11))
    parser.add_argument("binary", help="path to the slim_gpu executable")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="options and script passed directly to SLiM")
    args = parser.parse_args()
    os.execvpe(args.binary, [args.binary, *args.args],
               environment(check=args.check_loop, check_trees=args.check_trees, depth=args.loop_depth,
                           trace_batches=args.trace_batches, tree_timing=args.tree_timing))
