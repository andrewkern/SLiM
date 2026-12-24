"""Deterministic WF comparison plans. Safe to import without CUDA or tskit."""
from dataclasses import dataclass
from pathlib import Path

from check_wf_models import short_models
from sex_cases import cases as sex_cases
from spatial_cases import bounded_cases, spatial_cases
from wf_fuzz_models import (MULTI_DEMES, NONWF, RESIZE_PATHS, Case, benchmark_script, generate,
                            population_model, runtime_resize, two_populations)


SIZES = (1, 7, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 257, 511,
         512, 513, 1000, 1023, 1024, 1025, 10000, 16383, 16384, 100000)
HISTORIES = ("two", "mixed", "split")
SUITES = ("fast", "smoke", "standard", "demes", "full", "nonwf", "runtime", "spatial", "bounded", "sex")

# Short, distinct cases from the full sweep. One production-mode comparison
# per case keeps process startup bounded. Half exercise tree recording.
# (scenario, generator seed, case index, record)
FAST_CASES = (
    ("resident", 7301, 15, False),    # strong selection
    ("resident", 51719, 1, True),     # hotspots, ancestry without mutations
    ("resident", 51719, 35, True),    # mutation stacks
    ("resident", 51719, 36, False),   # high crossover rate
    ("resident", 51719, 38, False),   # forced fixations
    ("resident", 7301, 7, False),     # individual and population fitness scaling
    ("resident", 51719, 8, True),     # changing maps
    ("resident", 51719, 41, False),   # resizing and selfing
    ("resident", 7301, 26, True),     # remembered samples, frequent simplification
    ("two", 7301, 10, True),
    ("mixed", 7301, 6, False),
    ("split", 7301, 13, True),
)


@dataclass(frozen=True)
class Trial:
    scenario: str
    n: int
    master: int
    index: int
    case: Case
    padded: bool = False
    recordings: tuple = (False, True)
    spatial_path: str = ""
    sex_path: str = ""

    @property
    def name(self):
        return f"{self.scenario}-n{self.n}-s{self.master}-i{self.index}-t{self.case.ticks}"

    @property
    def is_nonwf(self):
        return self.scenario in NONWF or self.scenario == "bounded"

    @property
    def stock_script(self):
        if self.padded:
            return self.case.script.replace("doMutationRunExperiments=F", "doMutationRunExperiments=T")
        return self.case.script

    @property
    def archive(self):
        """Subdirectory used by the original, pre-suite stock archives."""
        if self.scenario in MULTI_DEMES or self.is_nonwf or self.sex_path or self.scenario in ("runtime", "fluctuating"):
            return None
        if self.scenario == "short":
            return "fuzz-short-06e1585c"
        if self.scenario == "benchmark":
            return "runs"
        if self.scenario in HISTORIES and self.case.ticks == 5000:
            return "fuzz-long-06e1585c"
        return "fuzz-06e1585c"

    def arguments(self, record):
        args = ["-s", str(self.case.seed)]
        if self.scenario != "fluctuating":
            args.extend(["-d", f"N={self.n}"])
        args.extend(["-d", f"RECORD={'T' if record else 'F'}"])
        for definition in self.case.defines:
            args.extend(["-d", definition])
        return args

    def modes(self, mode):
        if mode != "both":
            return (mode,)
        # The published short-chromosome and benchmark runs were audit-only.
        return ("audit",) if self.scenario in ("short", "benchmark") else ("fast", "audit")

    def records(self, record):
        if record is None:
            return self.recordings
        return (False, True) if record == "both" else (record == "on",)


def randomized(scenario, n, master, index, steps=140, recordings=(False, True)):
    if scenario == "resident":
        case = generate(master, index, n)
    elif scenario in HISTORIES:
        case = two_populations(master, index, n, scenario, steps)
    else:
        case = population_model(master, index, n, scenario, steps)
    return Trial(scenario, n, master, index, case, recordings=recordings)


def suite(name):
    """Each entry runs once per recording setting. Preserve the original seeds."""
    if name == "sex":
        for i, (scenario, n, path, spatial_path, case) in enumerate(sex_cases()):
            yield Trial(scenario, n, 73040, i, case, spatial_path=spatial_path, sex_path=path)
        return
    if name == "fast":
        for scenario, master, i, record in FAST_CASES:
            yield randomized(scenario, 1000, master, i, recordings=(record,))
        return
    if name in ("smoke", "standard"):
        # One binary suffices. Smoke covers dense recombination and all
        # migration histories. Standard adds every single-deme family.
        indices = (5,) if name == "smoke" else range(16)
        for i in indices:
            yield randomized("resident", 1000, 7301, i)
        for scenario in HISTORIES:
            for i in range(1 if name == "smoke" else 2):
                yield randomized(scenario, 1000, 7301, i)
        return
    if name == "runtime":
        for i, sizes in enumerate(RESIZE_PATHS):
            yield Trial("runtime", sizes[0], 7301, i, runtime_resize(i))
        # Seed 7301 first draws 21,680 diploids. This is a label for
        # filtering the suite. The Eidos script draws all sizes itself.
        script = Path(__file__).with_name("wf_fluctuating.slim").read_text()
        yield Trial("fluctuating", 21680, 7301, 0, Case("random_resize", 7301, 1, 48, script))
        for scenario in ("mixed", "four", "invalidate", "spatial"):
            yield randomized(scenario, 1000, 7301, 0)
        return
    if name in ("spatial", "bounded"):
        models, master = (spatial_cases, 64920) if name == "spatial" else (bounded_cases, 84000)
        for i, (n, path, case) in enumerate(models()):
            yield Trial(name, n, master, i, case, spatial_path=path)
        return
    if name == "nonwf":
        for i in range(4):
            yield randomized("nonwf", 1000, 7301, i)
        for i in range(2):
            yield randomized("spatial", 1000, 7301, i)
        return
    if name == "demes":
        for scenario in MULTI_DEMES:
            for i in range(2):
                yield randomized(scenario, 1000, 7301, i)
        return
    if name != "full":
        raise ValueError(f"Unknown suite {name}")

    # The initial sweep covers array, tile and sampling-table boundaries.
    # A second set of independently generated cases revisits selected sizes.
    first = {n: 16 for n in SIZES}
    first.update({100: 48, 1000: 32, 10000: 24})
    second = {33: 32, 100: 64, 1000: 48, 1025: 32}
    for master, counts in ((7301, first), (51719, second)):
        for n, count in counts.items():
            for i in range(count):
                yield randomized("resident", n, master, i)
    for scenario in HISTORIES:
        for n, steps, count in ((1000, 140, 16), (10000, 140, 12 if scenario == "mixed" else 8),
                                (1000, 5000, 2)):
            for i in range(count):
                yield randomized(scenario, n, 7301, i, steps)
    for n, seeds in ((100, range(631, 635)), (1000, (619,))):
        for seed in seeds:
            for i, (family, script, padded) in enumerate(short_models()):
                yield Trial("short", n, seed, i, Case(family, seed, 10, 159, script), padded)
    for n in (10000, 100000):
        for seed in (41, 42):
            yield Trial("benchmark", n, seed, 0, Case("benchmark", seed, 2, 5000, benchmark_script(5000)))
    yield from suite("demes")
    for scenario in MULTI_DEMES:
        yield randomized(scenario, 10000, 7301, 0)
