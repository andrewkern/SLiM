"""Deterministic WF and overlapping-generation scenarios with separate sexes."""
import math
from pathlib import Path
import re

from wf_fuzz_models import Case

DISTANCE_PROBE = "dispersal_distances"
DEVIATIONS = (0.002, 0.008)
DISTANCE_FIELDS = ("daughters", "sons", "daughter_rms", "son_rms")


def cases():
    """Yield scenario, size, expected WF or draw path, spatial path and case."""
    root = Path(__file__).parent
    wf = (root / "wf_sexual.slim").read_text()
    spatial = (root / "nonwf_sexual.slim").read_text()
    seed = 73040

    def case(name, n, path, *, steps=103, spatial_path="", defines=(), changes=(), extra=""):
        nonlocal seed
        seed += 1
        script = spatial if spatial_path else wf
        for before, after in changes:
            if script.count(before) != 1:
                raise ValueError(f"{name} needs one occurrence of {before!r}")
            script = script.replace(before, after)
        end = steps if spatial_path else steps + 1
        model = Case(name, seed, 5, steps, script + extra, (f"FINAL_TICK={end}", *defines))
        return ("spatial" if spatial_path else "sexual"), n, path, spatial_path, model

    # Cover singleton and unequal parent tables, both sides of alias
    # construction thresholds and non-multiple-of-warp cohort sizes.
    yield case("weighted_pair", 2, "weighted")
    yield case("weighted_one_mother", 257, "weighted", defines=("MALE_FRACTION=0.996",))
    yield case("weighted_one_father", 257, "weighted", defines=("MALE_FRACTION=0.004",))
    yield case("weighted_unequal", 4097, "weighted", defines=("MALE_FRACTION=0.31",))
    yield case("weighted_dense", 509, "weighted", defines=("MU=7e-8", "RR=5e-7"))
    yield case("uniform_no_edits", 127, "uniform", defines=("NEUTRAL=T", "MU=0.", "RR=0."))
    yield case("uniform_mutations", 1025, "uniform", defines=("NEUTRAL=T", "MALE_FRACTION=0.69"))
    yield case("uniform_dense", 321, "uniform", defines=("NEUTRAL=T", "MU=7e-8", "RR=8e-7"))
    # The high draw count exercises PCG32 interval rejections and their
    # effect on both the later parent stream and final rdunif() probe.
    yield case("uniform_large", 65537, "uniform", steps=17,
               defines=("NEUTRAL=T", "MU=0.", "MALE_FRACTION=0.37"))
    transitions = """
23 early() { p1.setSexRatio(0.27); }
44 early() { p1.setSubpopulationSize(N+42); }
58 late() { p1.setSexRatio(0.63); }
69 first() { catn(p1.individuals.sex); catn(rdunif(27, max=1000003)); }
77 early() { p1.setSubpopulationSize(N); }
"""
    yield case("weighted_resizes", 301, "resume", extra=transitions)
    yield case("uniform_resizes", 251, "resume", defines=("NEUTRAL=T",), extra=transitions)
    yield case("adaptive_runs", 521, "adaptive",
               changes=(("initializeSLiMOptions(doMutationRunExperiments=F);", ""),))
    yield case("active_late_guard", 127, "observed", defines=("LEVEL=3",))
    yield case("late_else", 131, "observed",
               changes=(("catn(p1.individuals.sex);", "catn(7); else catn(p1.individuals.sex);"),))
    yield case("sex_specific_maps", 189, "fallback", changes=(
        ("initializeRecombinationRate(RR);", 'initializeRecombinationRate(RR, sex="F");\n'
         '    initializeRecombinationRate(RR * 2, sex="M");'),))
    yield case("sex_specific_clones", 261, "fallback", extra="\n1 early() { p1.setCloningRate(c(0.1, 0.2)); }\n")
    yield case("x_chromosome", 251, "fallback", changes=(
        ("initializeGenomicElement(g1, 0, 999999);", 'initializeChromosome(1, 1000000, type="X");\n'
         '    initializeGenomicElement(g1);'),))

    # The same loop is used whether daughters or sons travel farther.
    def xy(name, n=317, *, path="sparse", spatial_path="resident", **kwargs):
        return case(name, n, path, spatial_path=spatial_path, **kwargs)

    assignment = 'sigma = (offspring.sex == "F") ? DAUGHTER_SD else SON_SD;'
    yield xy("daughters_near", 1001)
    yield xy("sons_near", 1025, defines=("SON_SD=0.004", "DAUGHTER_SD=0.1", "MATE_RADIUS=0.045"))
    yield xy("daughters_at_mother", 511, defines=("DAUGHTER_SD=0.0",))
    yield xy("equal_distance", defines=("DAUGHTER_SD=0.05", "SON_SD=0.05"))
    yield xy("inline_sex", changes=((assignment, ""), ("rnorm(2, 0.0, sigma)",
             'rnorm(2, 0.0, (offspring.sex == "M") ? RADIUS / 8 else RADIUS / 3)')))
    yield xy("ordered_females", path="ordered", changes=(
        ("doMutationRunExperiments=F", "doMutationRunExperiments=F, randomizeCallbacks=F"),))
    yield xy("dense_sex", path="dense", defines=("MU=7e-8", "RR=1.2e-7"))
    yield xy("unbalanced_sex", changes=(('sim.addSubpop("p1", N);', 'sim.addSubpop("p1", N, sexRatio=0.2);'),))
    yield xy("sex_reentry", spatial_path="resume", extra="""
38 late() {
    catn(p1.individuals.sex);
    catn(format("%.17g", p1.individuals.spatialPosition));
    p1.individuals.setSpatialPosition(p1.pointUniform(p1.individualCount));
}
61 first() { catn(p1.individuals.age); catn(p1.firstMaleIndex); }
""")
    # Unrecognized conditions, including a test of the mother instead
    # of the child, must never acquire the child's sex semantics.
    yield xy("maternal_sex", path="fallback", spatial_path="fallback",
             changes=(("offspring.sex", "individual.sex"),))
    yield xy("age_constrained", path="fallback", spatial_path="fallback", changes=(
        ('i2.setConstraints("exerter", sex="M");', 'i2.setConstraints("exerter", sex="M", maxAge=10);'),))
    yield xy("coincident_sons", 1001, spatial_path="ties", defines=("SON_SD=0.0",))
    # Keep every mother, father and child alive. Otherwise selection
    # and crowding could bias a measurement of the birth distribution.
    yield xy(DISTANCE_PROBE, 10001, steps=2, defines=("MU=0.", "RR=0.",
             f"DAUGHTER_SD={DEVIATIONS[0]}", f"SON_SD={DEVIATIONS[1]}"),
             changes=(('defineConstant("RADIUS",', 'defineConstant("CAPACITY", N * 10000.);\n'
                       '    defineConstant("RADIUS",'),
                      ("fitnessScaling = N / density", "fitnessScaling = CAPACITY / density")))


def distances(path, founders):
    """Use the living parent links to recover the two Gaussian scales."""
    import tskit

    individuals = list(tskit.load(path).individuals())
    counts, squares = [0, 0], [0., 0.]
    mothers = set()
    for child in individuals:
        if child.metadata["age"]:
            continue
        if len(child.parents) != 2 or min(child.parents) < 0:
            raise ValueError("Missing living parents in the dispersal probe")
        mother, father = (individuals[i] for i in child.parents)
        if (mother.metadata["sex"], father.metadata["sex"]) != (0, 1) or mother.id in mothers:
            raise ValueError("Expected a female followed by a male, at most one birth per mother")
        mothers.add(mother.id)
        sex = child.metadata["sex"]
        counts[sex] += 1
        for axis in (0, 1):
            delta = child.location[axis] - mother.location[axis]
            squares[sex] += (delta - round(delta)) ** 2
    if len(individuals) != founders + sum(counts) or min(counts) < 1000:
        raise ValueError("Dispersal probe requires both sexes and all founders to survive")
    rms = [math.sqrt(s / (2 * n)) for s, n in zip(squares, counts)]
    if any(not math.isclose(x, sd, rel_tol=0.06) for x, sd in zip(rms, DEVIATIONS)):
        raise ValueError(f"Unexpected per-axis RMS for daughters and sons {rms}")
    return dict(zip(DISTANCE_FIELDS, counts + rms))


def check_censuses(stdout):
    """Check stock's actual sex partition in each full census independently."""
    boundaries = re.findall(r"^FEMALES (\d+)$", stdout, re.M)
    groups = re.findall(r"^Individuals:\n((?:p1:i\d+ [FM] .*\n)+)", stdout, re.M)
    if not groups or len(boundaries) != len(groups):
        raise ValueError("Missing separate-sex population output")
    for boundary, group in zip(boundaries, groups):
        sexes = "".join(re.findall(r"^p1:i\d+ ([FM]) ", group, re.M))
        n = int(boundary)
        if not 0 < n < len(sexes) or sexes != "F" * n + "M" * (len(sexes) - n):
            raise ValueError("Incorrect female/male boundary")


def wf_coverage(trial, result, stderr):
    path = trial.sex_path
    steps = result["steps"]
    intervals = [tuple(map(int, row)) for row in
                 re.findall(r"^WF_RESTORE (\d+) (\d+) (\d+) ([01])$", stderr, re.M)]
    if path == "fallback":
        return "Unexpected resident WF steps" if steps or intervals else ""
    if path == "observed":
        return "Bypassed a live late() observation" if result["longest"] > 1 else ""
    if not steps or sum(r[1] for r in intervals) != steps or any(r[2] <= 0 for r in intervals):
        return f"Incomplete separate-sex WF coverage for {steps} steps, intervals {intervals}"
    if path == "resume" and result["entries"] < 3:
        return "Expected WF re-entry after size and sex ratio changes"
    if path in ("weighted", "uniform"):
        expected = trial.case.ticks - int(path == "weighted")
        if steps != expected or len(intervals) != 1 or intervals[0][3] != int(path == "uniform"):
            return f"Expected {expected} {path} steps in one interval, saw {intervals}"
        totals = re.findall(r"^WF_SEX (\d+) (\d+)$", stderr, re.M)
        if len(totals) != 1:
            return "Missing separate-sex completion counters"
        weighted, uniform = map(int, totals[0])
        # A first() observation precedes reproduction in the terminal
        # tick. A neutral generation can still run after that observation.
        if ((path == "weighted" and (weighted != steps or uniform)) or
                (path == "uniform" and (weighted or uniform not in (steps, steps + 1)))):
            return f"Unexpected weighted and uniform generation totals {totals}"
    return ""


def spatial_coverage(trial, mode, steps, restored, stderr):
    rows = [tuple(map(int, row)) for row in
            re.findall(r"^SPATIAL_SEX (\d+) (\d+) (\d+) (\d+) ([01]) ([01])$", stderr, re.M)]
    if [r[0] for r in rows] != steps:
        return "Missing separate-sex reproduction diagnostics"
    if trial.spatial_path == "ties" and (not re.search(r"^SPATIAL_TIES \d+ [1-9]", stderr, re.M) or
                                         len(steps) != trial.case.ticks - 1 or
                                         any(t < trial.case.ticks for t in restored)):
        return "Expected stock tie resolution without leaving the spatial loop"
    # The benchmark can grow beyond the sparse draw limit within a run.
    sizes = {int(t): int(n) for t, n in re.findall(r"^SPATIAL_STEP (\d+) (\d+) ", stderr, re.M)}
    for tick, mothers, daughters, survivors, draws, order in rows:
        if daughters > mothers or survivors > mothers + daughters:
            return f"Inconsistent female counts at tick {tick}"
        sparse = int(mode == "fast" and trial.sex_path != "dense" and sizes.get(tick, trial.n) < (1 << 22))
        shuffled = int(sparse and trial.sex_path != "ordered")
        if (draws, order) != (sparse, shuffled):
            return f"Unexpected GPU draw or shuffle path at tick {tick}"
    return ""
