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

    # Append new cases so the existing stock archive keeps its seed sequence.
    extra_deme = """
1 early() {
    sim.addSubpop("p7", 317, sexRatio=0.35);
    p1.setMigrationRates(p7, 0.10);
    p7.setMigrationRates(p1, 0.25);
}
"""
    growth = """
function (void)dbg(string$ s, [integer$ debug_level = 2]) {
    if (verbosity >= debug_level) { catn(community.tick + ": " + s); }
}
20:85 late() {
    dbg(self.source);
    gx = community.tick - 19;
    size = asInteger(round(317 * exp(0.019 * gx)));
    p7.setSubpopulationSize(size);
    p1.setSubpopulationSize(500 - 5 * gx);
}
"""

    def demographic(name, path, *, n=221, steps=103, extra="", changes=(), defines=()):
        probes = """for (p in sim.subpopulations) {
        catn(c(p.id, p.individualCount, p.firstMaleIndex));
        catn(p.individuals.migrant);
        catn(p.individuals.sex);
    }
    sim.outputFull();"""
        return case(name, n, path, steps=steps, extra=extra_deme + extra,
                    changes=(("sim.outputFull();", probes), *changes),
                    defines=("NEUTRAL=T", "MU=0.", "MALE_FRACTION=0.54", *defines))

    yield demographic("deme_migration", "demes")
    yield demographic("deme_zero_crossover", "demes", defines=("RR=0.",))
    yield demographic("deme_rare_rejections", "demes", n=50003, steps=36,
                      changes=(("Interval=11", "Interval=71"),))
    yield demographic("deme_dense", "demes", defines=("RR=1.5e-6",), extra="""
1 early() {
    sim.addSubpop("p3", 173);
    p3.setMigrationRates(c(p7, p1), c(0.35, 0.65));
    p7.setMigrationRates(p1, 1.0);
}
""")
    yield demographic("deme_growth", "growth", extra=growth, defines=("verbosity=2",))
    yield demographic("deme_early_growth", "growth", extra="""
18:84 first() { p1.setSubpopulationSize(community.tick * 9); }
15:85 early() { p7.setSubpopulationSize(950 - community.tick * 11); }
""", changes=(("Interval=11", "Interval=1"),))
    yield demographic("deme_map_growth", "growth", extra=growth, defines=("verbosity=0",),
                      changes=(("Interval=11", "Interval=97"), ("initializeRecombinationRate(RR);",
                                "initializeRecombinationRate(c(0., 2e-8, 5e-9), c(3000, 99990, 999999));")))
    yield demographic("deme_split_pulse", "deme_resume", extra="""
23 late() {
    sim.addSubpopSplit("p3", 231, p7);
    p3.setMigrationRates(c(p1, p7), c(0.35, 0.65));
}
24 late() { p3.setMigrationRates(c(p1, p7), c(0., 0.)); }
47 late() { p7.setSubpopulationSize(0); }
51 early() { p1.setSexRatio(0.17); }
63 late() { catn(p1.individuals.migrant); catn(rdunif(13, max=12345)); }
""")
    # The name of a logging helper is insufficient to bypass a boundary.
    yield demographic("deme_live_helper", "deme_resume", extra=growth.replace(
        "if (verbosity >= debug_level)", "if (any(p7.individuals.migrant))"))
    yield case("deme_forward_mutations", 223, "fallback", defines=("NEUTRAL=T",), extra=extra_deme)
    yield demographic("deme_adaptive", "demes", steps=271,
                      changes=(("initializeSLiMOptions(doMutationRunExperiments=F);", ""),))
    yield case("deme_isolated", 131, "isolated", defines=("NEUTRAL=T", "MU=0."),
               extra='\n1 early() { sim.addSubpop("p8", 129); }\n')
    yield case("deme_single_growth", 350, "isolated_growth", defines=("NEUTRAL=T", "MU=0."),
               changes=(("initializeSLiMOptions(doMutationRunExperiments=F);", ""),),
               extra="\n15:85 late() { p1.setSubpopulationSize(p1.individualCount + 3); }\n")
    yield demographic("deme_remember", "deme_resume", extra="""
19 late() { if (RECORD) sim.treeSeqRememberIndividuals(p7.individuals[0:5]); }
33 early() { p1.setSexRatio(0.75); }
45 late() { catn(p7.individuals.migrant); }
""")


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


def wf_coverage(trial, result, stderr, record):
    path = trial.sex_path
    steps = result["steps"]
    # The last WF_LOOP report precedes the final first() observation.
    # A terminal reproduction can add a separate interval at shutdown.
    measured = stderr.rpartition("WF_LOOP ")[0] or stderr
    intervals = [tuple(map(int, row)) for row in
                 re.findall(r"^WF_RESTORE (\d+) (\d+) (\d+) ([01])$", measured, re.M)]
    if path == "fallback":
        return "Unexpected resident WF steps" if steps or intervals else ""
    if path == "observed":
        return "Bypassed a live late() observation" if result["longest"] > 1 else ""
    if not steps or sum(r[1] for r in intervals) != steps or any(r[2] <= 0 for r in intervals):
        return f"Incomplete separate-sex WF coverage for {steps} steps, intervals {intervals}"
    if path == "resume" and result["entries"] < 3:
        return "Expected WF re-entry after size and sex ratio changes"
    if path in ("demes", "growth", "isolated", "isolated_growth", "deme_resume"):
        totals = re.findall(r"^WF_DEMES (\d+) (\d+) (\d+) (\d+)$", stderr, re.M)
        if len(totals) != 1:
            return "Missing demographic completion counters"
        done, resized, migrating, births = map(int, totals[0])
        if done not in (steps, steps + 1) or births < 2 * done:
            return f"Inconsistent demographic coverage {totals}"
        if path == "deme_resume":
            if len(intervals) < 3 or not migrating:
                return "Expected demographic handoffs at script observations"
            if trial.case.family == "deme_live_helper" and len(intervals) != 67:
                return "Expected a handoff for every call to the live logging helper"
        elif (steps != trial.case.ticks or len(intervals) != 1 or
              migrating != (0 if path.startswith("isolated") else done) or
              (resized < 60 if path.endswith("growth") else resized != 0)):
            return f"Expected uninterrupted demographic reproduction, saw {intervals} and {totals}"
        elif record:
            interval = int(re.search(r"simplificationInterval=(\d+)", trial.case.script)[1])
            if result["resident_simplified"] != steps // interval:
                return "Expected every scheduled demographic simplification to stay resident"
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
