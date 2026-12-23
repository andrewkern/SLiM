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
    yield case("deme_forward_mutations", 223, "demes", defines=("NEUTRAL=T",), extra=extra_deme)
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

    def selected(name, *, n=221, steps=103, path="selected_demes", defines=(), changes=(),
                 start=extra_deme, extra=""):
        probes = """for (p in sim.subpopulations) {
        catn(c(p.id, p.individualCount, p.firstMaleIndex));
        catn(p.individuals.migrant);
        catn(p.individuals.sex);
        catn(format("%.17g", p.cachedFitness(NULL)));
        catn(sim.mutationCounts(p));
    }
    catn(sim.mutations.subpopID);
    sim.outputFull();"""
        return case(name, n, path, steps=steps, defines=("MALE_FRACTION=0.54", *defines),
                    changes=(("sim.outputFull();", probes), *changes), extra=start + extra)

    yield selected("deme_selected")
    # Declaring a selected mutation type changes the parent RNG even
    # when the mutation rate is zero and all individuals have fitness 1.
    yield selected("deme_selected_zero", defines=("MU=0.", "RR=0."))
    yield selected("deme_selected_dense", defines=("MU=7e-8", "RR=8e-7"), extra="""
1 early() {
    sim.addSubpop("p3", 173);
    p3.setMigrationRates(c(p7, p1), c(0.35, 0.65));
    p7.setMigrationRates(p1, 1.0);
}
""")
    # Total N does not change. Both parent offsets and sex boundaries do.
    yield selected("deme_selected_growth", path="selected_growth", extra="""
15:99 late() {
    p7.setSubpopulationSize(101 + 3 * community.tick);
    p1.setSubpopulationSize(437 - 3 * community.tick);
}
""")
    yield selected("deme_selected_stack", n=19, defines=("MU=0.001",),
                   changes=(("999999", "9"),))
    yield selected("deme_selected_cloning", path="fallback",
                   extra="1 early() { p7.setCloningRate(c(0.2, 0.1)); }\n")
    # A split in late() uses the previous parent sampler with the new
    # individuals. Strong selection makes an off-by-one generation visible.
    split = """
40 late() {
    sim.addSubpopSplit("p6", 317, p1);
    p6.setMigrationRates(p1, 0.125);
    catn(sim.mutationCounts(p6));
}
"""
    strong = (('"g", -0.02, 0.25', '"f", -0.9'),)
    yield selected("deme_selected_split", path="selected_split", defines=("MU=1e-7",),
                   changes=strong, extra=split)
    yield selected("deme_selected_first_split", path="selected_split", defines=("MU=1e-7",),
                   changes=strong, start="", extra=split)
    yield selected("deme_selected_adaptive", path="selected_split", steps=311, defines=("MU=1e-7",),
                   changes=(*strong, ("initializeSLiMOptions(doMutationRunExperiments=F);", ""),
                            ("simplificationInterval=11", "")),
                   extra="15:39 late() { p1.setSubpopulationSize(community.tick * 13); }\n" + split + """
78 late() { if (RECORD) sim.treeSeqRememberIndividuals(p7.individuals[0:4]); }
98 early() { p1.setSexRatio(0.75); }
""")
    # Mix a one-parent sampler with larger tables in the same CUDA grid.
    yield selected("deme_selected_uneven", n=4097, steps=43,
                   start=extra_deme.replace("317, sexRatio=0.35", "2, sexRatio=0.5"))
    # A neutral element type declared outside the active interval and
    # a zero-weight neutral type in the selected interval, as in stdpopsim.
    yield selected("deme_selected_unused_type", changes=(
        ('initializeMutationType("m1",', 'initializeMutationType("m8", 0.5, "f", 0.);\n'
         '    initializeGenomicElementType("g8", m8, 1.);\n    initializeMutationType("m1",'),
        ("c(0.7, 0.3)", "c(0., 0.7)")))
    yield case("deme_forward_growth", 223, "growth", extra=extra_deme + growth,
               defines=("NEUTRAL=T", "verbosity=0", "MALE_FRACTION=0.54"),
               changes=(("Interval=11", "Interval=1"),))
    # One-generation admixture pulse, then scalar updates in both stages.
    # No population reads are needed between these reproductions.
    rates = """
1 early() { sim.addSubpop("p3", 109); }
20 late() { p3.setMigrationRates(c(p1, p7), c(0.35, 0.65)); }
21 late() { p3.setMigrationRates(1, 0); p3.setMigrationRates(7, 0); }
37 first() { p7.setMigrationRates(p1, 0.); }
53 early() { p3.setMigrationRates(7, 0.09); }
"""
    yield selected("deme_selected_rates", extra=rates)
    yield demographic("deme_neutral_rates", "demes", extra=rates)
    # Observing migrants inside a rate expression must force a handoff.
    yield demographic("deme_rates_observed", "deme_resume", extra="""
23 late() { p7.setMigrationRates(p1, mean(p1.individuals.migrant)); }
41 early() { p1.setMigrationRates(7, mean(p7.individuals.migrant)); }
""")
    # Hit both sides of the dense checkpoint threshold. With chromosome
    # 21 rates, long selected runs also exercise warp-wide compaction.
    yield selected("deme_selected_intermediate", defines=("MU=1.7e-7", "RR=1.6e-7"))
    yield selected("deme_selected_chr21", n=127, steps=191, extra=rates,
                   defines=("MU=1.645e-8", "RR=1.724434082825555e-8"),
                   changes=(("initializeGenomicElement(g1, 0, 999999);",
                             "initializeGenomicElement(g1, 0, 46709982);"),
                            ("c(0.7, 0.3)", "c(0., 1.)"),
                            ('"g", -0.02, 0.25', '"g", -0.013148327678138633, 0.186')))
    # At a late export the final cohort is still a packed window.
    # Keep comparing the resulting tables, then continue recording after
    # the export to exercise the next tskit append and simplification.
    yield demographic("deme_neutral_chr21", "deme_resume", n=317, steps=179,
                      defines=("RR=1.724434082825555e-8",),
                      changes=(("initializeGenomicElement(g1, 0, 999999);",
                                "initializeGenomicElement(g1, 0, 46709982);"),
                               ("Interval=11", "Interval=37")), extra="""
51 late() {
    sim.addSubpopSplit("p3", 159, p7);
    p3.setMigrationRates(c(p1, p7), c(0.25, 0.75));
}
71 late() {
    catn(p7.individuals.migrant);
    if (RECORD) {
        sim.treeSeqRememberIndividuals(p3.individuals[0:3]);
        sim.treeSeqOutput("middle.trees");
    }
}
112 late() { catn(sim.subpopulations.individualCount); }
""")
    # Small mixed-sex demes fix multiple alleles in the same generation.
    # Compare the registry, substitutions, retained states and both RNGs.
    yield selected("deme_selected_fixations", n=13, steps=151,
                   start=extra_deme.replace("317, sexRatio=0.35", "15, sexRatio=0.35"),
                   defines=("MU=4e-7", "RR=3e-7"), changes=(
                       ('"g", -0.02, 0.25', '"f", 0.08'),))
    # A split with an odd base node ID must flip the parental strand
    # in cohort coordinates. Repeated breakpoints also occur here.
    seed = 81423
    yield case("deme_neutral_odd_split", 283, "deme_resume", steps=291,
               defines=("NEUTRAL=T", "MU=0.", "RR=0.0032083333333333334", "MALE_FRACTION=0.45"),
               changes=(("Interval=11", "Interval=32"),
                        ("initializeGenomicElement(g1, 0, 999999);", "initializeGenomicElement(g1, 0, 96);"),
                        ('sim.addSubpop("p1", N, sexRatio=MALE_FRACTION);',
                         'sim.addSubpop("p5", N, sexRatio=MALE_FRACTION); sim.addSubpop("p1", 51);\n'
                         '    p5.setMigrationRates(p1, 0.12); p1.setMigrationRates(p5, 0.08);'),
                        ('if (RECORD) sim.treeSeqOutput("final.trees");', '')),
               extra="""
2:52 late() { p5.setSubpopulationSize(239+community.tick); }
53 late() {
    sim.addSubpopSplit("p9", 91, p1);
    p9.setMigrationRates(p1, 0.55);
}
70 late() { p5.setMigrationRates(p1, 0.01); }
291 late() {
    catn(runif(20));
    catn(rdunif(20,3,99));
    catn(sim.subpopulations.individuals.migrant);
    if (RECORD) sim.treeSeqOutput("final.trees");
}
""")

    # A split without a genotype observation can clone device ranges.
    # A short map also exercises duplicate draws and stacked positions.
    yield selected("deme_selected_device_split", n=171, steps=133,
                   defines=("MU=0.003", "RR=0.0025"),
                   changes=(("999999", "256"), ('"g", -0.02, 0.25', '"g", -0.001, 1.15')),
                   extra="""
40 late() {
    branch = sim.addSubpopSplit(9, 159, 7);
    branch.name = 'Branch';
    p9.setMigrationRates(c(p1, p7), c(0.125, 0.175));
}
91 late() {
    sim.addSubpopSplit("p12", 95, p9);
    p12.setMigrationRates(p7, 0.3);
}
""")

    # Long, mixed runs with inherited stacks. The population is large
    # enough for the carrier sample, and many children have no edits.
    yield selected("deme_selected_long_runs", n=4013, steps=111,
                   defines=("MU=0.0018", "RR=0.00072"),
                   changes=(("999999", "1020"), ("Interval=11", "Interval=51"),
                            ('"g", -0.02, 0.25', '"g", -0.0001, 0.5')))
    # Preserve the unsimplified prefix across the first split for a raw
    # export. At the next split the ordinary simplifier can prune it.
    yield demographic("deme_neutral_split_prefix", "deme_resume", n=661, steps=209,
                      defines=("RR=8.1e-7",), changes=(("Interval=11", "Interval=97"),),
                      extra="""
61 late() {
    sim.addSubpopSplit("p3", 147, p7);
    p3.setMigrationRates(p1, 0.2);
}
65 late() { if (RECORD) sim.treeSeqOutput("middle.trees", simplify=F); }
152 late() {
    sim.addSubpopSplit("p9", 103, p3);
    p9.setMigrationRates(p7, 0.15);
}
""")

    # A nearly empty first launch followed by growth can reallocate the
    # record window while earlier generations still await graph dispatch.
    small = extra_deme.replace("317, sexRatio=0.35", "104, sexRatio=0.5")
    yield selected("deme_selected_queued_growth", n=101, steps=94, start=small,
                   defines=("MU=1.67e-8", "RR=1.67e-8"),
                   changes=(("999999", "46709982"), ("Interval=11", "Interval=256"),
                            ("c(0.7, 0.3)", "c(0., 1.)")),
                   extra="20:48 late() { p1.setSubpopulationSize(community.tick + 101); }\n")

    # After the normal full census, run a second interval with a terminal
    # sample and a helper as in stdpopsim. Reading mutations in that helper
    # requires a full handoff, even if the value only appears in metadata.
    for name, metadata in (("deme_selected_export", ""),
                           ("deme_selected_export_read", ', metadata=Dictionary("n", size(sim.mutations))')):
        yield selected(name, n=101, steps=94, start=small, defines=("MU=0.0025", "RR=0.002"),
                       changes=(("999999", "256"), ("Interval=11", "Interval=256"),
                                ('    if (RECORD) sim.treeSeqOutput("final.trees");\n', ''),
                                ("sim.simulationFinished();", "if (!RECORD) sim.simulationFinished();")),
                       extra=f"""
function (void)finishRun(void) {{
    sim.treeSeqOutput("final.trees"{metadata});
    sim.simulationFinished();
}}
(FINAL_TICK+96) late() {{
    group = p1.sampleIndividuals(3);
    sim.treeSeqRememberIndividuals(group);
}}
(FINAL_TICK+96) late() {{ finishRun(); }}
""")

    # Large enough for multiple levels of the asynchronous ancestry
    # sweep. Verify each retained table against stock in audit mode.
    yield demographic("deme_neutral_deep", "demes", n=2999, steps=79,
                      defines=("RR=1.724434082825555e-8",),
                      changes=(("999999", "46709982"), ("Interval=11", "Interval=37")))

    # Enter with all mutations selected. Check restoration of the
    # filtered list after a rare neutral birth or a sparse generation.
    yield selected("deme_selected_first_neutral", n=113, steps=106,
                   start=extra_deme.replace("317, sexRatio=0.35", "71, sexRatio=0.35"),
                   defines=("MU=2.4e-6", "RR=8e-7"),
                   changes=(("c(0.7, 0.3)", "c(0.00001, 1.)"),
                            ('"g", -0.02, 0.25', '"f", -0.00005')))
    yield selected("deme_selected_sparse_steps", n=43, steps=393,
                   start=extra_deme.replace("317, sexRatio=0.35", "29, sexRatio=0.35"),
                   defines=("MU=6.5e-7", "RR=4.5e-8"),
                   changes=(("c(0.7, 0.3)", "c(0., 1.)"),
                            ('"g", -0.02, 0.25', '"f", -0.00005')))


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


def wf_coverage(trial, result, stderr, record, mode):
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
    if path in ("demes", "growth", "isolated", "isolated_growth", "deme_resume") or path.startswith("selected_"):
        totals = re.findall(r"^WF_DEMES (\d+) (\d+) (\d+) (\d+)$", stderr, re.M)
        if len(totals) != 1:
            return "Missing demographic completion counters"
        done, resized, migrating, births = map(int, totals[0])
        if path.startswith("selected_"):
            sex = re.findall(r"^WF_SEX (\d+) (\d+)$", stderr, re.M)
            family = trial.case.family
            exporting = record and family in ("deme_selected_export", "deme_selected_export_read")
            extra = 96 if exporting else 0
            exports = re.findall(r"^WF_SAMPLE_EXPORT (\d+)$", stderr, re.M)
            expected = exporting and family == "deme_selected_export" and mode == "fast"
            if exports != ([str(trial.case.ticks + 1 + extra)] if expected else []):
                return f"Unexpected terminal sample export trace {exports} for {family}"
            checked = re.findall(r"^WF_FINAL_WEIGHTS (\d+)$", stderr, re.M)
            if checked != (["205"] if expected else []):
                return f"Unexpected terminal fitness validation {checked} for {family}"
            if (len(sex) != 1 or int(sex[0][0]) not in (steps + extra, steps + extra + 1) or int(sex[0][1])
                    or migrating != done or births < 2 * done or any(r[3] for r in intervals)):
                return f"Expected weighted migration, saw {totals} and {sex}"
            resizes = 85 if path == "selected_growth" else 0
            if family == "deme_selected_queued_growth":
                resizes = 29
            if family in ("deme_selected_first_neutral", "deme_selected_sparse_steps"):
                lists = "".join(re.findall(r"^WF_RUN_LISTS ([12])$", measured, re.M))
                if "121" not in lists or (family == "deme_selected_first_neutral" and not lists.endswith("21")):
                    return f"Missing transition between shared and filtered mutation lists, saw {lists}"
            if family == "deme_selected_device_split":
                splits = re.findall(r"^WF_SPLIT (\d+) (\d+)$", stderr, re.M)
                if splits != [("9", "159"), ("12", "95")]:
                    return f"Expected both selected splits to stay resident, saw {splits}"
            if path == "selected_split":
                if len(intervals) < 2 or intervals[0][0] != 40 or migrating < trial.case.ticks - 45:
                    return f"Expected a handoff at the late split followed by migration, saw {intervals}"
            elif (len(intervals) != 1 or steps != trial.case.ticks - 1 or done < steps or
                  resized != resizes):
                return f"Expected continuous weighted migration, saw {intervals} and {totals}"
            return ""
        if done not in (steps, steps + 1) or births < 2 * done:
            return f"Inconsistent demographic coverage {totals}"
        if trial.case.family == "deme_neutral_odd_split":
            if ([r[0] for r in intervals] != [53, 291] or migrating != done or resized != 51):
                return f"Expected a single late split and terminal observation, saw {intervals} and {totals}"
            if record and mode == "fast" and not re.search(r"^WF_RECORDS 10 ", stderr, re.M):
                return "Expected all ten packed simplifications including the late export"
            return ""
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
            if trial.case.family == "deme_neutral_deep" and not re.search(r"^WF_QUEUE [1-9]\d* ", stderr, re.M):
                return "Missing queued ancestry sweep for the deep neutral window"
            interval = int(re.search(r"simplificationInterval=(\d+)", trial.case.script)[1])
            # steps ends at the final first() probe. A last reproduction
            # after that probe can also simplify (e.g. interval=1).
            tail = stderr.rpartition("WF_LOOP ")[2] if "WF_LOOP " in stderr else ""
            later = len(re.findall(r"^WF_RECORDS ", tail, re.M))
            if result["resident_simplified"] - later != steps // interval:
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
