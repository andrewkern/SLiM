"""Deterministic nonWF comparisons for periodic and bounded landscapes."""
from pathlib import Path

from wf_fuzz_models import Case


# Stock 2D individuals can have uninitialized Z coordinates. SLiM
# serializes all three. This optional control makes the last coordinate
# explicit on both binaries without changing any interactions or draws.
FINAL_EXPORT = 'if (RECORD) sim.treeSeqOutput("final.trees");'
INITIALIZE_Z = ('if (RECORD) p1.individuals.z = 0.0;\n    ' + FINAL_EXPORT)


def spatial_cases():
    """Yield population size, expected device path, and an ordinary SLiM model."""
    base = Path(__file__).with_name("nonwf_spatial.slim").read_text()
    seed = 64920

    def case(name, n=257, *, changes=(), extra="", path="resident", mu=2e-8, rr=1e-8, interval=17):
        nonlocal seed
        seed += 1
        model = base
        for old, new in changes:
            if old not in model:
                raise ValueError(f"{name} no longer matches the spatial template at {old!r}")
            model = model.replace(old, new)
        defines = ("FINAL_TICK=103", f"INTERVAL={interval}", f"MU={mu}", f"RR={rr}")
        return n, path, Case(name, seed, 1, 103, model + extra, defines)

    # Local names and formatting are immaterial. Cover non-warp sizes,
    # near-empty gametes, and densities with frequent large neighborhoods.
    yield case("spatial_aliases", 1025, changes=(("offspring", "child"), ("mate =", "partner ="),
                                                ("size(mate)", "size(partner)"), ("individual, mate)", "individual, partner)"),
                                                ("inds", "animals")))
    yield case("spatial_no_edits", 127, mu=0., rr=0., interval=11)
    yield case("spatial_ordered", 511, changes=(("doMutationRunExperiments=F",
                                                       "doMutationRunExperiments=F, randomizeCallbacks=F"),))
    yield case("spatial_dense", 320, mu=8e-8, rr=1.3e-7, interval=7)
    yield case("spatial_ancestry", changes=(("initializeTreeSeq(", "initializeTreeSeq(recordMutations=F, "),))
    yield case("spatial_gaps", changes=(
        ("initializeGenomicElement(g1, 0, 999999);", "initializeGenomicElement(g1, 0, 600000);\n"
          "    initializeGenomicElement(g1, 750000, 999999);"),))
    yield case("spatial_stacks", 193, mu=1.e-4, rr=4.e-5, interval=13, changes=(
        ("999999", "255"), ("500000", "127"),
        ("p1.tag = 0;", "p1.tag = 0;\n    p1.haplosomes.addNewMutation(m1, 0.0, 127);\n"
         "    p1.haplosomes.addNewMutation(m1, 0.0, 127);")))
    # A universally present mutation stays in the haplosomes unless its
    # own mutation type requests conversion. Test mixtures of policies.
    universal = ("p1.haplosomes[seq(0, 2*N-2, by=4)]", "p1.haplosomes")
    yield case("spatial_retained", changes=(universal, ("p1.tag = 0;", "p1.tag = 0; m1.convertToSubstitution = T;")))
    yield case("spatial_substitute", changes=(universal,), path="resume",
               extra="\n1 late() { m2.convertToSubstitution = T; }\n")
    # An Eidos read can consume random numbers between adjacent GPU
    # ticks. A movement or script using individuals needs a host boundary.
    yield case("spatial_streams", extra="""
25 late() { catn(runif(29)); catn(rdunif(67, max=1000003)); }
66 late() { catn(format("%.17g", rnorm(31))); }
""")
    yield case("spatial_move", path="resume", extra="""
39 late() {
    animals = p1.individuals;
    animals.setSpatialPosition(p1.pointUniform(p1.individualCount));
    catn(animals.index);
}
""")
    yield case("spatial_prefix", path="resume", changes=(
        ("50 late() { inspectSurvivors(); }",
         "50 late() { inspectSurvivors(); catn(p1.individuals.index); catn(runif(11)); }"),))
    yield case("spatial_coincident", path="resume", extra="""
38 late() { p1.individuals[0:3].setSpatialPosition(c(0.33, 0.71)); }
""")
    yield case("spatial_explicit_output", changes=((FINAL_EXPORT, ''),), extra="""
36 late() { if (RECORD) sim.treeSeqOutput("final.trees"); }
""")
    yield case("spatial_callback", path="fallback", changes=(
        ("if (!size(mate)) return;", "if (!size(mate)) return;\n    mate = mate[0];"),))
    yield case("spatial_initialize_z", changes=((FINAL_EXPORT, INITIALIZE_Z),))
    yield case("spatial_second_export", extra="""
36 late() { if (RECORD) sim.treeSeqOutput("earlier.trees"); }
""")
    yield case("spatial_first", path="resume", extra="""
41 first() { catn(p1.individuals.age); catn(p1.individuals.index); }
""")
    yield case("spatial_late_edit", path="resume", extra="""
47 late() {
    newborns = p1.individuals[p1.individuals.age == 0];
    newborns.haplosomes[0:7].addNewMutation(m1, 0.0, 1024);
    catn(sim.mutationCounts(NULL));
}
""")
    yield case("spatial_distributions", 641, mu=3e-8, rr=0., changes=(
        ('"g", -0.02, 0.25', '"n", -0.01, 0.05'), ('"f", 0.08', '"e", 0.01')))
    yield case("spatial_recombination", 191, mu=0., rr=4e-8)
    yield case("spatial_multibreak", 131, mu=1e-8, rr=1.25e-6, interval=5)
    yield case("spatial_skipped_births", 333, changes=(
        ("2.0 / sqrt(N)", "1.1 / sqrt(N)"), ("RADIUS / 4", "RADIUS / 2")))
    yield case("spatial_noncoalescent", interval=9, changes=(
        ("simplificationInterval=INTERVAL", "simplificationInterval=INTERVAL, retainCoalescentOnly=F"),))
    yield case("spatial_rectangle", 251, changes=(
        ("p1.individuals.setSpatialPosition", "p1.setSpatialBounds(c(0., 0., 0.9, 0.7));\n"
                                               "    p1.individuals.setSpatialPosition"),))
    yield case("spatial_changed_rates", 251, path="resume", extra="""
31 late() { sim.chromosomes.setMutationRate(7e-8); }
69 late() { sim.chromosomes.setRecombinationRate(3.3e-8); }
""")
    # Fall back on a large helper as one unit. Its prefix must print only once.
    yield case("spatial_many_columns", path="resume", changes=(
        ("    catn(ages);", "    catn(ages);\n"*38),))
    # The unsimplified remembered sample keeps the recorder on the host.
    yield case("spatial_remember", path="remember", extra="""
29 late() { if (RECORD) sim.treeSeqRememberIndividuals(p1.individuals[0:3]); }
""")


def bounded_cases():
    """Exercise the ordered loop and boundaries where Eidos must take over."""
    base = Path(__file__).with_name("nonwf_bounded.slim").read_text()
    season = """rain = (-cos(community.tick/71*2*PI)+cos((community.tick-1)/71*2*PI))*0.25;
    SITE.add(rain);
    SITE.add(abs(min(0.0, min(SITE.gridValues()))));
    """
    extra = 'catn("EXTRA " + runif(1));\n    '
    start = "i4.evaluate(p3);"
    move = 'p3.deviatePositions(old, "reprising", INF, "n", 0.6);'
    simple = base[:base.index("    points = born")] + """
    p3.deviatePositions(born, "reprising", INF, "n", 0.6);
    i4.evaluate(p3);
    animals = p3.individuals;
    crowd = i4.localPopulationDensity(animals);
    animals.fitnessScaling = 1 / (1 + 0.05 * crowd);
""" + base[base.index("}\n\nc(7,14)"):]
    reflect = """if (0.9 > 0) {
        p3.deviatePositions(p3.individuals, "reflecting", INF, "n", 0.9);
    }
    """
    # Read both text and the unrounded log value back in Eidos. This
    # makes them part of the stdout comparison, even on a cache hit.
    output = base.replace('sim.addSubpop("p3", N);', '''sim.addSubpop("p3", N);
    defineConstant("BASE", "points");
    log = community.createLogFile("density.log", logInterval=4);
    log.addCycle();
    log.addCustomColumn("juveniles", "i4.evaluate(p3); mean(i4.localPopulationDensity(p3.subsetIndividuals(maxAge=MAT-1)));");
    defineGlobal("READER", log);''')
    output = output.replace('    catn("STATE "', '''    catn(readFile("points-5.txt"));
    catn(format("%.17g", READER.getValue("juveniles")));
    catn("STATE "''') + """
5 late() {
    rows = "stage|x|y";
    parents = p3.subsetIndividuals(minAge=MAT+1);
    n1 = size(parents);
    rows = c(rows, rep("older|", n1) + parents.x + rep("|", n1) + parents.y);
    rest = p3.subsetIndividuals(maxAge=MAT);
    n2 = size(rest);
    rows = c(rows, rep("young|", n2) + rest.x + rep("|", n2) + rest.y);
    path = BASE + "-" + community.tick + ".txt";
    if (!writeFile(path, rows)) stop("write failed");
}
"""
    for i, (family, age, path, script) in enumerate((
        ("static_map", True, "resume", base),
        ("season", True, "resume", base.replace(start, season + start)),
        ("two_distances", True, "resume", base.replace(move, move.replace("0.6", "0.4"))),
        ("shifted", False, "resume", simple),
        ("reflect", False, "resume", simple.replace("i8.evaluate", reflect + "i8.evaluate")),
        ("extra_draw", True, "fallback", base.replace(start, extra + start)),
        ("other_radius", True, "fallback", base.replace("3*0.6", "3*0.4")),
        ("aliased_local", True, "fallback", base.replace("quality", "density")),
        ("age_output", True, "resume", output),
        ("retry_movement", True, "resume", base),
    )):
        yield 8303, path, Case(family, 84001 + i, 1, 14, script, ("AGE=T" if age else "AGE=F",))
