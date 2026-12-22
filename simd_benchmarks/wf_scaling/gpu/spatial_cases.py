"""Deterministic changes to the periodic nonWF model for the spatial suite."""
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
