"""Deterministic, bounded SLiM models for fuzz_wf.py. Each index stands alone."""
from dataclasses import dataclass
from pathlib import Path
import random


FAMILIES = ("uniform", "hotspots", "gaps", "stacks", "crossovers", "dense",
            "fixation", "scaling", "maps", "resize", "remember", "effects",
            "silent", "restart", "long", "selection")
MULTI_DEMES = {"three": 3, "four": 4, "five": 5}
NONWF = ("nonwf", "spatial", "invalidate")


@dataclass(frozen=True)
class Case:
    family: str
    seed: int
    depth: int
    ticks: int
    script: str
    defines: tuple = ()


def benchmark_script(ticks, *, sexual=None):
    """The original end-to-end benchmark, including its output and RNG probes."""
    setup = (Path(__file__).resolve().parents[2] / "benchmarks/gpu/selection.slim").read_text().split("1 early()")[0]
    setup = setup.replace('initializeSLiMModelType("WF");', '''initializeSLiMModelType("WF");
    initializeSLiMOptions(doMutationRunExperiments=F);
    if (RECORD) initializeTreeSeq();''')
    if sexual:
        setup = setup.replace("    if (RECORD)", "    initializeSex();\n    if (RECORD)")
        if sexual == "neutral":
            setup = setup.replace('"g", -0.01, 0.2', '"f", 0.0')
    return setup + f'''
1 early() {{ sim.addSubpop("p1", N); }}
{ticks+1} first() {{
    catn("END " + size(sim.mutations) + " " + sim.countOfMutationsOfType(m2));
    catn(format("%.17g", p1.cachedFitness(NULL)));
    catn(format("%.17g", runif(16)));
    if (RECORD) sim.treeSeqOutput("final.trees");
    sim.simulationFinished();
}}
'''


# Crossing a boundary in both directions exercises growth, graph changes,
# and then reuse of a larger allocation for a smaller active cohort.
RESIZE_PATHS = (
    (127, 1025, 16385, 33001, 1023, 1024, 1, 127),
    (16384, 131073, 10000, 16384),
)
RESIZE_PERIOD = 12


def runtime_resize(index):
    sizes = RESIZE_PATHS[index]
    ticks = RESIZE_PERIOD * len(sizes)
    # The interval crosses a size change and also simplifies within each cohort.
    script = benchmark_script(ticks).split("1 early()")[0].replace(
        "initializeTreeSeq();", "initializeTreeSeq(simplificationInterval=7);")
    script += '1 early() { sim.addSubpop("p1", N); }\n'
    for i in range(len(sizes)):
        tick = RESIZE_PERIOD * (i + 1) + 1
        script += f"""
{tick} first() {{
    catn("COHORT " + community.tick + " " + p1.individualCount);
    catn(sim.mutations.id);
    catn(sim.mutationCounts(NULL));
    catn(format("%.17g", p1.cachedFitness(NULL)));
}}
"""
        if i + 1 < len(sizes):
            script += f"{tick} early() {{ p1.setSubpopulationSize({sizes[i+1]}); }}\n"
    script += f"""
{ticks+1} first() {{
    sim.outputFull();
    catn(format("%.17g", runif(16)));
    if (RECORD) sim.treeSeqOutput("final.trees");
    catn("COMPLETE");
    sim.simulationFinished();
}}
"""
    return Case("runtime_resize", 7301 + index, (2, 1)[index], ticks, script)


def two_populations(master, index, n, scenario, ticks=140):
    # Use the same draw of the model parameters for each demographic history.
    rng = random.Random(f"two-v1/{master}/{index}/{n}")
    script = Path(__file__).with_name("wf_two_pop.slim").read_text()
    # Leave the demographic events at their original ticks and extend
    # the final interval, observing the population after the last update.
    if ticks != 140:
        before, marker, after = script.partition("\n141 first()")
        if not marker:
            raise ValueError("Missing final two-population observation")
        script = f"{before}\n{ticks+1} first(){after}"
    definitions = (f"SPLIT={'T' if scenario == 'split' else 'F'}",
                   f"M12={rng.uniform(0.003, 0.04)}", f"M21={rng.uniform(0.04, 0.11)}",
                   f"MU={rng.uniform(4e-9, 2.5e-8)}", f"RR={10**rng.uniform(-9, -6.7)}",
                   f"INTERVAL={rng.choice([5, 11, 17, 23, 31, 32, 33])}")
    seed = rng.randrange(1, 1 << 62)
    depth = rng.choice([1, 2, 4, 7, 10])
    if scenario == "mixed":
        # From ticks 2 through 98 the demes have different sizes.
        other = rng.choice([n // 2, n - 1, n + 1, n + n // 2]) if n > 1 else 2
        definitions += (f"OTHER={other}",)
        script += '''
2 early() { p2.setSubpopulationSize(OTHER); }
51 early() {
    p1.setSubpopulationSize(OTHER);
    p2.setSubpopulationSize(N);
}
99 early() { p1.setSubpopulationSize(N); }
'''
    return Case(scenario, seed, depth, ticks, script, definitions)


def population_model(master, index, n, scenario, ticks):
    # Preserve the paired nonspatial indices. Spatial case i uses the same
    # seed and rates as nonspatial cases 2*i and 2*i+1.
    nonwf = scenario in NONWF
    group = "nonwf" if nonwf else "demes"
    draw = index // 2 if scenario == "nonwf" else index
    rng = random.Random(f"{group}-v1/{master}/{draw}/{n}")
    seed = rng.randrange(1, 1 << 62)
    # Observe the survivors in late() for nonWF and the next first() for WF.
    definitions = (f"FINAL_TICK={ticks if nonwf else ticks + 1}",
                   f"MU={rng.uniform(4e-9, 2.5e-8)}", f"RR={10**rng.uniform(-9, -7.2)}",
                   f"INTERVAL={rng.choice([5, 11, 17, 23, 31, 32, 33])}")
    if scenario == "spatial":
        filename = "nonwf_spatial.slim"
        family = "spatial_2d"
    elif scenario == "invalidate":
        family = "scattered_phenotypes"
        filename = "nonwf_overlap.slim"
    elif scenario == "nonwf":
        filename = "nonwf_overlap.slim"
        definitions += (f"FIXED_COHORT={'T' if index % 2 else 'F'}",)
        family = "fixed_cohort" if index % 2 else "overlap"
    else:
        filename = "wf_multi_pop.slim"
        definitions += (f"DEMES={MULTI_DEMES[scenario]}",
                        f"A={rng.uniform(0.003, 0.04)}", f"B={rng.uniform(0.04, 0.11)}")
        family = {"three": "stepping_stone", "four": "bottleneck", "five": "hub"}[scenario]
    script = Path(__file__).with_name(filename).read_text()
    if scenario == "invalidate":
        # One child per adult. Tree recording forbids changing an adult's
        # genome. Cache two newborns instead to leave holes in the batch.
        script += """
2: early() {
    if (p1.individualCount < 10) stop("Need five surviving adults.");
    if (RECORD)
        p1.individuals[p1.individuals.age == 0][c(1, 3)].demandPhenotypeForIndividuals();
    else
        p1.haplosomes[c(0, 4)].addNewMutation(m2, -0.025, 700000 + community.tick);
}
"""
    return Case(family, seed, 2, ticks, script, definitions)


# Read the population before touching the RNG. Include the registry in its
# current order, not only the polymorphisms sorted by outputFull().
SNAPSHOT = '''catn("SNAP " + community.tick);
    sim.outputFull();
    catn(sim.mutations.id);
    catn(sim.mutationCounts(NULL));
    if (size(sim.mutations))
        catn(format("%.17g", sim.mutations.effectSizeForTrait()));
    catn(sim.substitutions.id);
    catn(sim.substitutions.fixationTick);'''


def generate(master, index, n):
    # Cycle through structures so a short run always covers every family.
    # Sampling each case independently allows sharding and direct replay.
    rng = random.Random(f"wf-v1/{master}/{index}/{n}")
    family = FAMILIES[index % len(FAMILIES)]
    seed = rng.randrange(1, 1 << 62)
    depth = rng.choice([1, 2, 2, 3, 5, 7, 9, 10, 10])
    ticks = rng.choice([37, 42, 57, 63, 64, 65, 79, 99, 100, 101, 128])
    if family == "long":
        ticks = rng.randint(180, 380)
    if n >= 10000:
        ticks = min(ticks, 47 if n >= 50000 else 90)

    # Total rates keep expected work bounded regardless of physical length.
    length = rng.choice([33, 127, 256, 1024, 10001, 1000000, 16777217])
    mu = 10 ** rng.uniform(-2.8, -0.55)
    rr = 10 ** rng.uniform(-2.5, 0.1)
    if family == "stacks":
        length = rng.choice([1, 2, 3, 7, 8, 11, 16, 31])
        mu, rr = rng.uniform(0.03, 0.24), 0.0
    if family == "crossovers":
        rr = rng.uniform(1.5, 7.5)
    if family == "dense":
        length = rng.choice([16, 23, 32, 63, 64, 127])
        mu, rr = rng.uniform(0.35, 1.4), rng.uniform(0.3, 3.8)
    if family == "silent":
        mu, rr = rng.choice([(0., 0.), (mu, 0.), (0., rr)])
    if family == "selection":
        mu = rng.uniform(0.07, 0.35)
    if family == "long":
        rr = min(rr, 0.1)
    # Also bound the number of new mutations and breakpoints per tick.
    mu, rr = min(mu, 1400 / n), min(rr, 5000 / n)
    last = length - 1
    mutation = str(mu / length)
    crossover = str(rr / max(last, 1))
    elements = f"initializeGenomicElement(g1, 0, {last});"
    if family in ("hotspots", "gaps"):
        a, b = sorted(rng.sample(range(1, last - 1), 2))
        mutation = f"c({mu / length}, 0.0, {2 * mu / length}), c({a}, {b}, {last})"
        crossover = f"c(0.0, {2 * rr / last}, {rr / last}), c({a}, {b}, {last})"
    if family == "gaps":
        x = length // 8
        elements = f'''initializeGenomicElementType("g2", c(m2, m3), c(0.9, 0.1));
    initializeGenomicElement(g1, {x}, {2*x});
    initializeGenomicElement(g2, {3*x}, {4*x});
    initializeGenomicElement(g1, {6*x}, {last});'''
    elif family == "uniform":
        elements = f"initializeGenomicElement(g1, {rng.randrange(length // 2)}, {last});"

    h = rng.choice([0.0, 0.02, 0.25, 0.5, 0.75, 1.0, rng.random()])
    dfe = rng.choice(['"f", -0.02', '"g", -0.015, 0.3', '"n", -0.01, 0.03',
                      '"e", -0.02', '"f", 0.000001', '"f", -0.125'])
    benefit = rng.choice([0.0001, 0.03, 0.15, 0.5])
    if family == "selection":
        dfe = rng.choice(['"f", -0.75', '"f", 0.35', '"f", -0.0000001'])
    weights = rng.choice(["0.7, 0.29, 0.01", "0.1, 0.8, 0.1", "0.98, 0.01, 0.01"])
    interval = rng.choice([1, 2, 5, 9, 10, 11, 17, 31, 32, 33, 71])
    schedule = rng.choice(["", "", f"simplificationRatio={rng.choice([0.2, 1.5, 4.0])}",
                           *([f"simplificationInterval={interval}"] * 5)])
    options = ["recordMutations=F"] if rng.randrange(5) == 0 else []
    if schedule:
        options.append(schedule)
    retain_unary = rng.randrange(4) == 0
    if family == "remember" and rng.randrange(2):
        options.append("checkCoalescence=T")
    if retain_unary:
        options.append("retainCoalescentOnly=F")
    events = []
    first, mid, end = (ticks * k // 4 + rng.randrange(-2, 3) for k in (1, 2, 3))

    def at(tick, stage, body):
        events.append(f"{tick} {stage}() {{ {body} }}")

    if family == "fixation":
        pos = rng.randrange(length)
        at(1, "late", f"p1.haplosomes.addNewMutation(m2, -0.02, {pos});")
        at(first, "late", f"p1.haplosomes[0:(N-1)].addNewMutation(m1, 0.0, {pos});")
        at(mid, "late", f"p1.haplosomes.addNewMutation(m3, 0.1, {pos});")
    elif family == "scaling":
        at(first, "late", f"p1.fitnessScaling = {rng.choice([0.125, 2.0, 1.125])};")
        if n > 1:
            at(mid, "late", f"p1.individuals[0:{rng.randrange(n-1)}].fitnessScaling = 0.0;")
        at(end, "late", "p1.individuals[0].fitnessScaling = 3.25;")
    elif family == "maps":
        at(first, "early", "sim.chromosomes.setMutationRate(0.0); sim.chromosomes.setRecombinationRate(0.0);")
        at(mid, "late", f"sim.chromosomes.setMutationRate(c(0.0, {mutation}), c({last//2}, {last}));")
        at(end, "first", f"sim.chromosomes.setRecombinationRate({crossover});")
    elif family == "resize":
        at(first, "early", f"p1.setSubpopulationSize({max(1, n - rng.randint(1, 10)) if n>1 else 2});")
        at(mid, "early", "p1.setSubpopulationSize(N);")
        at(mid + 3, "early", f"p1.setSelfingRate({rng.choice([0.25, 1.0])});")
        at(end, "early", "p1.setSelfingRate(0.0);")
    elif family == "remember":
        permanent = rng.choice(["T", "F"])
        at(first, "late", f"if (RECORD) sim.treeSeqRememberIndividuals(p1.individuals[0], permanent={permanent});")
        at(mid, "early", "if (RECORD) sim.treeSeqSimplify();")
    elif family == "effects":
        at(first, "late", 'm2.setEffectSizeDistributionForTrait(NULL, "f", 0.03);')
        at(mid, "late", 'if (size(sim.mutations)) sim.mutations[0].setEffectSizeForTrait(NULL, 0.05);')
        at(end, "late", 'm2.setEffectSizeDistributionForTrait(NULL, "g", -0.01, 0.2);')
    elif family == "restart":
        at(first, "early", "m1.convertToSubstitution = F;")
        at(mid, "early", "m1.convertToSubstitution = T;")
        at(end, "late", f"setSeed({rng.randrange(1, 1 << 30)});")
    # Some stretches must remain uninterrupted across sweeps and tree windows.
    if family != "long" and rng.randrange(2):
        tick = rng.choice([first - 1, mid - 1, end + 1])
        at(tick, rng.choice(["first", "early", "late"]), SNAPSHOT)
    if rng.randrange(4) == 0:
        at(2, "first", f'catn(format("%.17g", runif({rng.randint(1, 67)})));')

    script = f'''initialize() {{
    initializeSLiMModelType("WF");
    initializeSLiMOptions(doMutationRunExperiments=F);
    if (RECORD) initializeTreeSeq({", ".join(options)});
    initializeMutationRate({mutation});
    initializeRecombinationRate({crossover});
    initializeMutationType("m1", 0.5, "f", 0.0);
    initializeMutationType("m2", {h}, {dfe});
    initializeMutationType("m3", 0.5, "f", {benefit});
    initializeGenomicElementType("g1", c(m1, m2, m3), c({weights}));
    {elements}
}}
1 early() {{ sim.addSubpop("p1", N); }}
{chr(10).join(events)}
{ticks+1} first() {{
    {SNAPSHOT}
    catn(format("%.17g", p1.cachedFitness(NULL)));
    catn(format("%.17g", runif(64)));
    catn(rdunif(32, max=1000003));
    if (RECORD) sim.treeSeqOutput("final.trees");
    catn("COMPLETE");
    sim.simulationFinished();
}}
'''
    return Case(family, seed, depth, ticks, script)
