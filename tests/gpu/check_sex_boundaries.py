"""Check empty and uneven parent pools against serial SLiM, including expected errors."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
import wf_loop


# Both founders reproduce in the first tick. At these seeds one sex
# loses all fitness on tick two. Keep the late event dormant so that
# the resident loop is responsible for detecting the error.
LETHAL = """
initialize() {
    defineConstant("LEVEL", 0);
    initializeSLiMModelType("WF");
    initializeSLiMOptions(doMutationRunExperiments=F);
    initializeSex();
    initializeMutationType("m1", 1., "f", -1.);
    initializeGenomicElementType("g1", m1, 1.);
    initializeGenomicElement(g1, 0, 9999);
    initializeMutationRate(0.00002);
    initializeRecombinationRate(1e-8);
}
1 early() { sim.addSubpop("p1", 2); }
FINAL_TICK late() { if (LEVEL >= 3) catn("observe"); }
"""


def compare(stock, gpu, script, seed, *defines, audit=False):
    args = ["-s", str(seed)]
    for value in defines:
        args.extend(["-d", value])
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
    device = wf_loop.environment(check=audit, trace_batches=True, depth=5 if audit else None)
    runs = [subprocess.run([binary, *args], input=script, text=True,
                           capture_output=True, timeout=60, env=settings)
            for binary, settings in ((stock, env), (gpu, device))]
    a, b = runs
    if a.returncode != b.returncode or a.stdout != b.stdout:
        raise RuntimeError(f"Different output at seed {seed} for {defines}\n{a.stderr}\n{b.stderr}")
    return a, b


def main(stock, gpu, stress=False):
    # With complete immigration p1 contributes no parents at all.
    # SLiM still validates both of its fitness totals at every update.
    migrating_lethal = LETHAL + """
1 early() {
    sim.addSubpop("p2", 173);
    p1.setMigrationRates(p2, 1.0);
}
"""
    for script, size, seed, sex in ((LETHAL, 2, 42, "females"), (LETHAL, 2, 53, "males"),
                                     (migrating_lethal, 175, 42, "males"),
                                     (migrating_lethal, 175, 53, "females")):
        # End immediately, or allow multiple queued generations. The
        # first error must win even if the other pool subsequently fails.
        for tick in (2, 10):
            a, b = compare(stock, gpu, script, seed, f"FINAL_TICK={tick}")
            error = f"ERROR (Subpopulation::UpdateFitness): total fitness of {sex} is <= 0.0."
            if (a.returncode != 1 or f"WF_COHORT 2 {size}\n" not in b.stderr or
                    any(re.findall(r"^ERROR .*", r.stderr, re.M) != [error] for r in (a, b))):
                raise RuntimeError(f"Expected {error}\n{a.stderr}\n{b.stderr}")

    # A terminal export may skip rebuilding the haplosomes. In particular
    # it must still validate p1 even though no offspring draw from it.
    with tempfile.TemporaryDirectory() as out:
        terminal = migrating_lethal.replace(
            "initializeSex();", "initializeSex();\n    initializeTreeSeq();").replace(
            'if (LEVEL >= 3) catn("observe");',
            f'sim.treeSeqOutput("{out}/terminal.trees"); sim.simulationFinished();')
        for seed, sex in ((42, "males"), (53, "females")):
            a, b = compare(stock, gpu, terminal, seed, "FINAL_TICK=2")
            error = f"ERROR (Subpopulation::UpdateFitness): total fitness of {sex} is <= 0.0."
            if (a.returncode != 1 or "WF_FINAL_WEIGHTS 175\n" not in b.stderr or
                    any(re.findall(r"^ERROR .*", r.stderr, re.M) != [error] for r in (a, b))):
                raise RuntimeError(f"Expected {error} at shutdown\n{a.stderr}\n{b.stderr}")

    # Single-sex nonWF cohorts can survive without any births. A zero
    # active count must leave the adult genotypes and random streams intact.
    spatial = Path(__file__).with_name("nonwf_sexual.slim").read_text()
    for ratio in (0., 1.):
        script = spatial.replace('sim.addSubpop("p1", N);',
                                 f'sim.addSubpop("p1", N, sexRatio={ratio});')
        a, b = compare(stock, gpu, script, 41, "N=1000", "FINAL_TICK=17")
        births = re.findall(r"^SPATIAL_STEP \d+ \d+ (\d+) ", b.stderr, re.M)
        if a.returncode or births != ["0"] * 16 or "WRAPPED_BIRTHS 0\n" not in a.stdout:
            raise RuntimeError(f"Unexpected births for sex ratio {ratio}\n{a.stderr}\n{b.stderr}")

    if stress:
        # The million-diploid case produces enough PCG32 rejections to
        # exercise the full scan. Check each CUDA draw against the scalar
        # sampler and compare the next random draws with stock. Omit the
        # text dump of two million empty haplosomes.
        wf = Path(__file__).with_name("wf_sexual.slim").read_text()
        wf = wf.replace("    sim.outputFull();", "").replace(
            'catn(format("%.17g", p1.cachedFitness(NULL)));', "catn(sum(p1.cachedFitness(NULL)));")
        for n, ratio in ((2, 0.5), (4097, 0.00025), (4097, 0.99975), (1000001, 0.61)):
            a, b = compare(stock, gpu, wf, 6719, f"N={n}", f"MALE_FRACTION={ratio}",
                           "NEUTRAL=T", "RR=0.", "MU=0.", "FINAL_TICK=7", audit=True)
            if a.returncode or wf_loop.report(b.stderr).verified_generations != 6:
                raise RuntimeError(f"Missing parent audit at N={n}, ratio={ratio}\n{b.stderr}")

        # A 32-generation window at this size exceeds the fixed-width
        # sampler's 64-candidate buffer. Exercise the ordered device
        # selection across source populations and check the next draws.
        migrating = wf + """
1 early() {
    sim.addSubpop("p7", 7013, sexRatio=0.38);
    p1.setMigrationRates(p7, 0.03);
    p7.setMigrationRates(p1, 0.08);
}
33 late() { catn(sum(p1.individuals.migrant)); catn(sum(p7.individuals.migrant)); }
"""
        a, b = compare(stock, gpu, migrating, 41, "N=100000", "MALE_FRACTION=0.57",
                       "NEUTRAL=T", "MU=0.", "RR=1.28e-9", "FINAL_TICK=34", audit=True)
        if (a.returncode or wf_loop.report(b.stderr).verified_generations != 33 or
                "WF_RESTORE 33 33 " not in b.stderr or "WF_DEMES 34 0 34 " not in b.stderr):
            raise RuntimeError(f"Missing multi-deme parent audit\n{b.stderr}")

        # The same population sizes with forward mutations take the
        # genetic path. Grow p7 and shrink p1, then verify the restored
        # sex ranges, origin IDs, parent streams and per-deme frequencies.
        genetic = migrating.replace("33 late()", "8 early() { p1.setSubpopulationSize(50003); "
                                    "p7.setSubpopulationSize(100011); }\n33 late()").replace(
            'catn(sim.mutations.id);', '''catn(sim.mutations.id);
    catn(sim.mutations.subpopID);
    catn(sim.mutationCounts(p7));
    catn(c(p1.firstMaleIndex, p7.firstMaleIndex));''')
        for neutral in ("T", "F"):
            a, b = compare(stock, gpu, genetic, 41, "N=100000", "MALE_FRACTION=0.57",
                           f"NEUTRAL={neutral}", "MU=2e-9", "RR=1.28e-9", "FINAL_TICK=34", audit=True)
            expected = 33 if neutral == "T" else 32
            if (a.returncode or wf_loop.report(b.stderr).verified_generations != expected or
                    f"WF_DEMES {expected + 1} 1 {expected + 1} " not in b.stderr):
                raise RuntimeError(f"Missing migration audit with NEUTRAL={neutral}\n{b.stderr}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock")
    parser.add_argument("gpu")
    parser.add_argument("--stress", action="store_true", help="audit neutral draws up to N=1,000,001")
    main(**vars(parser.parse_args()))
