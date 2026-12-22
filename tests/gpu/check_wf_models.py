"""Check resident WF reproduction against stock on small, adversarial models."""
import argparse
import csv
import os
from pathlib import Path
import sys
import re
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))

import stock_cache
import wf_loop


INITIALIZE = '''
initialize() {
    initializeSLiMModelType("WF");
    initializeSLiMOptions(doMutationRunExperiments=F);
    if (RECORD) initializeTreeSeq(@trees);
    initializeMutationRate(@mu);
    initializeRecombinationRate(@rr);
    initializeMutationType("m1", 0.5, "f", 0.0);
    initializeMutationType("m2", 0.35, "g", -0.02, 0.2);
    initializeMutationType("m3", 0.2, "f", 0.12);
    initializeGenomicElementType("g1", c(m1, m2, m3), c(0.7, 0.28, 0.02));
    @elements
}
1 early() { sim.addSubpop("p1", N); }
'''
BOUNDARIES = '''44 first() {
    catn(format("%.17g",p1.cachedFitness(NULL)));
    catn(sim.mutations.id);
    catn(sim.mutationCounts(NULL));
    sim.outputFull();
}
65 late() {
    p1.fitnessScaling = 0.125;
    p1.individuals[0:(asInteger(N/2)-1)].fitnessScaling = 0.0;
}
93 early() { setSeed(99); catn(runif(5)); }
133 late() { sim.outputFull(); }
'''
FINISH = '''@tick first() {
    sim.outputFull();
    catn(format("%.17g",p1.cachedFitness(NULL)));
    catn(sim.mutations.id);
    catn(sim.mutationCounts(NULL));
    catn(sim.substitutions.id);
    catn(sim.substitutions.fixationTick);
    catn(format("%.17g",runif(64)));
    if (RECORD) sim.treeSeqOutput("final.trees");
    sim.simulationFinished();
}
'''


def models(population):
    template = INITIALIZE + BOUNDARIES + FINISH.replace("@tick", "160")
    multiple = '''initializeGenomicElementType("g2", c(m2,m3), c(0.95,0.05));
    initializeGenomicElement(g1, 8, 212);
    initializeGenomicElement(g2, 244, 414);
    initializeGenomicElement(g1, 777, 1023);'''
    yield "multimap", (template.replace("@elements", multiple)
                       .replace("@trees", "simplificationInterval=41")
                       .replace("@mu", "c(1e-4,0.0,3e-4), c(349,680,1023)")
                       .replace("@rr", "c(0.001,0.0,0.003), c(251,777,1023)"))
    for name, mu, rr, interval, first, last in (
        ("dense16", "0.08", "0.12", 1, 0, 15),
        ("dense8_zero", "0.08", "0.0", 1, 0, 7),
        ("single", "0.025", "0.0", 11, 0, 0),
        ("offset", "0.0008", "0.002", 70, 80, 255),
        ("no_events", "0.0", "0.0", 13, 0, 255),
        ("many_cuts", "0.001", "0.1", 9, 0, 127),
        ("many_mutations", "0.005", "0.001", 6, 0, 99),
        ("unary", "0.001", "0.003", 19, 0, 99),
        ("restart_rates", "0.0", "0.0", 5, 0, 99),
    ):
        trees = f"simplificationInterval={interval}"
        if name == "unary":
            trees = f"recordMutations=F, {trees}, retainCoalescentOnly=F"
        element = f"initializeGenomicElement(g1, {first}, {last});"
        script = (template.replace("@mu", mu).replace("@rr", rr)
                  .replace("@elements", element).replace("@trees", trees))
        if name == "restart_rates":
            script += "\n70 late() { sim.chromosomes.setMutationRate(0.0025); sim.chromosomes.setRecombinationRate(0.001); }\n"
        yield name, script
    if population == 1000:
        # Lost mutations are retained until the first simplification.
        # Exceed the seed batch's ID capacity in one uninterrupted stretch.
        yield "registry_growth", ((INITIALIZE + FINISH.replace("@tick", "43"))
                                  .replace("@elements", "initializeGenomicElement(g1, 0, 1023);")
                                  .replace("@trees", "simplificationInterval=30")
                                  .replace("@mu", "0.002").replace("@rr", "0.0002"))


def short_models():
    # Exercise both sides of the stock end-breakpoint boundary. Stock's
    # default pads a tiny chromosome to one 1024-base run and then turns
    # experiments off. Explicitly disabling them skips the padding and
    # stock crosses past its sole mutation run at lengths below ten.
    template = ((INITIALIZE + BOUNDARIES + FINISH.replace("@tick", "160"))
                .replace("@mu", "0.08").replace("@rr", "0.12")
                .replace("@trees", "simplificationInterval=1"))
    for length in (*range(2, 12), 16):
        script = template.replace("@elements", f"initializeGenomicElement(g1, 0, {length-1});")
        yield f"short{length}", script, length < 10


def check(args, script, record, growth, pad_stock=False):
    import _tskit
    import tskit

    outputs, tables = [], []
    for stock, binary in [(True, args.stock), (False, args.gpu)]:
        env = ({k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
               if stock else wf_loop.environment(check=True, check_trees=True, depth=10))
        if growth and not stock:
            env["SLIM_GPU_TREE_TIMING"] = "1"
        cmd = ["taskset", "-c", str(args.cpu), binary.resolve(), "-s", str(args.seed),
               "-d", f"N={args.population}", "-d", "RECORD=" + ("T" if record else "F")]
        with tempfile.TemporaryDirectory() as tmp:
            model = script
            if stock and pad_stock:
                model = script.replace("doMutationRunExperiments=F", "doMutationRunExperiments=T")
            run, _ = stock_cache.run(args, cmd, model, env, stock=stock, trees=record, cwd=tmp)
            if run.returncode:
                raise RuntimeError(f"{binary} exited with code {run.returncode}\n{run.stderr[-1500:]}")
            outputs.append(run.stdout)
            if record:
                ts = tskit.load(Path(tmp) / "final.trees")
                raw = _tskit.TableCollection(ts.sequence_length)
                ts._ll_tree_sequence.dump_tables(raw)
                tables.append(raw)
            if not stock:
                stats = wf_loop.report(run.stderr)
                if growth:
                    first, sep, _ = run.stderr.partition("WF_RECORDS ")
                    rows = sum(map(int, re.findall(r"^STATE_ROWS (\d+)", first, re.M)))
                    if not sep or rows <= 65536 or stats.entries_to_loop != 1:
                        raise ValueError(f"Missing registry growth coverage at {rows} mutation rows")
                    print(rows, "mutation rows before first resident simplification")
    if outputs[0] != outputs[1]:
        raise ValueError("Population, fitness or RNG output differs from stock")
    if record and not tables[0].equals(tables[1], ignore_provenance=True):
        raise ValueError("Encoded tree tables differ from stock")
    if stats.verified_generations != stats.resident_steps or stats.resident_steps != (41 if growth else 156):
        raise ValueError(f"Incomplete resident coverage {stats}")
    return stats, len(outputs[0].encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--population", type=int, required=True, choices=[100, 1000])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--short", action="store_true",
                        help="check crossovers at lengths 2 through 11 and 16, using stock padding below 10 bases")
    stock_cache.add_options(parser)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["model", "N", "record", "seed", "steps", "audited", "fixations", "matched_bytes"])
        cases = short_models() if args.short else ((name, script, False) for name, script in models(args.population))
        for name, script, pad_stock in cases:
            growth = name == "registry_growth"
            for record in ((True,) if growth else (False, True)):
                print(name, "record", int(record), flush=True)
                result, size = check(args, script, record, growth, pad_stock)
                writer.writerow([name, args.population, int(record), args.seed, result.resident_steps,
                                 result.verified_generations, result.fixations, size])
