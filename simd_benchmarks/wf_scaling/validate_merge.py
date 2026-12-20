"""Compare complete seeded WF outputs, including round-trip precision fitness."""
import argparse
import os
from pathlib import Path
import subprocess


def model(name):
    wide = name == "wide"
    traits = name == "traits"
    size = 3_000_000_000 if wide else 100000
    # Use existing chromosome defaults except in the split-run case.
    init = ''
    if name == 'split':
        init = 'initializeChromosome(1, 100000, mutationRuns=4);'
    elif traits:
        init = '''
    initializeTrait("add", "additive", baselineOffset=1.0);
    initializeTrait("mult", "multiplicative", directFitnessEffect=T);'''
    return f'''
function (float) effects(float$ s) {{ return rep(s, {2 if traits else 1}); }}
initialize() {{
    initializeSLiMOptions(doMutationRunExperiments=F);
    {init}
    initializeMutationRate(0.0);
    initializeRecombinationRate({0 if wide else '1e-7'});
    initializeMutationType("m1", 0.5, "f", 0.0);
    initializeMutationType("m2", 0.3, "f", -0.001);
    m2.mutationStackPolicy = "s";
    initializeGenomicElementType("g1", c(m1, m2), c(0.7, 0.3));
    initializeGenomicElement(g1, 0, {size-1});
}}
1 early() {{ sim.addSubpop("p1", 10000); }}
1 late() {{
    h = p1.haplosomes;
    // Some pairs share all IDs, others interleave or end in a long tail.
    for (i in 1:24) {{
        pos = {size-90000} + i*100;
        h[0:15999].addNewMutation(m2, effects(-0.0001*i), pos);
        h[2500:19499].addNewMutation(m2, effects(-0.0002*i), pos+10);
    }}
    h[0:8000].addNewDrawnMutation(m1, 10);
    // Different IDs at the same coordinate, including the last entry.
    for (pos in c({size-89450}, {size-1})) {{
        h[seq(6000,7998,by=2)].addNewMutation(m2, effects(-0.2), pos);
        h[seq(6001,7999,by=2)].addNewMutation(m2, effects(-0.1), pos);
    }}
    // Partially shared stacks, a zero multiplier and random list boundaries.
    h[0:2000].addNewMutation(m2, effects(-0.2), {size-89800});
    h[1001:3000].addNewMutation(m2, effects(-0.1), {size-89800});
    h[10:11].addNewMutation(m2, effects(-1.0), 101);
    for (i in 1:80)
        sample(h, 2500).addNewMutation(m2, effects(runif(1, -0.01, 0.01)), rdunif(1, 500, 99999));
}}
2:12 first() {{ catn(format("%.17g", p1.cachedFitness(NULL))); }}
6 late() {{ sim.mutationsOfType(m2).setDominanceForTrait(0, 0.45); }}
12 late() {{ sim.outputFull(); catn(format("%.17g", runif(16))); }}
''' + ('4:7 mutationEffect(m2) { return effect; }' if name == 'callbacks' else '')


def run(binary, script):
    result = subprocess.run([binary, '-s', '41'], input=script.encode(), capture_output=True,
                            env=dict(os.environ, SLIM_MERGE_FIRST="1", SLIM_MERGE_LAST="12"))
    if result.returncode:
        raise RuntimeError(result.stderr.decode()[:3000])
    return result.stdout, [l for l in result.stderr.splitlines() if l.startswith(b'MERGE ')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    for name in ('diploid', 'split', 'wide', 'callbacks', 'traits'):
        before, previous = run(args.reference.resolve(), model(name))
        after, current = run(args.candidate.resolve(), model(name))
        if before != after or (previous and current and previous != current):
            raise ValueError(f'{name} produced different results')
        print(name, len(before), 'identical bytes', flush=True)
