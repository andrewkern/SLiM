"""One isolated stdpopsim.simulate() call, launched by stdpopsim_suite."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import stdpopsim
import tskit

from stdpopsim_cases import Case


def simulate(case, arm, binary, seed):
    sp = stdpopsim.get_species(case.species)
    model = sp.get_demographic_model(case.model)
    # Sample two individuals per present-day population. AncientEurope has
    # only ancient populations, so use its catalog sampling times.
    demes = [p for p in model.populations if p.allow_samples]
    present = [p for p in demes if p.default_sampling_time in (None, 0)]
    samples = {p.name: 2 for p in present or demes}
    contig = sp.get_contig(length=case.length, mutation_rate=model.mutation_rate,
                           recombination_rate=model.recombination_rate)
    if case.dfe:
        contig.add_dfe(np.array([[0, case.length]]), sp.get_dfe(case.dfe))
    engine = stdpopsim.get_engine("slim")
    # Exercise the local installation's default for the candidate. Override
    # only for stock and verify the actual SLiM invocation in both cases.
    options = {"slim_path": str(binary)} if arm == "stock" else {}
    result = {}

    def capture(cmd, streams, elapsed, returncode):
        if result or Path(cmd[0]).resolve() != binary:
            raise ValueError(f"Unexpected SLiM command {cmd}")
        result.update(command=cmd, slim_s=elapsed, exit=returncode, samples=samples)
        Path("slim.stdout").write_bytes(streams[0])
        Path("slim.stderr").write_bytes(streams[1])
        Path("timing.json").write_text(json.dumps(result, indent=2) + "\n")

    engine._capture_slim = capture
    start = time.perf_counter()
    ts = engine.simulate(model, contig, samples, seed=seed, slim_scaling_factor=case.scale,
                         slim_burn_in=case.burn_in, **options)
    elapsed = time.perf_counter() - start
    if not result:
        raise RuntimeError("Use the project venv prepared by configure_stdpopsim.py")
    if ts.num_samples != sum(samples.values()) * contig.ploidy or ts.sequence_length != case.length:
        raise ValueError("Unexpected samples or sequence length")
    ts.dump("final.trees")
    raw = tskit.load("raw.trees")
    result.update(workflow_s=elapsed, ticks=raw.metadata["SLiM"]["tick"],
                  raw_samples=raw.num_samples, raw_mutations=raw.num_mutations,
                  final_samples=ts.num_samples, final_mutations=ts.num_mutations)
    Path("timing.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    case, arm, binary, seed = sys.argv[1:]
    simulate(Case(**json.loads(case)), arm, Path(binary), int(seed))
