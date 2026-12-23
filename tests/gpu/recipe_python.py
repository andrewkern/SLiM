"""Run one Python companion in a fresh interpreter (invoked by recipe_suite)."""
import random
import runpy
import sys


def main(script, seed, case):
    random.seed(int(seed))
    if case in ("18.8-I", "18.9-I"):
        # These two setup scripts use sim_ancestry without a random_seed.
        import msprime
        msprime.core.set_seed_rng_seed(int(seed))
    if case in ("18.4-II", "18.5-II", "18.10-II"):
        import matplotlib.pyplot as plt
        import itertools
        pages = itertools.count(1)

        def render():
            plt.savefig(f"figure-{next(pages)}.png")
            plt.close()

        plt.show = render
    sys.argv = [script]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(*sys.argv[1:])
