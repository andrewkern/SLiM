// Stock consumes both parent uniforms before either gamete. CUDA can
// regenerate them from the saved state, including for no-event children.
auto &rng = rng_state->pcg64_rng_;
auto &bits = rng_state->random_bool_bit_buffer_;
// Match Chromosome::_InitializeJointProbabilities and the inclusive
// comparison in DrawMutationAndBreakpointCounts. Scaling by 2^53 is
// exact, so truncating the threshold preserves the uniform comparison.
double p0 = Eidos_FastRandomPoisson_PRECALCULATE(chr.overall_mutation_rate_H_) *
            Eidos_FastRandomPoisson_PRECALCULATE(chr.overall_recombination_rate_H_);
uint64_t limit = uint64_t(p0 * 9007199254740992.0);
// The MCG has no increment. Independent jumps from the checkpoint
// avoid a chain of four dependent 128-bit multiplies.
constexpr auto m = PairEngine::step();
for (int i=0; i<Batch::maxN; ++i) {
    PairEngine start(rng);
    draws->seeds[i] = start.checkpoint();
    // Two buffered strand bits let us test both zero-count draws. A
    // refill or an event goes through the normal interleaved draw path.
    if (bits >= 4) {  // Eidos_RandomBool stores a sentinel above the available bits.
        auto third = start.jump(m*m*m);
        auto fourth = start.jump(m*m*m*m);
        if (third.countDraw() <= limit && fourth.countDraw() <= limit) {
            rng = fourth;
            draws->flags[2*i] = bits & 1;
            draws->flags[2*i+1] = (bits>>1) & 1;
            bits >>= 2;
            continue;
        }
    }
    rng = start.jump(m*m);
    gametes(i);
}
