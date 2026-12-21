// Snapshot the bundled engine through its protected state on a copy.
// Do not assume anything about the in-memory layout of Eidos_RNG_State.
struct PairEngine : EidosRNG_64_bit {
    explicit PairEngine(const EidosRNG_64_bit &rng) : EidosRNG_64_bit(rng) {}
    explicit PairEngine(ParentSeed s) { state_ = (state_type(s.high)<<64) | s.low; }
    static constexpr state_type step() { return multiplier(); }
    PairEngine jump(state_type factor) const {
        PairEngine next(*this);
        next.state_ *= factor;
        return next;
    }
    uint64_t countDraw() const { return output(state_) >> 11; }
    ParentSeed checkpoint() const { return {uint64_t(state_),uint64_t(state_>>64)}; }
};
static_assert(std::is_same<EidosRNG_64_bit,pcg64_fast>::value,"CUDA parent draws require PCG64 fast");
static const bool checkPairs = std::getenv("SLIM_GPU_CHECK_PAIRS") != nullptr;
static const bool hostPairs = std::getenv("SLIM_GPU_HOST_PAIRS") != nullptr;
const bool replay = deviceInputs && !hostPairs && chr.UsingSingleRecombinationMap() && chr.UsingSingleMutationMap();
draws->replay = replay;
auto replayUniform = [&](int j) {
    PairEngine copy(draws->seeds[j/2]);
    if (j&1) copy();
    return Eidos_rng_uniform_doubleCO(copy);
};
