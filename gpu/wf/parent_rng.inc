#include "gpu/common/pair_engine.inc"
static const bool checkPairs = std::getenv("SLIM_GPU_CHECK_PAIRS") != nullptr;
static const bool hostPairs = std::getenv("SLIM_GPU_HOST_PAIRS") != nullptr;
const bool replay = deviceInputs && !hostPairs && chr.UsingSingleRecombinationMap() && chr.UsingSingleMutationMap();
draws->replay = replay;
auto replayUniform = [&](int j) {
    PairEngine copy(draws->seeds()[j/2]);
    if (j&1) copy();
    return Eidos_rng_uniform_doubleCO(copy);
};
