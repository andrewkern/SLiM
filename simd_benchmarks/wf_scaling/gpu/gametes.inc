// Only call from the specialized, fixed-size one-autosome loop. Do not
// leave a deferred generation visible to arbitrary user callbacks.
auto &view = flatGeneration();
bool eligible = (flatEnabled() || editsEnabled()) && chr.last_position_ < INT32_MAX &&
    !source_subpop.selfing_fraction_ && !source_subpop.female_clone_fraction_ &&
    source_subpop.migrant_fractions_.empty() && !source_subpop.CouldContainNullHaplosomes();
if (eligible) {
    for (auto *block : community_.AllScriptBlocks())
        if (block->type_ > SLiMEidosBlockType::SLiMEidosInitializeCallback &&
            block->type_ != SLiMEidosBlockType::SLiMEidosUserDefinedFunction)
            eligible = false;
    for (auto *type : species_.MutationTypes()) {
        if (type->stack_policy_ != MutationStackPolicy::kStack) eligible = false;
        for (const auto &dist : type->effect_size_distributions_)
            if (dist.DES_type_ == DESType::kScript) eligible = false;
    }
}
if (!eligible) view.flush();
bool defer = eligible && flatEnabled();
EditBatch *edits = eligible && editsEnabled() ? editBatch() : nullptr;
static const bool residentRequested = std::getenv("SLIM_GPU_RESIDENT_EDITS") != nullptr;
bool residentEdits = defer && edits && residentRequested;
int editCount = 0, outputSize = 0;
bool deviceInputs = false;
struct Pending {
    MutationRun *result;
    const MutationRun *left, *right;
};
static Pending pending[EditBatch::capacity];
static std::vector<slim_position_t> cuts;
static std::vector<std::pair<slim_position_t, GenomicElement *>> positions;
auto queueEdit = [&](int j, Haplosome *childHap, const MutationRun *left, const MutationRun *right) {
    // Decide on fallback before consuming any additional RNG values.
    if (!edits || state.mutations>1 || state.breaks>1 || editCount==EditBatch::capacity)
        return false;
    auto range = [](const MutationRun *run) -> Range {
        if (run->gpu_all_ & deviceOnly) return {int(uint32_t(run->gpu_all_)), runLength(run)};
        if (!run->size()) return {0,0};
        if (uint32_t(run->gpu_all_ >> 32) != tallyArena().generation) return {-1,0};
        return {int(uint32_t(run->gpu_all_)), run->size()};
    };
    // A device input carries the child slot. The warp resolves both
    // complete ranges from the GPU parent selection and fitness map.
    Range a = deviceInputs ? Range{j,0} : range(left);
    Range b = !deviceInputs && state.breaks ? range(right) : Range{0,0};
    int capacity = a.length+b.length+state.mutations;
    if (a.start<0 || b.start<0 || capacity> EditBatch::maxIDs-outputSize) return false;

    GameteEdit &edit = edits->edits[editCount];
    edit = {a, b, -1, -1, -1, outputSize};
    if (state.breaks) {
        cuts.clear();
        chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite, 1, cuts);
        if (cuts.size()!=1) std::abort();
        edit.breakpoint = int(cuts[0]);
    }
    if (state.mutations) {
        positions.clear();
        if (chr.DrawSortedUniquedMutationPositions(1, IndividualSex::kHermaphrodite, positions)!=1)
            std::abort();
        edit.mutation = chr.DrawNewMutation(positions[0], source_subpop.subpopulation_id_, community_.Tick());
        auto *mutation = mutation_block_->mutation_buffer_+edit.mutation;
        edit.position = int(mutation->position_);
        chr.MutationRegistryAdd_PARALLEL(mutation, true);
    }
    auto &context = chr.ChromosomeMutationRunContextForMutationRunIndex(0);
    auto *result = childHap ? childHap->WillCreateRun_LOCKED(0, context) : MutationRun::NewMutationRun_LOCKED(context);
    pending[editCount++] = {result, left, right};
    outputSize += capacity;
    return true;
};
