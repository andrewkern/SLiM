// A pool index is valid for this generation only. The following mutation
// tally consumes the same weighted ranges before FreeUnusedMutationRuns.
auto &view = flatGeneration();
auto &plan = inheritance();
int n = view.countedPool;
view.countedPool = view.weightedPool = 0;
const int *counts = n && size_t(n)==pool.size() && plan.tick==community_.Tick()-1 &&
    plan.generation==tallyArena().generation && plan.deviceSources &&
    plan.recorded==Inheritance::size ? inheritedCounts(pool.data(),n) : nullptr;
if (counts) {
    for (int i=0; i<n; ++i) {
        const auto *run = pool[i];
        // Snapshot before zeroing so the release compiler can fold the
        // public increment API into one store per pool entry.
        const uint32_t copies = counts[i];
        run->zero_use_count();
        for (uint32_t k=0; k<copies; ++k) run->increment_use_count();
    }
    for (int k=0; k<plan.patches; ++k)
        reinterpret_cast<const MutationRun *>(runs[plan.changed[k]])->increment_use_count();
    view.weightedPool = n;
    static const bool checkCounts = std::getenv("SLIM_GPU_CHECK_COUNTS") != nullptr;
    if (checkCounts) {
        std::vector<uint32_t> expected;
        expected.reserve(n);
        for (const auto *run : pool) {
            expected.push_back(run->use_count());
            run->zero_use_count();
        }
        for (int j=0; j<Inheritance::size; ++j)
            reinterpret_cast<const MutationRun *>(runs[j])->increment_use_count();
        for (int i=0; i<n; ++i)
            if (pool[i]->use_count()!=expected[i]) {
                std::cerr << "Run count mismatch at tick " << community_.Tick() << " slot " << i << std::endl;
                std::abort();
            }
    }
} else {
    for (const auto *run : pool) run->zero_use_count();
    for (int j=0; j<Inheritance::size; ++j)
        reinterpret_cast<const MutationRun *>(runs[j])->increment_use_count();
}
