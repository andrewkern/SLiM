// Use the CUDA snapshot directly for a nearest-mate block. Decide on
// fallback before borrowing the shuffle buffer or drawing either gamete.
auto tryMating = [&]() -> bool {
    if (!std::getenv("SLIM_GPU_SPATIAL") || !std::getenv("SLIM_GPU") ||
        std::getenv("SLIM_GPU_NO_MATING") || parent_subpop_size_<2 || sex_enabled_ ||
        species_.SpatialDimensionality()!=2 || registered_reproduction_callbacks_.size()!=1 ||
        !registered_modify_child_callbacks_.empty() || !registered_mutation_callbacks_.empty() ||
        !registered_recombination_callbacks_.empty()) return false;
    auto *block = registered_reproduction_callbacks_[0];
    spatial::Mating plan;
    if (!block->block_active_ || block->sex_specificity_!=IndividualSex::kUnspecified ||
        !plan.prepare(community_,block->compound_statement_node_)) return false;
    int n = parent_subpop_size_;
    if (plan.countWraps && (tag_value_==SLIM_TAG_UNSET_VALUE || tag_value_>INT64_MAX-n)) return false;
    SpatialGridInfo grid;
    auto *mates = spatialMates(plan.interaction,this,n,grid);
    if (!mates || bounds_x1_!=grid.width || bounds_y1_!=grid.height ||
        plan.sd>std::min(grid.width,grid.height)) return false;
    for (int i=0;i<n;++i)
        if (mates[i].nearest==GPUNeighbors::Tie) return false;
    const int *order = species_.RandomizingCallbackOrder() ? species_.BorrowShuffleBuffer(n) : nullptr;
    gsl_rng *rng = EIDOS_GSL_RNG(0);
    nonWF_offspring_individuals_.reserve(n);
    for (int i=0;i<n;++i) {
        int parent = order ? order[i] : i;
        int mate = mates[parent].nearest;
        if (mate<0) continue;
        auto *mother = parent_individuals_[parent];
        auto *father = parent_individuals_[mate];
        auto *child = (this->*population_.GenerateIndividualCrossed_TEMPLATED)(
            mother,father,IndividualSex::kHermaphrodite);
        nonWF_offspring_individuals_.push_back(child);
        double x = mother->spatial_x_ + (gsl_ran_gaussian_ziggurat(rng,plan.sd)+0.);
        double y = mother->spatial_y_ + (gsl_ran_gaussian_ziggurat(rng,plan.sd)+0.);
        if (plan.countWraps && (x<0. || x>grid.width || y<0. || y>grid.height)) ++tag_value_;
        child->spatial_x_ = spatial::periodic(x,grid.width);
        child->spatial_y_ = spatial::periodic(y,grid.height);
    }
    if (order) species_.ReturnShuffleBuffer();
    if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
        std::fprintf(stderr,"SPATIAL_MATING %d %d %zu\n",community_.Tick(),n,nonWF_offspring_individuals_.size());
    return true;
};
if (tryMating()) return;
