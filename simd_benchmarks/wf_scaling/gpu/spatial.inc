// After SLiM's compatibility and evaluation checks, before building a k-d
// tree. A fixed unit strength makes a sum exactly the number of neighbors.
const GPUNeighbors *gpuCounts = nullptr;
if (receiver_subpop==exerter_subpop && receivers_count>1 &&
    receivers_count==exerter_subpop_data.individual_count_ &&
    spatiality_==2 && if_type_==SpatialKernelType::kFixed && if_param1_==1.0 &&
    !receiver_constraints_.has_constraints_ && !exerter_constraints_.has_constraints_) {
    // Leave subsets, mixed populations, duplicates, permutations and
    // invisible individuals to the ordinary validation and lookup path.
    int i = 0;
    while (i<receivers_count && receivers_data[i]->index_==i &&
           receivers_data[i]->subpopulation_==receiver_subpop) ++i;
    if (i==receivers_count)
        gpuCounts = spatial::query(exerter_subpop_data,max_distance_,max_distance_sq_,"counts");
    if (gpuCounts && !spatial::verify()) {
        auto *result = (new (gEidosValuePool->AllocateChunk()) EidosValue_Float())->resize_no_initialize(receivers_count);
        double *values = result->data_mutable();
        for (int j=0;j<receivers_count;++j) values[j] = gpuCounts[j].count;
        return EidosValue_SP(result);
    }
}
