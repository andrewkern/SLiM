// Leave weighting, callback evaluation and the RNG to SLiM.
if (spatiality_==2 && excluded_index>=0 && interaction_callbacks.empty() &&
    if_type_==SpatialKernelType::kNormal && ordered::enabled()) {
    auto it = data_.find(exerter_subpop->subpopulation_id_);
    if (it!=data_.end())
        gpuRow = ordered::cache().query(it->second,kd_root,max_distance_sq_,excluded_index,receiver_position);
}
if (gpuRow && !spatial::verify()) ordered::append(*gpuRow,*sv);
else
