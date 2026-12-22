// nearestNeighbors() uses all individuals, independently of the strength
// function. Only the singleton, same-deme call with count one gets here.
const GPUNeighbors *gpuNearest = nullptr;
if (count==1 && receiver_subpop==exerter_subpop && spatiality_==2 &&
    exerter_subpop_size==exerter_subpop_data.individual_count_ &&
    receiver_index_in_subpop<exerter_subpop_size) {
    auto *neighbors = spatial::query(exerter_subpop_data,max_distance_,max_distance_sq_,"nearest");
    // Stock resolves exact ties by k-d traversal order. Preserve that
    // order by running the original query for this receiver.
    if (neighbors && neighbors[receiver_index_in_subpop].nearest!=GPUNeighbors::Tie) {
        gpuNearest = neighbors+receiver_index_in_subpop;
        if (!spatial::verify()) {
            auto *result = new (gEidosValuePool->AllocateChunk()) EidosValue_Object(gSLiM_Individual_Class);
            if (gpuNearest->nearest>=0)
                result->push_object_element_NORR(exerter_subpop->parent_individuals_[gpuNearest->nearest]);
            return EidosValue_SP(result);
        }
    }
}
