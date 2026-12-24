// Each evaluate() creates a snapshot of the positions. SLiM keeps them
// frozen for all queries until re-evaluation, invalidation or destruction.
#pragma once
#include "gpu/common/runtime.h"
#include "gpu/spatial/spatial_mates.h"
bool gpuFindNeighbors(const double *positions, int n, double width, double height,
                      double radius, double radiusSquared, GPUNeighbors *output);

#ifndef __CUDACC__
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include "gpu/spatial/ordered/cache.h"
#include <vector>

namespace spatial {
int integralSide();
using Snapshots = std::map<const double *,std::vector<GPUNeighbors>>;
static Snapshots snapshots;
// A fused reproduction block can only use the evaluated snapshot for
// its own interaction and subpopulation. Clear the view on invalidation.
struct Evaluation {
    const InteractionType *interaction;
    const Subpopulation *deme;
    const InteractionsData *data;
    const double *positions;
    double radius, squared;
    bool density;
};
static Evaluation last{};
// SLiM owns the position array. Forget our view before SLiM frees it.
static void forget(const double *positions) {
    if (last.positions==positions) last = {};
    snapshots.erase(positions);
    ordered::forget(positions);
}
static bool verify() {
    static const bool audit = std::getenv("SLIM_GPU_VERIFY")!=nullptr;
    return audit;
}
// The wrapper calls this only for same-deme 2D queries on a serial build.
// Use the positions copied by evaluate(), even after scripted movements.
static const GPUNeighbors *query(const InteractionsData &data,double radius,double squared,const char *kind) {
#if defined(__FAST_MATH__) || defined(__FMA__)
    // The CUDA distance test matches separate binary64 products and sums.
    return nullptr;
#else
    static_assert(SLIM_MAX_DIMENSIONALITY==3, "Unexpected interaction position stride");
    static const bool enabled = slim_gpu::runtime.use("SLIM_GPU_SPATIAL");
    if (!enabled || !data.periodic_x_ || !data.periodic_y_ ||
        data.individual_count_<=1 || data.individual_count_>INT_MAX/9 ||
        !data.evaluation_interaction_callbacks_.empty()) return nullptr;
    auto it = snapshots.find(data.positions_);
    if (it!=snapshots.end()) return it->second.empty() ? nullptr : it->second.data();
    auto &neighbors = snapshots[data.positions_];
    neighbors.resize(data.individual_count_);
    if (!gpuFindNeighbors(data.positions_,data.individual_count_,data.bounds_x1_,data.bounds_y1_,
                          radius,squared,neighbors.data())) {
        neighbors.clear();
        return nullptr;
    }
    if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
        std::fprintf(stderr,"SPATIAL_GRID %s %d\n",kind,int(data.individual_count_));
    return neighbors.data();
#endif
}
}
const GPUNeighbors *spatialMates(const InteractionType *interaction, const Subpopulation *deme,
                                 int n, SpatialGridInfo &info) {
    const auto &v = spatial::last;
    if (!interaction || v.interaction!=interaction || v.deme!=deme || spatial::verify() ||
        !v.data->evaluated_ || v.data->positions_!=v.positions || v.data->individual_count_!=n)
        return nullptr;
    info = {v.radius, v.squared, v.data->bounds_x1_, v.data->bounds_y1_, v.density,-1};
    return spatial::query(*v.data,v.radius,v.squared,"nearest");
}
#endif
