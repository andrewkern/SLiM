// Ordered range queries for the serial engine. SLiM snapshots positions
// at evaluate(). Keep exactly one batch and drop it before invalidation.
#pragma once
#include "gpu/spatial/ordered/ranges.h"
#include "gpu/common/runtime.h"
#include <cfenv>
#include <cstring>
#include <vector>

namespace ordered {
inline bool enabled() {
#if defined(__FAST_MATH__) || defined(__FMA__)
    return false;
#else
    static const bool allowed = !std::getenv("SLIM_GPU_NO_ORDERED");
    return allowed && slim_gpu::runtime.use("SLIM_GPU_SPATIAL");
#endif
}

struct Cache {
    const double *positions = nullptr;
    const SLiM_kdNode *root = nullptr;
    Batch result{};
    double squared = 0.;
    unsigned calls = 0;
    std::vector<int> order;

    bool accepts(const InteractionsData &d) const {
        return enabled() && !d.periodic_x_ && !d.periodic_y_ && d.evaluated_ && d.positions_ &&
               d.individual_count_>=4096 && d.individual_count_<=1000000 &&
               d.evaluation_interaction_callbacks_.empty();
    }
    Batch collect(const InteractionsData &d, double radius2) {
        const int m = d.kd_node_count_EXERTERS_;
        if (!m || !d.kd_root_EXERTERS_ || m>d.individual_count_ || std::fegetround()!=FE_TONEAREST) return {};
        // Array order encodes SLiM's exact median splits, including ties.
        order.resize(m);
        for (int j=0;j<m;++j) order[j] = d.kd_nodes_EXERTERS_[j].individual_index_;
        auto batch = launch(d.positions_,d.individual_count_,order.data(),m,radius2);
        if (batch.rows && std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_RANGES %d %d\n",d.individual_count_,m);
        return batch;
    }
    const Row *query(const InteractionsData &d,const SLiM_kdNode *tree,double radius2,
                     int index,const double *position) {
        if (!accepts(d) || index>=d.individual_count_ || d.positions_+3*index!=position ||
            tree!=d.kd_root_EXERTERS_) return nullptr;
        if (positions!=d.positions_ || tree!=root || squared!=radius2) {
            positions = d.positions_;
            root = tree;
            squared = radius2;
            result = {};
            calls = 0;
        }
        // Avoid paying for a batch when the script requests a few points.
        if (calls<128 && ++calls==128) result = collect(d,radius2);
        return result.rows && result.rows[index].count>=0 ? result.rows+index : nullptr;
    }
};

inline Cache &cache() { static Cache state; return state; }
inline void forget(const double *positions) {
    if (positions && cache().positions==positions) cache().positions = nullptr;
}
inline void append(const Row &row,SparseVector &sv) {
    auto *hits = cache().result.hits;
    for (int j=0;j<row.count;++j) {
        const auto &hit = hits[row.offset+j];
        sv.AddEntryDistance(hit.id,hit.distance);
    }
}
inline void compare(const Row &row,uint32_t nnz,const uint32_t *columns,const float *values) {
    if (int(nnz)!=row.count)
        EIDOS_TERMINATION << "GPU ordered neighbor count mismatch" << EidosTerminate();
    for (uint32_t j=0;j<nnz;++j) {
        const auto &hit = cache().result.hits[row.offset+j];
        if (int(columns[j])!=hit.id || std::memcmp(values+j,&hit.distance,sizeof(float)))
            EIDOS_TERMINATION << "GPU ordered neighbor mismatch" << EidosTerminate();
    }
}
}
