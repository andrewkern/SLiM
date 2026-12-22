#pragma once
#include "gpu/spatial/spatial.h"

namespace spatial {

inline void checkNearest(const GPUNeighbors *found, int receiver, Subpopulation &deme,
                         EidosValue_Object &result) {
    if (found && (result.Count() != int(found->nearest >= 0) ||
                  (found->nearest >= 0 && result.ObjectData()[0] != deme.parent_individuals_[found->nearest])))
        EIDOS_TERMINATION << "GPU nearest neighbor mismatch at index " << receiver << EidosTerminate();
}

inline void checkCounts(const GPUNeighbors *found, int n, const double *counts) {
    if (!found) return;
    for (int i = 0; i < n; ++i)
        if (found[i].count != counts[i])
            EIDOS_TERMINATION << "GPU neighbor count mismatch at index " << i << EidosTerminate();
}

} // namespace spatial
