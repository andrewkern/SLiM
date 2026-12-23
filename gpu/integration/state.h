#pragma once
// Host-side state shared by the serial SLiM translation units. CUDA headers
// and CUDA runtime calls stay in the device library.
#include "gpu/common/batch.h"
#include <chrono>
#include <cstring>
#ifdef SLIM_GPU_TIMING
#include "gpu/integration/fitness_timers.h"
#endif

namespace slim_gpu {

// Make all deferred work visible before a script, a consistency check or
// another operation that can access the ordinary SLiM data structures.
inline void restoreWF() {
    generationLoop().flush();
    treeWindow().flush();
    inheritance().invalidate();
}

inline void beforeReproduction(int tick, bool allowLoop) {
    generationLoop().allowed = allowLoop;
    // Separate-sex parents use their own two samplers. They never populate
    // the single-table cache used by the hermaphrodite path.
    if (!allowLoop || inheritance().tick != tick-1 ||
        (!parentState().table && !(generationLoop().active && generationLoop().females))) {
        generationLoop().flush();
        flatGeneration().flush();
    }
}

} // namespace slim_gpu
