// Process-local acceleration policy. Never add switches to the environment
// inherited by Eidos system() calls or a child SLiM process.
#pragma once
#include <cstdlib>

namespace slim_gpu {

struct Runtime {
    bool enabled = false;
    bool automatic = false;
    bool reports = false;

    // The benchmark harness can explicitly select individual stages. A
    // normal invocation enables all production stages, each of which still
    // checks model eligibility before touching simulation state.
    bool use(const char *stage) const {
        return enabled && (automatic || std::getenv(stage));
    }
};

extern Runtime runtime;
void initializeRuntime();

} // namespace slim_gpu
