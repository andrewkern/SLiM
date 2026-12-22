#pragma once
#include "gpu/integration/state.h"
#include "gpu/spatial/spatial_host.h"
#include "gpu/spatial/spatial_observe.h"

namespace spatial {

// One instance spans the first(), reproduction and late() stages. A
// schedule change must restore the resident population before Eidos runs.
struct Tick {
    TreeClock clock;
    Schedule plan;
    Residents &state = residents();
    int tick;
    bool ready = false;

    explicit Tick(int current)
        : clock(current == 1 ? "spatial_initial_tick" : "spatial_other_ticks"), tick(current) {}

    bool prepare(Community &community, const std::vector<SLiMEidosBlock *> &first, bool allowed) {
        ready = allowed && plan.prepare(community, first) && state.resume(plan);
        if (!ready) state.restore(tick);
        return state.active();
    }

    bool advance() { return ready && state.advance(plan, tick); }
};

} // namespace spatial
