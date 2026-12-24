#pragma once
#include "gpu/integration/state.h"
#include "gpu/wf/sample_export.h"
#include "gpu/spatial/spatial_host.h"
#include "gpu/spatial/spatial_observe.h"
#include "gpu/spatial/spatial_log.h"

namespace slim_gpu {

// A false, constant integer guard cannot observe the population. The
// deme loops can also keep pending state through size and rate changes.
// Eidos evaluates every event. Recheck the bindings at each tick.
inline bool deferredWFEvents(Community &community,const std::vector<SLiMEidosBlock *> &blocks,SampleExport *output=nullptr) {
    if (!generationLoop().active) return false;
    using Token = EidosTokenType;
    auto &symbols = community.SymbolTable();
    DemeEvent events(community);
    for (auto *block : blocks) {
        if (!block->block_active_) continue;
        if (output ? output->permits(*block) : generationLoop().canResize() && events.allows(*block)) continue;
        const auto &body = block->compound_statement_node_->children_;
        if (body.size()!=1 || body[0]->token_->token_type_!=Token::kTokenIf ||
            body[0]->children_.size()!=2) return false;  // no else branch
        auto *test = body[0]->children_[0];
        if (test->token_->token_type_!=Token::kTokenGtEq || test->children_.size()!=2) return false;
        auto *lhs = test->children_[0], *rhs = test->children_[1];
        bool fixed = false;
        if (lhs->token_->token_type_!=Token::kTokenIdentifier || lhs->cached_stringID_==gID_self ||
            rhs->token_->token_type_!=Token::kTokenNumber ||
            !symbols.ContainsSymbol_IsConstant(lhs->cached_stringID_,&fixed) || !fixed) return false;
        const auto *left = symbols.GetValueRawOrRaiseForASTNode(lhs);
        const auto *right = rhs->cached_literal_value_.get();
        if (!right || left->Type()!=EidosValueType::kValueInt || right->Type()!=EidosValueType::kValueInt ||
            left->Count()!=1 || left->DimensionCount()!=1 ||
            left->IntAtIndex_NOCAST(0,nullptr)>=right->IntAtIndex_NOCAST(0,nullptr)) return false;
    }
    return true;
}

inline bool stageSampleExport(Community &community,const std::vector<SLiMEidosBlock *> &blocks) {
    auto &loop=generationLoop();
    if (!loop.active || !loop.structured || loop.uniform || loop.appended || loop.fitnessReady ||
        treeWindow().rows.empty() || std::getenv("SLIM_GPU_HOST_EXPORT")) return false;
    SampleExport output(community);
    if (!deferredWFEvents(community,blocks,&output) || !output.finished) return false;
    loop.drain();
    if (!geneticDemes().exposeCohort(*community.AllSpecies()[0],false)) return false;
    loop.terminalExport=true;
    if (std::getenv("SLIM_GPU_TRACE_BATCHES")) std::cerr << "WF_SAMPLE_EXPORT " << community.Tick() << std::endl;
    return true;
}

} // namespace slim_gpu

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

    // On the first tick the population and its bounds do not exist
    // until first() has run. Accept only a final evaluate() block.
    void afterSetup(Community &community,const std::vector<SLiMEidosBlock *> &first) {
        if (first.empty() || ready || state.active()) return;
        ready=plan.prepare(community,{first.back()},true);
        if (state.trace) std::fprintf(stderr,"SPATIAL_SETUP %d\n",int(ready));
    }

    bool advance() { return ready && state.advance(plan, tick); }
};

} // namespace spatial
