// Enter on the previous ordinary CUDA fitness batch. The stock lookup
// remains allocated but is never read for draws while the loop is active.
#include "pair_engine.inc"
auto &loop = generationLoop();
if (!loop.active) {
    ParentSeed powers[32];
    PairEngine power(ParentSeed{1,0});
    for (auto &seed : powers) {
        seed = power.checkpoint();
        for (int k=0;k<4;++k) power();
    }
    int registered;
    const auto *registry = chr.MutationRegistry(&registered);
    wfStart(wfN(),plan.tick&1,tallyArena().offset,plan.longest,mutation_block_->last_used_index_+1,powers,
            registry,registered,p_subpop.cached_parental_fitness_);
    loop.active = true;
    ++loop.starts;
    if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
        std::cerr << "WF_COHORT " << community_.Tick() << " " << wfN() << std::endl;
    loop.consecutive = 0;
    auto *subpop = &p_subpop;
#include "wf_pool_begin.inc"
    loop.retire = [this,subpop]() {
#include "wf_retire.inc"
    };
    loop.restore = [this,subpop]() {
#include "wf_restore.inc"
    };
}
if (treeWindow().rows.size()==windowGenerations) loop.drain();
loop.fitnessReady = false;
#include "window_begin.inc"
int generation = bufferedTrees ? int(window.rows.size())-1 : -1;
bool states = bufferedTrees && species_.RecordingTreeSequenceMutations();

static const bool audit = std::getenv("SLIM_GPU_CHECK_LOOP") != nullptr;
static std::vector<WFNew> added;
static std::vector<WFEdit> changes;
static std::vector<int> breakpoints;
changes.clear();
added.clear();
breakpoints.clear();
static std::vector<WFSpan> spans;
WFTimeline timeline{};
int maxNew = 0;
auto &pool = wfPool();
auto deferMutation = [&](int j,int pos,MutationType *type) {
    int id;
    if (!pool.unused.empty()) {
        id = pool.unused.back();
        pool.unused.pop_back();
    } else {
        id = mutation_block_->NewMutationFromBlock();
        if (id>=int(pool.entries.size())) pool.entries.resize(id+1);
    }
    auto effect = type->all_neutral_DES_ ? slim_effect_t(0) : type->DrawEffectSizeForTrait(0);
    pool.entries[id] = {type,gSLiM_next_mutation_id++,pos,community_.Tick(),effect,WFPool::Fresh};
    float het = std::max(0.f,1.f+type->DefaultDominanceForTrait(0)*effect);
    float hom = std::max(0.f,1.f+effect);
    added.push_back({j,id,{pos,effect==0.f ? -1 : id,het,hom}});
};
auto mutationAt = [&](int j,std::pair<slim_position_t,GenomicElement *> &position) {
    if (pool.active()) {
        deferMutation(j,int(position.first),position.second->genomic_element_type_ptr_->DrawMutationType());
        return;
    }
    MutationIndex id = chr.DrawNewMutation(position,source_subpop.subpopulation_id_,community_.Tick());
    auto *m = mutation_block_->mutation_buffer_+id;
    const auto &t = mutation_block_->TraitInfoForIndex(id)[0];
    added.push_back({j,id,{int(m->position_),m->is_neutral_for_all_traits_ ? -1 : id,
                          t.heterozygous_effect_,t.homozygous_effect_}});
};
auto drawGamete = [&](int j) {
    int mutations, breaks;
    chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite,&mutations,&breaks);
    if (!mutations && !breaks) return;
    WFEdit edit{j,int(breakpoints.size()),0,int(added.size()),0,0};
    if (breaks) {
        cuts.clear();
        chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite,breaks,cuts);
        edit.cuts = int(cuts.size());
        for (auto pos : cuts) breakpoints.push_back(int(pos));
        if (bufferedTrees && edit.cuts>1) {
            int left = 0;
            for (int k=0;k<=edit.cuts;++k) {
                int right = k==edit.cuts ? window.end : int(cuts[k]);
                if (right>left) window.extra.push_back({left,right,k&1,generation*wfHaplosomes()+j});
                left = right;
            }
        }
    }
    if (mutations) {
        positions.clear();
        edit.mutations = chr.DrawSortedUniquedMutationPositions(mutations,IndividualSex::kHermaphrodite,positions);
        maxNew = std::max(maxNew,edit.mutations);
        for (int k=0;k<edit.mutations;++k) mutationAt(j,positions[k]);
    }
    changes.push_back(edit);
};
auto gametes = [&](int i,int firstSide) {
    unsigned strands = 0;
    for (int side=firstSide;side<2;++side) {
        strands |= unsigned(Eidos_RandomBool(rng_state))<<side;
        drawGamete(2*i+side);
    }
    return strands;
};
{
    TreeClock timer("draws");
#include "wf_draws.inc"
}
if (bufferedTrees) window.edgeCount += wfHaplosomes()+int(breakpoints.size());
int high = mutation_block_->last_used_index_+1;
if (loop.pending && !wfFits(int(changes.size()),int(added.size()),high)) loop.drain();
{
    TreeClock timer("wf_step");
    wfEnqueue(loop.pending,generation,states,audit,spans.data(),int(spans.size()),changes.data(),int(changes.size()),
              breakpoints.data(),int(breakpoints.size()),added.data(),int(added.size()),maxNew,high,timeline);
}
auto &queued = loop.queue[loop.pending++];
queued.tick = community_.Tick();
queued.generation = generation;
queued.states = states;
queued.added.swap(added);
loop.spans += timeline.powers ? 1 : int(spans.size());
if (audit) queued.verify.swap(spans);
plan.tick = community_.Tick();
plan.recorded = 0;
++loop.steps;
loop.longest = std::max(loop.longest,++loop.consecutive);
