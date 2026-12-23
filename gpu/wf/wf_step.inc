// A single weighted population can reuse its CUDA fitness batch.
// Otherwise import the live parental runs in population-map order.
#include "gpu/common/pair_engine.inc"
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
    loop.females = females;
    loop.uniform = uniform;
    int entries = mutation_block_->last_used_index_+1;
    if (uniform || structured) {
#include "gpu/wf/wf_host_seed.inc"
    } else {
        wfStart(wfN(),females,plan.tick&1,tallyArena().offset,plan.longest,entries,powers,
                registry,registered,p_subpop.cached_parental_fitness_,nullptr);
    }
    loop.structured = structured;
    loop.active = true;
    ++loop.starts;
    if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
        std::cerr << "WF_COHORT " << community_.Tick() << " " << wfN() << std::endl;
    loop.consecutive = 0;
    loop.renewPool = true;
    loop.retire = [this]() {
#include "gpu/wf/wf_retire.inc"
    };
    loop.restore = [this](bool weightsOnly) {
#include "gpu/wf/wf_restore.inc"
    };
}
bool transition = structured && layout.resized;
bool fullWindow = treeWindow().full(structured ? 2*layout.children : wfHaplosomes());
// A size change requires a fence before reallocating the CUDA parent
// arrays. The next generation's host draws only need the new layout.
// Until registry maintenance the chromosome still has the number of
// haplosomes being retired, even though the next cohort is being staged.
static const bool audit = std::getenv("SLIM_GPU_CHECK_LOOP") != nullptr;
if (fullWindow || (transition && (audit || !wfPool().active()))) loop.drain();
// A fixation materializes the registry for stock substitution handling.
// Resume deferred births only at a clean generation boundary. In
// particular, a mid-step drain can have unregistered events in flight.
if (loop.renewPool && !loop.pending) {
    loop.renewPool = false;
    int registered;
    const auto *registry = chr.MutationRegistry(&registered);
    resident_pool::begin(*this,&p_subpop,chr,registered,registry);
    if (std::getenv("SLIM_GPU_TREE_TIMING"))
        std::fprintf(stderr,"WF_POOL %d %d %d\n",int(community_.Tick()),int(wfPool().active()),registered);
    if (wfPool().active()) wfPool().write = [this](bool liveOnly) {
        auto &win = treeWindow();
        auto &dest = *static_cast<tsk_table_collection_t *>(treeRequest().tables);
        resident_pool::writeSites(dest,mutation_block_,liveOnly,[&](const WFPool::Row &row) {
            return win.timeForNode(row.node);
        },species_.Chromosomes()[0]);
    };
}
loop.fitnessReady = false;
loop.appended = false;
if (structured) {
    auto &win = treeWindow();
    if (fullWindow) win.flush();
    int previous = wfN();
    plan.size = 2*layout.children;
    loop.females = layout.nextFemales;
    if (recordTrees) layout.beginTrees(species_,chr,previous,layout.children,win.nodeCount());
} else {
#include "gpu/trees/window_begin.inc"
}
auto &window = treeWindow();
const bool bufferedTrees = recordTrees;
int generation = bufferedTrees ? int(window.rows.size())-1 : -1;
const int windowOffset = bufferedTrees ? window.start(generation) : -1;
bool states = bufferedTrees && species_.RecordingTreeSequenceMutations();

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
auto originID = [&](int j) { return structured ? layout.origin(j) : source_subpop.subpopulation_id_; };
auto deferMutation = [&](int j,int pos,MutationType *type) {
    added.push_back(resident_pool::reserve(mutation_block_,community_.Tick(),j,pos,type,originID(j)));
};
auto mutationAt = [&](int j,std::pair<slim_position_t,GenomicElement *> &position) {
    if (pool.active()) {
        deferMutation(j,int(position.first),position.second->genomic_element_type_ptr_->DrawMutationType());
        return;
    }
    MutationIndex id = chr.DrawNewMutation(position,originID(j),community_.Tick());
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
                if (right>left) window.extra.push_back({left,right,k&1,windowOffset+j});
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
#include "gpu/wf/wf_draws.inc"
}
if (bufferedTrees) window.edgeCount += wfHaplosomes()+int(breakpoints.size());
int high = mutation_block_->last_used_index_+1;
if (loop.pending && (transition || !wfFits(int(changes.size()),int(added.size()),high))) loop.drain();
{
    TreeClock timer("wf_step");
    wfEnqueue(loop.pending,windowOffset,states,audit,spans.data(),int(spans.size()),changes.data(),int(changes.size()),
              breakpoints.data(),int(breakpoints.size()),added.data(),int(added.size()),maxNew,high,timeline,
              structured ? WFGroups{layout.groups.data(),int(layout.groups.size())} : WFGroups{},
              transition ? WFResize{layout.next.data(),int(layout.next.size()),layout.children} : WFResize{});
}
auto &queued = loop.queue[loop.pending++];
queued.tick = community_.Tick();
queued.generation = generation;
queued.states = states;
queued.added.swap(added);
loop.spans += timeline.powers ? 1 : int(spans.size());
if (audit) {
    queued.verify.swap(spans);
    if (structured) {
        queued.groups=layout.groups;
        queued.demes=layout.parents;
    } else {
        queued.groups.clear();
        queued.demes.clear();
    }
}
plan.tick = community_.Tick();
plan.recorded = 0;
++loop.steps;
if (structured) {
    ++loop.demeSteps;
    loop.migrantSteps+=layout.migration;
    loop.resizeSteps+=transition;
    layout.advance();
    loop.demeBirths+=wfN();
}
if (females) {
    if (uniform) ++loop.uniformSexSteps;
    else ++loop.weightedSexSteps;
}
loop.longest = std::max(loop.longest,++loop.consecutive);
