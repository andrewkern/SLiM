// Sparse scans return candidate events in PCG order. For high rates or
// a host scan, checkpoint each interval between events and refills.
auto &rng = rng_state->pcg64_rng_;
auto &bits = rng_state->random_bool_bit_buffer_;
WFSingle model{};
const double mutationRate = chr.overall_mutation_rate_H_, crossoverRate = chr.overall_recombination_rate_H_;
model.zero[0] = Eidos_FastRandomPoisson_PRECALCULATE(crossoverRate);
model.zero[1] = Eidos_FastRandomPoisson_PRECALCULATE(mutationRate);
double p0, pBreak, pMut;
chr._InitializeJointProbabilities(mutationRate,model.zero[1],crossoverRate,model.zero[0],p0,pBreak,pMut);
model.limit = uint64_t(p0*9007199254740992.);
model.breakpoint = uint64_t(pBreak*9007199254740992.);
model.mutation = uint64_t(pMut*9007199254740992.);
uint64_t limit = model.limit;
// Reserve the two high bits for gamete side and event type.
if (chr.last_position_<(1<<30)-1 && !std::getenv("SLIM_GPU_HOST_POSITIONS")) {
    if (chr.recombination_end_positions_H_.size()==1 && crossoverRate>0 && crossoverRate<=250) {
        model.start[0] = 1;
        model.length[0] = int(chr.recombination_end_positions_H_[0]);
    }
    if (chr.mutation_end_positions_H_.size()==1 && chr.GenomicElements().size()==1 &&
        mutationRate>0 && mutationRate<=250) {
        auto *element = chr.GenomicElements()[0];
        model.start[1] = int(element->start_position_);
        model.length[1] = int(element->end_position_-element->start_position_+1);
    }
    for (int k=0;k<2;++k) {
        if (model.length[k]) model.scale[k] = UINT64_MAX/model.length[k];
        model.one[k] = model.zero[k]+model.zero[k]*(k ? mutationRate : crossoverRate);
    }
}
constexpr auto m = PairEngine::step();
constexpr auto four = m*m*m*m;
struct Scan {
    WFJumps jumps;
    decltype(PairEngine::step()) step[128];
    const WFPage *pages = nullptr;
    const WFJumps *devicePowers = nullptr;
    WFSingle pageModel{};
    int8_t ordinal[64][254];
    const WFWord *masks = nullptr;
    ParentSeed expected{};
    int cursor = 0, tiles = 0;
    Scan() {
        // 63 pairs use 126 count draws, 126 parent draws and two
        // strand refills. Invert this schedule for every initial phase.
        std::memset(ordinal,-1,sizeof(ordinal));
        for (int b=0;b<64;++b)
            for (int j=0;j<126;++j)
                ordinal[b][j+(j&~1)+2+(j+63-b)/63] = int8_t(j);
        step[0] = 1;
        for (int i=1;i<128;++i) step[i] = step[i-1]*PairEngine::step();
        PairEngine initial(ParentSeed{1,0});
        for (auto &p : jumps.local) {
            p = initial.checkpoint();
            initial = initial.jump(step[1]);
        }
        auto stride = step[4];
        for (int k=0;k<10;++k) stride *= stride;
        initial = PairEngine(ParentSeed{1,0});
        for (auto &p : jumps.base) {
            p = initial.checkpoint();
            initial = initial.jump(stride);
        }
    }
    int skip(ParentSeed seed,const WFSingle &spec) {
        const int wfScanWords = tiles*32;
        if (!masks || cursor+256>=wfScanWords*128) {
            masks = wfEventFlags(tiles,seed,spec,jumps);
            cursor = 0;
        }
        // Two parent draws precede the first count. Each bit tests a
        // pair of adjacent count draws with a stride of four steps.
        int q = cursor+2;
        auto *pair = masks+(q&3)*wfScanWords+q/128;
        uint64_t word = uint64_t(pair[0].events) | (uint64_t(pair[1].events)<<32);
        return __builtin_ctz(unsigned(word>>((q/4)&31)) | (1u<<31));
    }
    unsigned single() const {
        const int wfScanWords = tiles*32;
        int q = cursor+2;
        auto &word = masks[(q&3)*wfScanWords+q/128];
        int rank = __builtin_popcount(word.events & ((1u<<((q/4)&31))-1));
        return rank<2 ? word.position[rank] : 0;
    }
    void account(const PairEngine &before,ParentSeed after,bool refill) {
        // Extra draws depend on breakpoint multiplicity and the outcome
        // of stock rejection samplers. Test forward jumps with both words.
        auto seed = before.checkpoint();
        for (int k=refill ? 5 : 7;k<32;++k) {
            if (seed.low*uint64_t(step[k])==after.low &&
                before.jump(step[k]).checkpoint().high==after.high) {
                cursor += k;
                return;
            }
        }
        // A long rejection sequence simply begins a fresh exact map.
        masks = nullptr;
    }
};
static Scan scan;
static const bool scanEnabled = !std::getenv("SLIM_GPU_HOST_SCAN");
auto initial = PairEngine(rng).checkpoint();
if (!loop.consecutive || scan.tiles!=wfLookahead(wfN()) || initial.low!=scan.expected.low || initial.high!=scan.expected.high) {
    scan.tiles = wfLookahead(wfN());
    scan.masks = nullptr;
    scan.pages = nullptr;
}
spans.clear();
static const bool sparse = !std::getenv("SLIM_GPU_LEGACY_SPANS");
// Keep the expected number of candidates below 31 per 48-entry page.
if (scanEnabled && sparse && mutationRate+crossoverRate<=0.03) {
    scan.masks = nullptr;
#include "wf_sparse.inc"
} else {
    scan.pages = nullptr;
    for (int i=0;i<wfN();) {
        int first = i;
        WFSpan span{PairEngine(rng).checkpoint(),bits,first,0};
        // The position of the sentinel gives the count of available strands.
        int end = std::min(wfN(),i+(63-__builtin_clzll(bits))/2);
        PairEngine start(rng);
        if (scanEnabled) {
            int count = std::min(end-i,scan.skip(span.seed,model));
            i += count;
            start = start.jump(scan.step[4*count]);
            scan.cursor += 4*count;
        }
        if (!scanEnabled || audit) {
            int expected = first;
            PairEngine checkStart(rng);
            while (expected<end) {
                auto a = checkStart.jump(m*m*m);
                auto b = checkStart.jump(four);
                if (a.countDraw()>limit || b.countDraw()>limit) break;
                checkStart = b;
                ++expected;
            }
            if (scanEnabled && (expected!=i || !(checkStart==start))) std::abort();
            i = expected;
            start = checkStart;
        }
        int shift = (i-first)*2;
        bits >>= shift;
        rng = start;
        if (i<wfN()) {
            bool refill = i==end;
            unsigned single = !refill && scanEnabled ? scan.single() : 0;
            if (single) {
#include "wf_single.inc"
            } else {
                rng = start.jump(m*m);
                uint64_t strands = gametes(i,0);
                span.bits = (span.bits & ((uint64_t(1)<<shift)-1)) | (strands<<shift);
            }
            ++i;
            if (scanEnabled) scan.account(start,PairEngine(rng).checkpoint(),refill);
        }
        span.pairs = i-first;
        spans.push_back(span);
    }
}
scan.expected = PairEngine(rng).checkpoint();
