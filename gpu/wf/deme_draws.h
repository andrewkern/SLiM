#pragma once

// For neutral separate-sex models without forward mutations, the PCG64
// stream is shared by migrant counts, strand refills and recombination.
// Scan raw draws on the GPU, but advance SLiM's actual generator through
// every variable-length GSL call before continuing the scan.
namespace slim_gpu {
namespace deme_draws {
#include "gpu/common/pair_engine.inc"
#include "gpu/wf/crossover_stream.h"

struct Stream {
    WFJumps jumps;
    CrossoverStream dense;
    WFSingle model{};
    const WFPage *pages = nullptr;
    int pageCount = 0, cursor = 0, candidate = 0, index = 0;
    bool sparse = false;
    std::vector<slim_position_t> positions;
    std::vector<WindowCut> cuts;
    std::vector<uint64_t> words;
    int remaining = 0;

    Stream() {
        PairEngine power(ParentSeed{1,0});
        for (auto &item : jumps.local) {
            item = power.checkpoint();
            power = power.jump(PairEngine::step());
        }
        auto stride = power.checkpoint();
        power = PairEngine(ParentSeed{1,0});
        for (auto &item : jumps.base) {
            item = power.checkpoint();
            power = power.jump(stride);
        }
    }

    void begin(Chromosome &chr,int n) {
        pages = nullptr;
        dense.active = false;
        dense.steps = nullptr;
        cursor = 0;
        // Size the lookahead for several generations. Its contents are
        // indexed by raw draws and do not depend on the cohort size.
        pageCount = 4*wfLookahead(n);
        sparse = chr.overall_recombination_rate_H_<=0.03 && !std::getenv("SLIM_GPU_HOST_SCAN");
        double rate = chr.overall_recombination_rate_H_;
        double zero = Eidos_FastRandomPoisson_PRECALCULATE(rate);
        double p0, pBreak, pMut;
        chr._InitializeJointProbabilities(0.,1.,rate,zero,p0,pBreak,pMut);
        model = {};
        model.limit = uint64_t(p0*9007199254740992.);
        model.breakpoint = uint64_t(pBreak*9007199254740992.);
        model.mutation = uint64_t(pMut*9007199254740992.);
        if (chr.last_position_>0 && chr.last_position_<(1<<30)-1 && chr.recombination_end_positions_H_.size()==1 &&
            rate>0 && sparse && !std::getenv("SLIM_GPU_HOST_POSITIONS")) {
            model.start[0] = 1;
            model.length[0] = int(chr.recombination_end_positions_H_[0]);
            model.scale[0] = UINT64_MAX/model.length[0];
            model.zero[0] = zero;
            model.one[0] = zero+zero*rate;
        }
        if (n>=256 && rate>0.03 && rate<=2.0 && chr.last_position_>0 &&
            chr.recombination_end_positions_H_.size()==1 &&
            chr.recombination_end_positions_H_[0]==chr.last_position_ &&
            !std::getenv("SLIM_GPU_HOST_SCAN") && !std::getenv("SLIM_GPU_HOST_POSITIONS"))
            dense.begin(wfLookahead(n),int(chr.last_position_),model.limit,rate,zero);
    }

    // GSL rejection paths can consume an arbitrary number of draws.
    // Walking the copy is cheap for a few calls per deme. A long draw
    // abandons the lookahead rather than depending on a rejection bound.
    void account(PairEngine before,const EidosRNG_64_bit &after) {
        if (!pages && !dense.steps) return;
        for (int k=0;k<64;++k) {
            if (before==after) { cursor += k; return; }
            before();
        }
        pages = nullptr;
        dense.steps = nullptr;
    }

    // Number of count draws we can skip. A full page or a dense map
    // uses the unmodified SLiM sampler for each count in that region.
    int skip(const EidosRNG_64_bit &rng,int requested,unsigned &position) {
        position = 0;
        if (model.limit==(1ull<<53)) return requested;
        if (!sparse) return 0;
        if (!pages || cursor>=pageCount*wfPageSize) {
            PairEngine next(rng);
            next.advance(pageCount*wfPageSize);
            const WFJumps *device = nullptr;
            pages = wfEventPages(pageCount,PairEngine(rng).checkpoint(),next.checkpoint(),model,jumps,device);
            index = candidate = cursor = 0;
        }
        int q = cursor/wfPageSize;
        if (q!=index) { index=q; candidate=0; }
        const WFPage &page = pages[q];
        if (page.count>WFPage::capacity) return 0;
        int offset = cursor%wfPageSize;
        while (candidate<page.count && page.events[candidate].offset<offset) ++candidate;
        if (candidate==page.count) return std::min(requested,wfPageSize-offset);
        auto &event = page.events[candidate];
        if (event.offset==offset) position=event.position;
        return std::min(requested,int(event.offset)-offset);
    }

    void saveCuts(int j,bool recording) {
        if (positions.empty()) return;
        auto &win = treeWindow();
        generationLoop().crossovers += positions.size();
        if (!recording) return;
        win.edgeCount += int(positions.size());
        if (positions.size()==1) {
            cuts.push_back({j,int(positions.front())});
            return;
        }
        cuts.push_back({j,-2});
        int left=0;
        for (size_t k=0;k<=positions.size();++k) {
            int right = k==positions.size() ? win.end : int(positions[k]);
            if (right>left) win.extra.push_back({left,right,int(k&1),j});
            left = right;
        }
    }

    void gametes(Chromosome &chr,int first,int stop,bool recording,bool audit) {
        auto *state = EIDOS_STATE_RNG(0);
        auto &rng = state->pcg64_rng_;
        auto &bits = state->random_bool_bit_buffer_;
        if (!first) {
            remaining = 63-__builtin_clzll(bits);
            words.clear();
            words.push_back(bits);
            cuts.clear();
            dense.spans.clear();
        }
        auto initial=rng;
        uint64_t initialBits=bits;
        if (dense.active) {
            size_t prior=dense.spans.size(), savedWords=words.size();
            if (!dense.advance(first,stop,cursor,jumps,words)) {
                // A rare out-of-range successor: reconstruct earlier
                // intervals from their exact seeds before returning to
                // SLiM for this interval and the rest of the epoch.
                if (!audit && recording) for (size_t k=0;k<prior;++k) {
                    auto &span=dense.spans[k];
                    rng=PairEngine(span.seed);
                    for (int j=span.first;j<span.first+span.count;++j) {
                        int mutations,breaks;
                        chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite,&mutations,&breaks);
                        if (!breaks) continue;
                        positions.clear();
                        chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite,breaks,positions);
                        saveCuts(j,true);
                    }
                }
                dense.active=false;
                dense.steps=nullptr;
                words.resize(savedWords);
                bits=initialBits;
                rng=initial;
            }
        }
        auto cutStart=cuts.size();
        auto extraStart=treeWindow().extra.size();
        if (!dense.active) for (int j=first;j<stop;) {
            if (bits==1) {
                bits=rng() | (1ull<<63);
                words.push_back(bits);
                if (pages) ++cursor;
            }
            int avail = std::min(stop-j,63-__builtin_clzll(bits));
            unsigned position;
            int take=skip(rng,avail,position);
            if (take) {
                rng=PairEngine(rng).jump(jumps.local[take]);
                if (pages) cursor+=take;
                bits>>=take;
                j+=take;
                continue;
            }
            bits>>=1;
            positions.clear();
            if (position) {
                // A single accepted crossover consumes the count, the
                // conditional Poisson draw, interval choice and position.
                positions.push_back(int(position)-1);
                rng=PairEngine(rng).jump(jumps.local[4]);
                cursor+=4;
            } else {
                PairEngine before(rng);
                int mutations,breaks;
                chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite,&mutations,&breaks);
                if (mutations) std::abort();
                if (breaks) chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite,breaks,positions);
                account(before,rng);
            }
            saveCuts(j++,recording);
        }
        if (!audit) return;

        const auto final=rng;
        uint64_t finalBits=bits;
        rng=initial;
        bits=initialBits;
        auto require=[](bool ok) {
            if (!ok) EIDOS_TERMINATION << "GPU WF demographic recombination mismatch." << EidosTerminate();
        };
        for (int j=first;j<stop;++j) {
            int k=j-remaining;
            auto word = k<0 ? words[0]>>j : words[1+k/63]>>(k%63);
            require((word&1)==unsigned(Eidos_RandomBool(state)));
            int mutations,breaks;
            chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite,&mutations,&breaks);
            if (!breaks) continue;
            positions.clear();
            chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite,breaks,positions);
            if (!recording || positions.empty()) continue;
            if (dense.active) saveCuts(j,true);
            require(cutStart<cuts.size() && cuts[cutStart].child==j);
            require(cuts[cutStart++].position==(positions.size()==1 ? int(positions[0]) : -2));
            if (positions.size()>1) for (auto pos:positions) {
                require(extraStart<treeWindow().extra.size() && treeWindow().extra[extraStart++].right==pos);
            }
            if (positions.size()>1) ++extraStart;
        }
        require(rng==final && bits==finalBits && cutStart==cuts.size() && extraStart==treeWindow().extra.size());
    }
};
}
}
