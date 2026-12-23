#pragma once

// Included in slim_gpu::deme_draws after the PCG adapter. Keep the
// lookahead on the raw stream, independent of deme sizes and the
// variable-length multinomial draws interleaved with gamete sampling.
struct CrossoverStream {
    WFCrossoverModel model{};
    std::vector<WFCrossoverSpan> spans;
    const uint16_t *steps = nullptr;
    ParentSeed startPage{}, nextPage{};
    int width = 0, stride=0;
    bool active = false;

    void begin(int tiles,int length,uint64_t limit,double rate,double zero) {
        active = true;
        steps = nullptr;
        width = 4096*std::min(1024,std::max(16,tiles));
        // The next 63 gametes consume one refill plus a count per
        // gamete, one conditional draw per nonzero count, and two
        // variates per crossover. Use the expectation only to prefetch.
        stride=int(1.+63.*(2.-zero+2.*rate));
        model.limit = limit;
        model.length = length;
        model.scale = UINT64_MAX/length;
        model.cdf[0] = zero;
        double p = zero;
        for (int i=1;i<=WFCrossoverModel::maxCuts;++i) {
            p *= rate/i;
            model.cdf[i] = model.cdf[i-1]+p;
        }
    }

    bool advance(int first,int stop,int &cursor,const WFJumps &powers,std::vector<uint64_t> &words) {
        auto &rng = EIDOS_STATE_RNG(0)->pcg64_rng_;
        auto &bits = EIDOS_STATE_RNG(0)->random_bool_bit_buffer_;
        for (int j=first;j<stop;) {
            if (bits==1) {
                bits=rng() | (1ull<<63);
                words.push_back(bits);
                ++cursor;
            }
            // A 63-count span uses at most 63*(2+2*maxCuts) draws.
            // Read through page boundaries using a fresh exact seed.
            constexpr int maxSpan = 63*(2+2*WFCrossoverModel::maxCuts);
            static_assert(maxSpan<4096 && maxSpan/9<256,"crossover skip table too small");
            auto start=PairEngine(rng);
            // Leave one tile of overlap so even the last 63-count
            // group can finish in the page where it started.
            if (!steps || cursor>=width-4096) {
                if (steps) {
                    cursor-=width-4096;
                    startPage=nextPage;
                } else {
                    cursor=0;
                    startPage=start.checkpoint();
                }
                nextPage=PairEngine(startPage).jump(powers.base[width/4096-1]).checkpoint();
                steps=wfCrossoverSteps(width,startPage,nextPage,model,powers);
            }
            int count=std::min(stop-j,63-__builtin_clzll(bits));
            int delta = 0;
            if (count==63) {
#if defined(__GNUC__)
                int ahead=cursor+5*stride;
                if (ahead+64<width) {
                    for (int offset=-64;offset<=64;offset+=32)
                        __builtin_prefetch(steps+ahead+offset,0,1);
                }
#endif
                delta = int(steps[cursor]>>5);
                if (!delta) return false;
            } else {
                for (int k=0;k<count;++k) {
                    int step=steps[cursor+delta]&31;
                    if (!step) return false;
                    delta+=step==1 ? 1 : 2*step;
                }
            }
            spans.push_back({start.checkpoint(),j,count});
            bits>>=count;
            rng=start.jump(powers.local[delta]);
            cursor+=delta;
            j+=count;
        }
        return true;
    }

    void submit(int total,const std::vector<WindowCut> &cuts,bool audit) {
        auto &win=treeWindow();
        int extra=0;
        int added=wfCrossoverCuts(model,spans.data(),int(spans.size()),total,extra,
                                  cuts.data(),int(cuts.size()),audit);
        if (audit) {
            std::vector<WFEdge> check(extra);
            if (extra) wfReadExtraEdges(check.data(),extra);
            if (added<0 || win.extra.size()!=check.size() ||
                (extra && std::memcmp(win.extra.data(),check.data(),extra*sizeof(WFEdge))))
                EIDOS_TERMINATION << "GPU WF dense crossover mismatch." << EidosTerminate();
        } else {
            generationLoop().crossovers+=added;
            win.edgeCount+=added;
            win.deviceExtras=extra;
        }
    }
};
