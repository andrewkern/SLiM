// Recover the count slots between strand refills and weighted parent
// draws. Each event shifts the remaining schedule by the number of
// extra draws consumed by the stock samplers.
const int remaining = 63-__builtin_clzll(bits);
const int total = wfHaplosomes();
const int refills = (total+62-remaining)/63;
const int regular = (loop.uniform ? total : 2*total)+refills;
auto *ordinal = scan.ordinal[remaining];
const PairEngine origin(initial);
auto at = [&](int steps) {
    if (steps<4096*wfScanTiles)
        return origin.jump(scan.jumps.local[steps%4096]).jump(scan.jumps.base[steps/4096]);
    auto factor = m;
    PairEngine out = origin;
    for (;steps;steps>>=1) {
        if (steps&1) out = out.jump(factor);
        factor *= factor;
    }
    return out;
};
auto consumed = [&](PairEngine before) {
    PairEngine after(rng);
    if (before.jump(scan.step[4])==after) return 4;
    if (before.jump(scan.step[7])==after) return 7;
    int k = 0;
    while (!(before==after)) {
        before();
        ++k;
    }
    return k;
};
MutationType **choices = pool.active() ? resolveTypes(scan.pages ? &scan.pageModel : nullptr) : nullptr;
int extra = 0, last = -1, endDraw = 0;
auto accept = [&](int raw,unsigned single,int choice) {
    int v = raw-extra;
    if (v<=last || v>=endDraw) return;
    int j;
    if (loop.uniform) {
        // Each 64-draw period is 63 counts and one strand refill.
        int phase = v%64;
        if (phase==remaining) return;
        j = (v/64)*63+phase-int(phase>remaining);
    } else {
        int h = ordinal[v%254];
        if (h<0) return;
        j = (v/254)*126+h;
    }
    last = v;
    if (single) {
        bool mut = single>>31;
        int pos = int(single&0x3fffffff)-1;
        changes.push_back({j,int(breakpoints.size()),int(!mut),int(added.size()),int(mut),0});
        if (mut) {
            if (choice && choices[choice-1]->all_neutral_DES_) {
                deferMutation(j,pos,choices[choice-1]);
                extra += 4;
            } else {
                auto count = at(raw+1);
                if (choice) {
                    rng = count.jump(four);
                    deferMutation(j,pos,choices[choice-1]);
                } else {
                    rng = count.jump(m*m*m);
                    std::pair<slim_position_t,GenomicElement *> site(pos,chr.GenomicElements()[0]);
                    mutationAt(j,site);
                }
                extra += consumed(count);
            }
            maxNew = std::max(maxNew,1);
            ++loop.mutations;
        } else {
            breakpoints.push_back(pos);
            ++loop.crossovers;
            extra += 3;
        }
    } else {
        auto before = at(raw);
        rng = before;
        drawGamete(j);
        extra += consumed(before.jump(m));
    }
    changes.back().draws = extra;
};

if (std::memcmp(&scan.pageModel,&model,sizeof(model))) {
    scan.pages = nullptr;
    scan.pageModel = model;
}
const int wfPages = scan.tiles*4;
const int width = wfPages*wfPageSize;
if (!scan.pages || scan.cursor>=width) {
    scan.pages = wfEventPages(wfPages,initial,at(width).checkpoint(),model,scan.jumps,scan.devicePowers);
    scan.cursor = 0;
}
timeline = {initial,bits,remaining,scan.devicePowers};
int page = scan.cursor/wfPageSize;
layout.intervals(species_,structured,[&](int begin,int stop,const EidosRNG_64_bit &before) {
    // A multinomial consumes a variable number of PCG64 draws. Treat
    // those as a shift just before the first parental draw in the group.
    // A page straddling this boundary must be reconsidered in its new
    // phase, ignoring candidate slots in the preceding interval.
    last = endDraw-1;
    if (structured && !(before==rng)) {
        extra += consumed(PairEngine(before));
        changes.push_back({2*begin-1,-1,0,0,0,extra});
    }
    endDraw = (loop.uniform ? 2 : 4)*stop+(2*stop+62-remaining)/63;
    while (page*wfPageSize-scan.cursor<endDraw+extra) {
        if (page==wfPages) {
            scan.cursor -= width;
            scan.pages = wfEventPages(wfPages,at(-scan.cursor).checkpoint(),at(width-scan.cursor).checkpoint(),
                                      model,scan.jumps,scan.devicePowers);
            page = 0;
        }
        auto &chunk = scan.pages[page];
        int base = page*wfPageSize-scan.cursor;
        if (chunk.count>WFPage::capacity) {
            int first = std::max(0,base);
            auto replay = at(first);
            for (int q=first;q<base+wfPageSize;++q)
                if ((replay()>>11)>limit) accept(q,0,0);
        } else {
            for (int k=0;k<chunk.count;++k) {
                auto &event = chunk.events[k];
                accept(base+event.offset,event.position,event.type);
            }
        }
        if (base+wfPageSize>endDraw+extra) break;
        ++page;
    }
    if (stop<wfN()) rng = at(endDraw+extra);
});
scan.cursor += regular+extra;
// Leave the exact stock bit-buffer and PCG state available at every
// script boundary, including when the final refill split a pair.
if (refills) {
    int j = remaining+63*(refills-1);
    auto i = changes.size();
    while (i && changes[i-1].child>=j) --i;
    int offset = j+(loop.uniform ? 0 : (j&~1)+2)+refills-1+(i ? changes[i-1].draws : 0);
    auto source = at(offset);
    bits = (source() | (uint64_t(1)<<63))>>(total-j);
} else {
    bits >>= total%64;
}
rng = at(regular+extra);
if (audit) {
#include "gpu/wf/wf_audit_draws.inc"
}
