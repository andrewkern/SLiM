// Drop the two parent draws and the periodic strand draws by inverting
// the 254-draw schedule. Each accepted event moves the remaining schedule
// by exactly the number of extra draws consumed by the stock samplers.
const int remaining = 63-__builtin_clzll(bits);
const int total = wfHaplosomes();
const int refills = (total+62-remaining)/63;
const int regular = 2*total+refills;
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
// When all mutations share one genomic element, CUDA can also resolve
// the type. Its alias table is invariant until the next script boundary.
MutationType **choices = nullptr;
if (pool.active() && model.length[1]) {
    auto &element = *chr.GenomicElements()[0]->genomic_element_type_ptr_;
    int size = int(element.mutation_type_ptrs_.size());
    if (size && size<=WFSingle::maxTypes) {
        choices = element.mutation_type_ptrs_.data();
        if (scan.pages && scan.pageModel.types==size) {
            model = scan.pageModel;
        } else {
            auto *aliases = gsl_ran_discrete_preproc(size,element.mutation_fractions_.data());
            model.types = size;
            for (int i=0;i<size;++i) {
                model.threshold[i] = aliases->F[i];
                model.alias[i] = int(aliases->A[i]);
            }
            gsl_ran_discrete_free(aliases);
        }
    }
}
int extra = 0, last = -1;
auto accept = [&](int raw,unsigned single,int choice) {
    int v = raw-extra;
    if (v<=last || v>=regular) return;
    int h = ordinal[v%254];
    if (h<0) return;
    int j = (v/254)*126+h;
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
while (page*wfPageSize-scan.cursor<regular+extra) {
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
    ++page;
}
scan.cursor += regular+extra;
// Leave the exact stock bit-buffer and PCG state available at every
// script boundary, including when the final refill split a pair.
if (refills) {
    int j = remaining+63*(refills-1);
    auto i = changes.size();
    while (i && changes[i-1].child>=j) --i;
    int offset = j+(j&~1)+2+refills-1+(i ? changes[i-1].draws : 0);
    auto source = at(offset);
    bits = (source() | (uint64_t(1)<<63))>>(total-j);
} else {
    bits >>= total%64;
}
rng = at(regular+extra);
if (audit) {
#include "wf_audit_draws.inc"
}
