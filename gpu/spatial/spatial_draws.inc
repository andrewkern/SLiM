// Realize only exceptional draws on the serial stream. The device has
// marked every raw position that might represent a nonempty gamete or
// a Gaussian rejection. An event consumes its position plus 'extra'
// draws, changing the alignment of all later candidates.
auto &engine = rng->pcg64_rng_;
auto &bits = rng->random_bool_bit_buffer_;
const int remaining = 63-__builtin_clzll(bits);
// addCrossed() takes the sex bit immediately before the maternal
// strand. Both precede the first gamete count, even across a refill.
const int perBirth = plan.sexual ? 3 : 2;
const int refills = (perBirth*count+62-remaining)/63;
const int regular = 4*count+refills;
const PairEngine origin(engine);
drawPlan.seed = origin.checkpoint();
drawPlan.bits = bits;
drawPlan.remaining = remaining;
struct ScheduleIndex {
    uint16_t ordinal[2][64][255];
    decltype(PairEngine::step()) local[4096], group[wfScanTiles];
    ScheduleIndex() {
        std::memset(ordinal,0,sizeof(ordinal));
        // 63 births use 252 regular draws and two or three refills.
        for (int sex=0;sex<=1;++sex)
        for (int r=0;r<64;++r)
            for (int i=0;i<63;++i)
                for (int k=0;k<4;++k) {
                    int h = (2+sex)*i+sex+(k>0);
                    // A refill has mask zero. Every other slot accepts
                    // just one of the two possible candidate classes.
                    ordinal[sex][r][4*i+k+(h+63-r)/63] = ((4*i+k)<<2) | (k<2 ? Change : Slow);
                }
        auto m = PairEngine::step();
        local[0] = group[0] = 1;
        for (int i=1;i<4096;++i) local[i] = local[i-1]*m;
        auto stride = local[4095]*m;
        for (int i=1;i<wfScanTiles;++i) group[i] = group[i-1]*stride;
    }
};
static const ScheduleIndex jumps;
const auto *ordinal = jumps.ordinal[plan.sexual][remaining];
const unsigned period = 252+perBirth;
auto at = [&](int v) {
    if (v<4096*wfScanTiles) return origin.jump(jumps.local[v%4096]*jumps.group[v/4096]);
    auto result = origin;
    result.advance(v);
    return result;
};
auto used = [&](PairEngine before) {
    if (before.jump(jumps.local[8])==engine) return 8;
    if (before.jump(jumps.local[2])==engine) return 2;
    if (before.jump(jumps.local[5])==engine) return 5;
    int length = 0;
    while (!(before==engine)) {
        before();
        ++length;
    }
    return length;
};
int changes = 0, extra = 0, last = -1;
// Keep this uncommon replay separate from the loop over all raw
// candidates. Most Gaussian exceptions use the device's decision.
auto replay = [&](int raw) {
    auto before = at(raw);
    engine = before;
    // GSL applies sigma after rejection. Leave scaling to the GPU,
    // which has the child's sex even when this draw needs replay.
    double value = gsl_ran_gaussian_ziggurat(gsl,1.);
    extra += used(before)-1;
    return value;
};
// Keep the regular CUDA event path small. An uncommon event can
// re-enter the stock sampler without changing later positions.
auto uncertain = [&](int raw,int h,int choice,int pos) __attribute__((noinline)) {
    auto before = at(raw);
    if (pos>=0) {
        engine = before.jump(jumps.local[choice ? 5 : 4]);
        auto site = std::make_pair(slim_position_t(pos),chr.GenomicElements()[0]);
        mutation(h,site,choice ? choices[choice-1] : nullptr);
    } else {
        engine = before;
        int muts, cross;
        chr.DrawMutationAndBreakpointCounts(sex,&muts,&cross);
        if (!muts && !cross) return;
        change(h,muts,cross);
    }
    extra += used(before)-1;
};
bool defer = wfPool().active();
auto gameteEdit = [&](int raw,int index,unsigned single,int kind) __attribute__((always_inline)) {
    int h = 2*(index/4)+(index&1);
    if (single) {
        int pos = int(single&0x3fffffff)-1;
        bool mut = single>>31;
        edits.emplace_back();
        auto &op = edits.back();
        op.child = h;
        op.cut = int(cuts.size());
        op.cuts = !mut;
        op.mutation = int(added.size());
        op.mutations = mut;
        if (mut) {
            int choice = kind>>TypeShift;
            auto *type = choice ? choices[choice-1] : nullptr;
            if (defer && type && type->effect_size_distributions_[0].DES_type_==DESType::kFixed) {
                added.push_back(resident_pool::reserve(&block,tick,h,pos,type));
                extra += 4;
            } else uncertain(raw,h,choice,pos);
        } else {
            cuts.push_back(pos);
            extra += 3;
        }
    } else uncertain(raw,h,0,-1);
};
auto accept = [&](int raw,int kind,unsigned single) __attribute__((always_inline)) {
    int v = raw-extra;
    if (v<=last || v>=regular) return;
    unsigned slot = ordinal[unsigned(v)%period];
    if (!(slot&kind&3)) return;
    int index = (unsigned(v)/period)*252+(slot>>2);
    last = v;
    double value = 0.;
    if (slot&Slow) {
        if (kind&(Accepted|Retried)) extra += 1+((kind&Retried)!=0);
        else {
            value = replay(raw);
            index = ~index;
        }
    } else gameteEdit(raw,index,single,kind);
    if (changes==int(shifts.size())) shifts.resize(2*changes+64);
    auto &shift = shifts[changes++];
    shift.at = index;
    shift.extra = extra;
    shift.gaussian = value;
};
for (int base=0;base<regular+extra;) {
    const bool ready = !base && scanned;
    const int np = ready ? pagesReady : std::min(wfScanTiles*4,((regular+extra-base)*9/8)/wfPageSize+1);
    const CandidatePage *pages = ready ? scanned : lookahead(np,at(base).checkpoint(),spec);
    for (int i=0;i<np && base<regular+extra;++i,base+=wfPageSize) {
        const auto &page = pages[i];
        if (page.count>CandidatePage::capacity) {
            // A full page is still exact. Try every potential Gaussian.
            PairEngine before = at(base);
            for (int k=0;k<wfPageSize;++k) accept(base+k,2+int((before()>>11)>spec.limit),0);
        } else {
            for (int k=0;k<page.count;++k) {
                auto &e = page.events[k];
                accept(base+e.offset,e.type,e.position);
            }
        }
    }
}
// Recover the exact sentinel and state at the following survival step.
if (refills) {
    int h = remaining+63*(refills-1);
    int j = 4*(h/perBirth)+(h%perBirth==perBirth-1);
    int i = changes;
    while (i) {
        int index = shifts[i-1].at;
        if ((index<0 ? ~index : index)<j) break;
        --i;
    }
    auto source = at(j+refills-1+(i ? shifts[i-1].extra : 0));
    bits = (source() | (uint64_t(1)<<63))>>(perBirth*count-h);
} else bits >>= (perBirth*count)%64;
engine = at(regular+extra);
drawPlan.changes = changes;
