// Consume only the actual joint counts, position draws and type choices.
// GSL rejection paths consume an arbitrary number of draws. Reconcile
// the actual generator with the speculative offsets before continuing.
const PairEngine origin(initial);
timeline.bits=bits;
if (!scan.dense) {
    scan.map.model=model;
    for (int k=0;k<model.types;++k) {
        auto &g=scan.map.gamma[k];
        g={};
#if !defined(__FMA__) && !defined(__FAST_MATH__)
        const auto &desc=choicesDense[k]->effect_size_distributions_[0];
        if (desc.DES_type_!=DESType::kGamma || std::getenv("SLIM_GPU_HOST_GAMMA")) continue;
        double a=desc.DES_parameters_[1], b=desc.DES_parameters_[0]/a;
        if (!(a>0.) || !std::isfinite(a) || !std::isfinite(b)) continue;
        g.d=(a<1. ? 1.+a : a)-1./3.;
        g.c=(1./3.)/std::sqrt(g.d);
        g.scale=b*g.d;
        g.power=a<1. ? 1./a : 0.;
#endif
    }
    for (int t=0;t<2;++t) {
        double p=model.zero[t], sum=p;
        double rate=t ? mutationRate : crossoverRate;
        for (int i=1;i<=WFDenseMap::maxCount;++i) {
            p*=rate/i;
            scan.map.cdf[t][i-1]=sum+=p;
        }
    }
}
auto reconcile=[&](PairEngine before) {
    if (before==rng) return;
    if (before.jump(scan.step[3])==rng) {
        scan.at+=3;
        return;
    }
    for (int k=1;k<=64;++k) {
        before();
        if (before==rng) {
            scan.at+=k;
            return;
        }
    }
    scan.dense=nullptr;
};
auto nextGamete=[&](int child) {
    constexpr int advance=WFDenseMap::width-4096;
    if (!scan.dense || scan.at>=advance) {
        if (scan.dense) scan.at-=advance;
        else {
            scan.at=0;
            scan.pageSeed=PairEngine(rng).checkpoint();
        }
        auto next=PairEngine(scan.pageSeed).jump(scan.jumps.base[advance/4096]).checkpoint();
        scan.dense=wfDensePage(scan.pageSeed,next,scan.map,scan.jumps);
        scan.pageSeed=next;
    }
    auto *draw=scan.dense+scan.at;
    // Pinned pages are much larger than L2. Bring in the next few
    // gametes while their variable-length draw counts are decoded.
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(draw+12);
    __builtin_prefetch(draw+15);
    __builtin_prefetch(draw+18);
#endif
    const int nb=draw->breaks, nm=draw->mutations;
    if (!nb && !nm) {
        ++scan.at;
        rng();
        return;
    }
    auto replay=[&]() {
        scan.dense=nullptr;
        drawGamete(child);
    };
    if (nb>WFDenseMap::maxCount || nm>WFDenseMap::maxCount) return replay();
    int delta=1+(nb>0)+(nm>0);
    int sites[2][WFDenseMap::maxCount];
    int count[2]={};
    for (int t=0;t<2;++t) {
        int n=t ? nm : nb;
        int *v=sites[t];
        for (int k=0;k<n;++k) {
            // Single-interval discrete lookup, followed by position.
            int pos=draw[delta+1].position[t];
            delta+=2;
            if (pos<0) return replay();
            int p=count[t];
            while (p && v[p-1]>pos) --p;
            if (p && v[p-1]==pos) continue;
            for (int h=count[t];h>p;--h) v[h]=v[h-1];
            v[p]=pos;
            ++count[t];
        }
    }
    WFEdit edit{child,int(breakpoints.size()),count[0],int(added.size()),count[1],0};
    for (int k=0;k<edit.cuts;++k) breakpoints.push_back(sites[0][k]);
    if (bufferedTrees && edit.cuts>1) {
        int left=0;
        for (int k=0;k<=edit.cuts;++k) {
            int right=k==edit.cuts ? window.end : sites[0][k];
            window.extra.push_back({left,right,k&1,windowOffset+child});
            left=right;
        }
    }
    maxNew=std::max(maxNew,edit.mutations);
    rng=PairEngine(rng).jump(scan.step[delta]);
    scan.at+=delta;
    for (int k=0;k<edit.mutations;++k) {
        int pos=sites[1][k];
        if (!scan.dense || scan.at>=WFDenseMap::width) {
            scan.dense=nullptr;
            deferMutation(child,pos,chr.GenomicElements()[0]->genomic_element_type_ptr_->DrawMutationType());
            continue;
        }
        const auto &event=scan.dense[scan.at++];
        auto *type=choicesDense[event.type];
        rng();
        if (event.consumed) {
            // The power for shape < 1 is evaluated by the same host
            // libm as GSL. Preserve the double-to-float conversion.
            double value=event.factor;
            if (event.consumed==3) {
                value*=std::pow(Eidos_rng_uniform_doubleCO(rng),scan.map.gamma[event.type].power);
            }
            rng=PairEngine(rng).jump(m*m);
            scan.at+=event.consumed;
            slim_effect_t effect=slim_effect_t(value);
            added.emplace_back();
            resident_pool::reserveInto(added.back(),mutation_block_,community_.Tick(),child,pos,type,
                                       originID(child),&effect);
        } else {
            PairEngine before(rng);
            deferMutation(child,pos,type);
            reconcile(before);
        }
    }
    changes.push_back(edit);
};
layout.intervals(species_,structured,[&](int begin,int stop,const EidosRNG_64_bit &before) {
    if (scan.dense) reconcile(PairEngine(before));
    for (int i=begin;i<stop;++i) {
        PairEngine start(rng);
        rng=start.jump(m*m);
        scan.at+=2;
        unsigned strands=0;
        for (int h=0;h<2;++h) {
            scan.at+=(bits==1);
            strands|=unsigned(Eidos_RandomBool(rng_state))<<h;
            nextGamete(2*i+h);
        }
        spans.push_back({start.checkpoint(),strands,i,1});
    }
});
if (audit) {
    spans.clear();
#include "gpu/wf/wf_audit_draws.inc"
}
