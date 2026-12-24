// Exercise the actual kernels on long selected runs, including cases
// where a stack straddles the last visible entries of both tiles.
// Compare double bits, including multiplication order, with the scalar
// device merge. The model harness separately checks stock SLiM.
#include "gpu/wf/kernels.cuh"
slim_gpu::Runtime slim_gpu::runtime;
#include <random>
#include <algorithm>
#include <vector>
using namespace wf_loop;
// The carrier sample is only a proof of segregation. A singleton can
// miss it completely, and a missing copy can be outside the sample too.
// Include both cases, a neutral fixation, and a partial final warp.
static bool checkFates() {
    constexpr int h=8194, n=103, step=7, words=(n+31)/32;
    std::vector<int> raw, copies(n), order(n);
    std::vector<WFRun> runs(h);
    std::vector<Entry> entries(n);
    for (int id=0;id<n;++id) {
        entries[id]={id/3,(id%2 ? id : -1),1.1f,1.2f};
        order[id]=(id*37)%n;
    }
    for (int j=0;j<h;++j) {
        int first=int(raw.size());
        for (int id=0;id<n;++id) {
            bool present;
            switch (id%7) {
                case 0: present=false; break;
                case 1: present=true; break;
                case 2: present=j==h-1; break;
                case 3: present=j!=h-1; break;
                case 4: present=j==0; break;
                case 5: present=j!=0; break;
                default: present=(j+id)%13<5;
            }
            if (present) {
                raw.push_back(id);
                ++copies[id];
            }
        }
        runs[j]={first,int(raw.size())-first,0};
    }
    GPUArray<Step> op;
    GPUArray<WFRun> map;
    GPUArray<int> ids, registry;
    GPUArray<Entry> effects;
    GPUTransfer<int> fates, counts;
    GPUTransfer<uint32_t> removed;
    GPUTransfer<WFTotals> totals;
    map.upload(runs.data(),h);
    ids.upload(raw.data(),int(raw.size()));
    effects.upload(entries.data(),n);
    registry.reserveInitialized(1+3*n);
    check(cudaMemcpy(registry.data,&n,sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(registry.data+1,order.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    fates.reserveInitialized(n);
    counts.reserveInitialized(n);
    removed.reserve(words);
    totals.reserveInitialized(1);
    Step s{};
    s.high=n;
    s.step=step;
    s.children=map.data;
    s.arena.raw=ids.data;
    s.entries=effects.data;
    s.registry={registry.data,registry.data+1,registry.data+1+n,registry.data+1+2*n};
    s.fates=fates.device;
    s.counts=counts.device;
    s.removed=removed.device;
    op.upload(&s,1);
    constexpr int warps=threads/32;
    sampleTally<true><<<(sampleSize+warps-1)/warps,threads>>>(op.data,h);
    sampleTally<false><<<(h+warps-1)/warps,threads>>>(op.data,h);
    recordFates<true><<<(n+threads-1)/threads,threads>>>(op.data,totals.device,h);
    check(cudaGetLastError());
    fates.receive(n);
    counts.receive(n);
    removed.receive(words);
    totals.receive(1);
    check(cudaDeviceSynchronize());
    int fixed=0, selected=0;
    for (int i=0;i<n;++i) {
        int id=order[i];
        int expected=copies[id]==h ? -step : (copies[id] ? step : 0);
        bool lost=(removed.host[i/32]>>(i%32))&1u;
        if (fates.host[id]!=expected || counts.host[id] || lost!=(expected!=step)) {
            std::fprintf(stderr,"Incorrect fate for allele %d, copies %d/%d\n",id,copies[id],h);
            return false;
        }
        if (copies[id]==h) {
            ++fixed;
            if (entries[id].id>=0) ++selected;
        }
    }
    return totals.host->fixed==fixed && totals.host->selectedFixed==selected;
}

int main() {
    if (!checkFates()) return 1;
    std::puts("OK carrier and noncarrier tally");
    std::mt19937_64 gen(1402701);
    GPUArray<WFRun> map;
    GPUArray<int> ids;
    GPUArray<Entry> effects;
    GPUArray<Step> op;
    GPUTransfer<double> out;
    int tried=0;
    for (int rep=0;rep<80;++rep) {
        int count=2048+gen()%256;
        std::vector<WFRun> runs(2*count);
        std::vector<int> raw;
        std::vector<Entry> entries;
        int len=rep%10==0 ? 1300 : 256;
        int dup=1+int(gen()%17);
        for (int i=0;i<len*dup;++i) {
            float d=(int(gen()%20001)-10000)*1e-6f;
            entries.push_back(Entry{(i/dup)*4,i,1.f+d/2,1.f+d});
        }
        // Random stacks, matching prefixes, an entire pair at a
        // single locus, and ties across tile boundaries. Force empty
        // haplotypes and every short length through 63 as well.
        for (int j=0;j<count*2;++j) {
            int n=int(gen()%len);
            if (j%7<2) n=(j/7)%64;
            if (j%13==0) n=0;
            int start=int(raw.size());
            int mode=(j/2)%6;
            for (int i=0;i<n;++i) {
                int id=(mode==1 || mode==4 ? i*dup : (mode==3 ? 0 : int(gen()%entries.size())));
                if (mode==4 && i>=productWidth-2 && (i+1)%productWidth<=1)
                    id=(i+1)/productWidth*productWidth*dup-2*dup+int(gen()%dup);
                raw.push_back(id);
            }
            auto begin=raw.begin()+start;
            std::sort(begin,raw.end(),[&](int a,int b){return entries[a].position<entries[b].position;});
            runs[j]={start,n,n};
        }
        map.upload(runs.data(),int(runs.size()));
        ids.upload(raw.data(),int(raw.size()));
        effects.upload(entries.data(),int(entries.size()));
        Step s{};
        s.children=map.data;
        s.arena.selected=ids.data;
        s.entries=effects.data;
        op.upload(&s,1);
        out.reserve(count*2);
        evaluate<<<(count+threads-1)/threads,threads>>>(op.data,out.device,count);
        int blocks=(count+productsPerBlock-1)/productsPerBlock;
        evaluateTiles<<<blocks,threads>>>(op.data,out.device+count,count);
        check(cudaGetLastError());
        out.receive(count*2);
        check(cudaDeviceSynchronize());
        for (int i=0;i<count;++i) {
            if (!std::memcmp(out.host+i,out.host+count+i,sizeof(double))) continue;
            std::fprintf(stderr,"Mismatch at batch %d, pair %d (%d + %d IDs), %a vs %a\n",
                         rep,i,runs[2*i].full,runs[2*i+1].full,out.host[i],out.host[count+i]);
            return 1;
        }
        tried+=count;
    }
    std::printf("OK %d diploid products\n",tried);
}
