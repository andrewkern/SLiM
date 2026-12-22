// One CTA classifies 1024 consecutive draws. The exclusive scan keeps
// candidates in raw draw order, including draws ultimately consumed by
// parent choice, strand refills and rejection sampling.
__global__ void page(ParentSeed seed,const WFJumps *jumps,WFSingle model,WFPage *pages) {
    int first = 4*threadIdx.x;
    ParentSeed factor = multiply(jumps->local[(blockIdx.x%4)*wfPageSize+first],jumps->base[blockIdx.x/4]);
    ParentSeed state = multiply(seed,factor);
    unsigned flags = 0;
    ParentSeed start = state;
#pragma unroll
    for (int k=0;k<4;++k)
        if ((next(state)>>11)>model.limit) flags |= 1u<<k;
    using Prefix = cub::BlockScan<int,256>;
    __shared__ typename Prefix::TempStorage scratch;
    int index, count;
    Prefix(scratch).ExclusiveSum(__popc(flags),index,count);
    auto &out = pages[blockIdx.x];
    if (!threadIdx.x) out.count = count;
    if (!flags || count>WFPage::capacity) return;
    do {
        int k = __ffs(flags)-1;
        ParentSeed here = multiply(start,jumps->local[k]);
        uint64_t draw = next(here)>>11;
        uint16_t type = 0;
        auto pos = position(model,here,draw,0,&type);
        out.events[index++] = {uint16_t(first+k),type,pos};
        flags &= flags-1;
    } while (flags);
}
struct Pages {
    WFJumps *jumps;
    WFPage *host[2]{}, *device = nullptr;
    cudaStream_t stream;
    ParentSeed pending{};
    WFSingle spec{};
    int slot = 0, count = 0;
    bool queued = false;
    size_t capacity = 0;
    explicit Pages(const WFJumps &powers) {
        check(cudaMalloc(&jumps,sizeof(WFJumps)));
        check(cudaMemcpy(jumps,&powers,sizeof(WFJumps),cudaMemcpyHostToDevice));
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    void reserve(int pages) {
        if (size_t(pages)<=capacity) return;
        // The next page can still be in flight at a resize boundary.
        if (queued) check(cudaStreamSynchronize(stream));
        cudaFree(device);
        for (auto buffer : host) cudaFreeHost(buffer);
        capacity = std::min(size_t(wfScanTiles)*4,gpuGrowth(capacity,pages));
        size_t bytes = capacity*sizeof(WFPage);
        check(cudaMalloc(&device,bytes));
        // Each transfer includes unused event slots. Initialize
        // them once. Only the first count entries are valid in each page.
        check(cudaMemsetAsync(device,0,bytes,stream));
        for (auto &buffer : host) check(cudaMallocHost(&buffer,bytes));
    }
    void submit(ParentSeed seed,const WFSingle &model,int pageCount) {
        reserve(pageCount);
        count = pageCount;
        page<<<count,256,0,stream>>>(seed,jumps,model,device);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host[slot],device,count*sizeof(WFPage),cudaMemcpyDeviceToHost,stream));
    }
    ~Pages() {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        cudaFree(jumps);
        cudaFree(device);
        for (auto buffer : host) cudaFreeHost(buffer);
    }
};
