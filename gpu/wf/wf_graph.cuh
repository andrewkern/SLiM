// Capture a sequence of whole WF generations. One input upload
// precedes the launch. All parents, runs, tallies, weights and thresholds
// feed forward on the GPU, with no CPU nodes or copies inside the graph.
int graphDepth(int n) {
    static int depth = [](){
        const char *value = std::getenv("SLIM_GPU_LOOP_DEPTH");
        return value ? std::max(1,std::min(wfDepth,std::atoi(value))) : 0;
    }();
    if (depth) return depth;
    // Small cohorts amortize an upload and launch over more generations.
    // Large cohorts can overlap a whole step with staging the next one.
    if (n<=1024) return 5;
    return n>=32768 ? 1 : 2;
}

static int envelope(int count) {
    int size = threads;
    while (size<count && size<=INT_MAX/2) size *= 2;
    return std::max(count,size);
}

void dispatch(Storage &s,int end) {
    int length = end-s.dispatched;
    if (!length) return;
    auto &request = s.queue[s.dispatched].input;
    // Every launch on the default stream finishes reading this device
    // buffer before the next upload reuses it. Recapture on relocation.
    if (request.bytes>s.inputCapacity) {
        s.invalidateGraphs();
        if (s.input) check(cudaFree(s.input));
        s.inputCapacity = request.capacity;
        check(cudaMalloc(&s.input,s.inputCapacity));
    }
    auto *host = s.descriptors+s.dispatched;
    auto &g = s.graphs[length];
    int spans = 0, edits = 0, added = 0;
    for (int i=0;i<length;++i) {
        auto &q = s.queue[s.dispatched+i];
        host[i].spans = s.address<WFSpan>(q.spans);
        host[i].edits = s.address<WFEdit>(q.edits);
        host[i].added = s.address<WFNew>(q.added);
        host[i].cuts = s.address<int>(q.cuts);
        spans = std::max(spans,host[i].spanCount);
        edits = std::max(edits,host[i].editCount);
        added = std::max(added,host[i].newCount);
    }
    if (!g.exec || spans>g.spans || added>g.added || edits>g.edits || s.high>g.high) {
        if (g.exec) check(cudaGraphExecDestroy(g.exec));
        g.spans = envelope(std::max(spans,g.spans));
        g.edits = envelope(std::max(edits,g.edits));
        g.added = envelope(std::max(added,g.added));
        g.high = std::max(threads,s.capacity);
        cudaStream_t stream = s.capture;
        auto *weights = s.weights;
        // resize() invalidates these graphs. Capture the cohort dimensions
        // once so each warp can read them directly from kernel parameters.
        const int n = s.n, blocks = s.blocks();
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for (int i=0;i<length;++i) {
            Step *op = reinterpret_cast<Step *>(s.input)+i;
            fillShifts<<<(g.edits+4)/4,threads,0,stream>>>(op,2*n);
            if (s.equal) {
                s.uniform.prepare(n,s.totals.device,stream);
                select<true,true><<<(g.spans+3)/4,threads,0,stream>>>(op,nullptr,nullptr,
                    nullptr,nullptr,s.totals.device,nullptr,n,s.females,s.uniform.view);
            } else if (s.females)
                select<true><<<(g.spans+3)/4,threads,0,stream>>>(op,s.sampler.table,s.sampler.work,
                    s.males.table,s.males.work,s.totals.device,weights,n,s.females,{});
            else
                select<false><<<(g.spans+3)/4,threads,0,stream>>>(op,s.sampler.table,s.sampler.work,
                    nullptr,nullptr,s.totals.device,weights,n,0,{});
            if (!s.empty) update<<<(g.added+threads-1)/threads,threads,0,stream>>>(op);
            edit<<<(g.edits+3)/4,threads,0,stream>>>(op,s.totals.device);
            if (s.empty) continue;
            if (s.equal) {
                histogram<<<blocks,threads,0,stream>>>(op,2*n);
                tallyAlleles<<<blocks,threads,0,stream>>>(op);
                recordFates<<<(g.high+threads-1)/threads,threads,0,stream>>>(op,s.totals.device,2*n);
                compactRegistry<<<1,registryThreads,0,stream>>>(op);
                continue;
            }
            // Compute provisional products while counting copies. Wait for
            // all reads of the old effects before neutralizing fixations.
            check(cudaEventRecord(s.branch,stream));
            check(cudaStreamWaitEvent(s.registryStream,s.branch));
            evaluate<<<(n+threads-1)/threads,threads,0,s.registryStream>>>(op,weights,n);
            check(cudaEventRecord(s.join,s.registryStream));
            histogram<<<blocks,threads,0,stream>>>(op,2*n);
            tallyAlleles<<<blocks,threads,0,stream>>>(op);
            check(cudaStreamWaitEvent(stream,s.join));
            recordFates<<<(g.high+threads-1)/threads,threads,0,stream>>>(op,s.totals.device,2*n);
            // Registry compaction is independent of the product and table.
            // Both branches must complete before the next selection.
            check(cudaEventRecord(s.branch,stream));
            check(cudaStreamWaitEvent(s.registryStream,s.branch));
            compactRegistry<<<1,registryThreads,0,s.registryStream>>>(op);
            check(cudaEventRecord(s.join,s.registryStream));
            // If any selected allele fixed in this group, recompute from
            // scratch in stock order before using the weights anywhere.
            evaluate<<<(n+threads-1)/threads,threads,0,stream>>>(op,weights,n,s.totals.device);
            s.prepare(stream);
            check(cudaStreamWaitEvent(stream,s.join));
        }
        cudaGraph_t graph;
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiateWithFlags(&g.exec,graph,0));
        check(cudaGraphDestroy(graph));
    }
    std::memcpy(request.host,host,length*sizeof(Step));
    check(cudaMemcpyAsync(s.input,request.host,request.bytes,cudaMemcpyHostToDevice));
    check(cudaGraphLaunch(g.exec,0));
    s.dispatched = end;
    ++s.launches;
    s.longestGraph = std::max(s.longestGraph,length);
}
