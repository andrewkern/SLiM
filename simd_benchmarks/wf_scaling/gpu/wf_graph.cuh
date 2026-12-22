// Capture a sequence of whole WF generations. Only the descriptor upload
// precedes the launch. All parents, runs, tallies, weights and thresholds
// feed forward on the GPU, with no CPU nodes or copies inside the graph.
int graphDepth(int n) {
    static int depth = [](){
        const char *value = std::getenv("SLIM_GPU_LOOP_DEPTH");
        return value ? std::max(1,std::min(wfDepth,std::atoi(value))) : 0;
    }();
    return depth ? depth : (n>=32768 ? 1 : 2);
}

static int envelope(int count) {
    int size = threads;
    while (size<count && size<=INT_MAX/2) size *= 2;
    return std::max(count,size);
}

void dispatch(Storage &s,int end) {
    int length = end-s.dispatched;
    if (!length) return;
    const auto *host = s.descriptors.host+s.dispatched;
    auto &g = s.graphs[length];
    int spans = 0, edits = 0, added = 0;
    for (int i=0;i<length;++i) {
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
        const int n = s.n, blocks = s.blocks();
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for (int i=0;i<length;++i) {
            Step *op = s.descriptors.device+i;
            fillShifts<<<(g.edits+4)/4,threads,0,stream>>>(op);
            select<<<(g.spans+3)/4,threads,0,stream>>>(op,s.sampler.table,s.sampler.work,s.totals.device,weights);
            update<<<(g.added+threads-1)/threads,threads,0,stream>>>(op);
            edit<<<(g.edits+3)/4,threads,0,stream>>>(op,s.totals.device);
            // Compute provisional products while counting copies. Wait for
            // all reads of the old effects before neutralizing fixations.
            check(cudaEventRecord(s.branch,stream));
            check(cudaStreamWaitEvent(s.registryStream,s.branch));
            evaluate<<<(n+threads-1)/threads,threads,0,s.registryStream>>>(op,weights);
            check(cudaEventRecord(s.join,s.registryStream));
            histogram<<<blocks,threads,0,stream>>>(op);
            tallyAlleles<<<blocks,threads,0,stream>>>(op);
            check(cudaStreamWaitEvent(stream,s.join));
            recordFates<<<(g.high+threads-1)/threads,threads,0,stream>>>(op,s.totals.device);
            // Registry compaction is independent of the product and table.
            // Both branches must complete before the next selection.
            check(cudaEventRecord(s.branch,stream));
            check(cudaStreamWaitEvent(s.registryStream,s.branch));
            compactRegistry<<<1,registryThreads,0,s.registryStream>>>(op);
            check(cudaEventRecord(s.join,s.registryStream));
            // If any selected allele fixed in this group, recompute from
            // scratch in stock order before using the weights anywhere.
            evaluate<<<(n+threads-1)/threads,threads,0,stream>>>(op,weights,s.totals.device);
            wf_alias::prepare(weights,s.sampler.work,s.sampler.table,n,stream);
            check(cudaStreamWaitEvent(stream,s.join));
        }
        cudaGraph_t graph;
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiateWithFlags(&g.exec,graph,0));
        check(cudaGraphDestroy(graph));
    }
    check(cudaMemcpyAsync(s.descriptors.device,host,length*sizeof(Step),cudaMemcpyHostToDevice));
    check(cudaGraphLaunch(g.exec,0));
    s.dispatched = end;
    ++s.launches;
    s.longestGraph = std::max(s.longestGraph,length);
}
