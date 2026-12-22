// No strand refill here. Advance over two parents, an optional empty
// gamete, and the count, Poisson, map and position draws. Mutation type
// and effect draws still use the exact bundled samplers on that stream.
int side = (single>>30)&1, j = 2*i+side;
int pos = int(single&0x3fffffff)-1;
bool isMutation = single>>31;
PairEngine after = start.jump(scan.step[6+side]);
if (audit) {
    rng = start.jump(m*m);
    int mutations, breaks;
    for (int h=0;h<=side;++h) {
        chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite,&mutations,&breaks);
        if (mutations!=int(h==side && isMutation) || breaks!=int(h==side && !isMutation))
            EIDOS_TERMINATION << "GPU WF event count mismatch at tick " << community_.Tick() << EidosTerminate();
    }
    int expected;
    if (isMutation) {
        positions.clear();
        chr.DrawSortedUniquedMutationPositions(1,IndividualSex::kHermaphrodite,positions);
        expected = int(positions[0].first);
    } else {
        cuts.clear();
        chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite,1,cuts);
        expected = int(cuts[0]);
    }
    if (pos!=expected || !(after==PairEngine(rng)))
        EIDOS_TERMINATION << "GPU WF event position mismatch at tick " << community_.Tick() << EidosTerminate();
}
rng = after;
bits >>= side+1;
changes.push_back({j,int(breakpoints.size()),int(!isMutation),int(added.size()),int(isMutation),0});
if (isMutation) {
    std::pair<slim_position_t,GenomicElement *> site(pos,chr.GenomicElements()[0]);
    mutationAt(j,site);
    maxNew = std::max(maxNew,1);
    ++loop.mutations;
} else {
    breakpoints.push_back(pos);
    ++loop.crossovers;
}
if (!side) gametes(i,1);
