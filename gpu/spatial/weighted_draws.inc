// The order of the PCG64 stream is observable. For one receiver, the
// mate draw and rpois() precede every gamete in the resulting brood.
// Parent identity does not affect the draw count in these callbacks,
// so choice can be resolved on the device after this schedule is known.
std::vector<Birth> brood;
std::vector<double> targets;
bool bounded = false, prepared = false, founders = false;
int packedCuts = 0;
BroodResult deviceBroods(const Schedule &plan,bool ahead=false) {
    auto &sp=sub->species_;
    auto &chr=*sp.Chromosomes()[0];
    if (plan.weighted.variable || !sp.RandomizingCallbackOrder() || std::getenv("SLIM_GPU_HOST_SHUFFLE") ||
        std::getenv("SLIM_GPU_HOST_SPATIAL_DRAWS") || size>=(1<<22) ||
        chr.recombination_end_positions_H_.size()!=1 || chr.last_position_<=0 ||
        chr.overall_recombination_rate_H_>32.) return {};
    BroodSeed p{};
    auto *rng=EIDOS_STATE_RNG(0);
    p.seed=PairEngine(rng->pcg64_rng_).checkpoint();
    p.bits=rng->random_bool_bit_buffer_;
    p.shuffle=ShuffleEngine(EIDOS_32BIT_RNG(0)).state();
    p.n=size;
    p.females=grid.females;
    p.receiving=plan.model.maturation ? stats.ages.mature.females : (p.females<0 ? size : p.females);
    p.segments=history.length || selectedSite>=0;
    if (plan.model.maturation && steps && plan.mating.sd==plan.landscape.velocity) {
        p.movers=stats.ages.mature.size();
        p.radius2=plan.model.mating.squared;
        p.perChild=levels.perChild;
    }
    p.length=int(chr.last_position_);
    p.scale=UINT64_MAX/p.length;
    p.fecundity=plan.weighted.fecundity;
    p.zeroBirths=std::exp(-p.fecundity);
    p.crossovers=chr.overall_recombination_rate_H_;
    double mass=Eidos_FastRandomPoisson_PRECALCULATE(p.crossovers);
    p.cdf[0]=mass;
    for (int j=1;j<BroodSeed::limit;++j) {
        mass*=p.crossovers/j;
        p.cdf[j]=p.cdf[j-1]+mass;
    }
    if (ahead) {
        prefetchBroods(p,shuffled==size);
        return {};
    }
    auto batch=prepareBroods(p,initialOrder(),shuffled==size);
    if (batch.shuffles>0) {
        EIDOS_32BIT_RNG(0).advance(batch.shuffles);
        shuffled=size;
        // The buffered booleans use a sentinel at bit 63. Rebuild the
        // last partial word from the checkpoint without consuming it twice.
        uint64_t bits=p.bits;
        if (batch.refill>=0) {
            auto last=rng->pcg64_rng_;
            last.advance(batch.refill);
            bits=last() | (uint64_t(1)<<63);
        }
        rng->random_bool_bit_buffer_=bits>>(63-__builtin_clzll(bits)-batch.remaining);
        rng->pcg64_rng_.advance(batch.draws);
        packedCuts=batch.cuts;
        prepared=true;
        if (trace) std::fprintf(stderr,"SPATIAL_BROODS %d %d %d %d %d\n",
            sp.community_.Tick(),batch.births,batch.cuts,batch.draws,batch.shuffles);
    }
    return batch;
}
int weightedDraws(Schedule &plan) {
    TreeClock timer("spatial_weighted_draws");
    auto &sp=sub->species_;
    auto &chr=*sp.Chromosomes()[0];
    auto *rng=EIDOS_STATE_RNG(0);
    auto *gsl=EIDOS_GSL_RNG(0);
    auto &w=plan.model;
    // Ages have advanced since the previous survival decision.
    if (w.maturation) {
        w.reproducing=stats.ages.mature;
        w.deferParents=!history.length && selectedSite<0;
    }
    Point *points=(founders && !steps) ? adultPoints(size) : nullptr;
    bool parallel=!std::getenv("SLIM_GPU_HOST_SPATIAL_DRAWS");
    bool move=steps>0 && w.movement>0.;
    if (move && parallel) {
        TreeClock movement("spatial_reflect");
        auto seed=PairEngine(rng->pcg64_rng_).checkpoint();
        int used=deviations(seed,2*size,w.movement,w.bounds,nullptr);
        if (used) {
            rng->pcg64_rng_.advance(used);
            move=false;
        }
    }
    if (move) {
        TreeClock movement("spatial_movement");
        points=adultPoints(size);
        const auto &box=w.bounds;
        for (int i=0;i<size;++i) {
            auto &p=points[i];
            p.x=Bounds::reflect(p.x+gsl_ran_gaussian_ziggurat(gsl,w.movement),box.x0,box.x1);
            p.y=Bounds::reflect(p.y+gsl_ran_gaussian_ziggurat(gsl,w.movement),box.y0,box.y1);
        }
    }
    const unsigned char *eligible;
    {
        TreeClock search("spatial_eligible");
        eligible=mateAvailability(w,size,grid.females,move);
    }
    added.clear();
    cuts.clear();
    edits.clear();
    brood.clear();
    targets.clear();
    drawPlan={};
    drawPlan.remaining=-1;
    deviceOrder=false;
    BroodResult batch;
    {
        TreeClock schedule("spatial_parallel_broods");
        batch=deviceBroods(plan);
    }
    if (!prepared) {
        if (!eligible) eligible=ordered::readEligible(grid.females);
        if (!points) points=adultPoints(size);
        auto *dosage=plan.weighted.variable ? alleleDosage(size) : nullptr;
        syncShuffle();
        auto *order=sp.RandomizingCallbackOrder() ? sp.BorrowShuffleBuffer(size) : nullptr;
        auto strand=[&]() {
            auto sex=IndividualSex::kHermaphrodite;
            int start=Eidos_RandomBool(rng);
            int muts,cross;
            chr.DrawMutationAndBreakpointCounts(sex,&muts,&cross);
            int offset=int(cuts.size());
            if (cross) {
                coordinates.clear();
                chr._DrawCrossoverBreakpoints(sex,cross,coordinates);
                for (auto p:coordinates) cuts.push_back(int(p));
            }
            edits.push_back({int(edits.size()),offset,int(cuts.size())-offset,0,0,0});
            return start;
        };
        {
            TreeClock cross("spatial_broods");
            for (int k=0;k<size;++k) {
                int i=order ? order[k] : k;
                if ((plan.sexual && i>=grid.females) || !eligible[i]) continue;
                double u=Eidos_rng_uniform_doubleCO(rng->pcg64_rng_);
                unsigned count=gsl_ran_poisson(gsl,dosage ? plan.weighted.broodRates[dosage[i]] : plan.weighted.fecundity);
                for (unsigned j=0;j<count;++j) {
                    bool male=plan.sexual && Eidos_RandomBool(rng);
                    int a=strand();
                    int b=strand();
                    brood.push_back({0.,0.,2*i+a,b,male});
                    targets.push_back(u);
                }
            }
        }
        if (order) sp.ReturnShuffleBuffer();
    }
    int count=prepared ? batch.births : int(brood.size());
    Birth *children=prepared ? batch.children : brood.data();
    {
        TreeClock movement("spatial_dispersal");
        // subsetIndividuals(maxAge=0) sees daughters before sons.
        bool all=founders && !steps;
        bool movedOnDevice=false;
        int pairs=count+(all ? size : 0);
        int needed=2*(pairs+pairs/16+32);
        int used=0;
        const Displacement *draws=nullptr;
        if (!w.maturation && parallel && pairs>=1024 && pairs<(1<<22)) {
            auto seed=PairEngine(rng->pcg64_rng_).checkpoint();
            deviations(seed,needed,plan.mating.sd,w.bounds,&draws);
        }
        auto deviate=[&](Point p,double &x,double &y) {
            do {
                if (draws && used<needed) {
                    x=p.x+draws[used++].x;
                    y=p.y+draws[used++].x;
                } else {
                    if (draws) {
                        rng->pcg64_rng_.advance(draws[used-1].end);
                        draws=nullptr;
                    }
                    x=p.x+gsl_ran_gaussian_ziggurat(gsl,plan.mating.sd);
                    y=p.y+gsl_ran_gaussian_ziggurat(gsl,plan.mating.sd);
                }
            } while (!w.bounds.contains(x,y));
        };
        if (!prepared) for (auto &child:brood) {
            child.dx=points[child.first/2].x;
            child.dy=points[child.first/2].y;
        }
        if (w.maturation) {
            const auto &land=plan.landscape;
            MovementPlan proposal{PairEngine(rng->pcg64_rng_).checkpoint(),land.surface,plan.mating.sd,
                land.velocity,land.map->values_max_,count,grid.females,w.reproducing,batch.trialOffset};
            movedOnDevice=prepared && !all && levels.schedule(proposal,sp.community_.Tick());
            if (!movedOnDevice) {
                if (batch.trialOffset) receiveBirths(count);
                if (!points) points=adultPoints(size);
                levels.disperse(proposal,points,size,all,children,parallel);
            }
        } else for (int sex=0;sex<=int(plan.sexual);++sex) {
            if (all) {
                int begin=sex ? grid.females : 0;
                int end=plan.sexual && !sex ? grid.females : size;
                for (int i=begin;i<end;++i) deviate(points[i],points[i].x,points[i].y);
            }
            for (int j=0;j<count;++j) {
                auto &child=children[j];
                if (int(child.male)==sex) deviate({child.dx,child.dy},child.dx,child.dy);
            }
        }
        if (draws && used) rng->pcg64_rng_.advance(draws[used-1].end);
        if (all || (w.maturation && !movedOnDevice)) ordered::displaced(size);
    }
    if (!prepared && count) {
        std::copy(brood.begin(),brood.end(),birthBuffer(count));
        std::copy(targets.begin(),targets.end(),targetBuffer(count));
    }
    return count;
}
