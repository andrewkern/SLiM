// Bounded interactions with Gaussian mate choice, Poisson brood sizes,
// independent movement, and density-dependent viability. Each name is
// resolved in the current Eidos environment, including across callbacks.
WeightedMating weighted;
Weighted model{};
Landscape landscape;
bool bounded = false;

// ordered/normal.cuh reproduces the Eidos vector operation and the
// glibc expf tail. Other math libraries can round a weight differently.
static bool weightedMath() {
#if defined(__GLIBC__) && defined(__x86_64__)
    return std::fegetround()==FE_TONEAREST && !std::strcmp(Eidos_SIMD_ActiveTierName(),"AVX2+FMA");
#else
    return false;
#endif
}

static void nativeOrder(InteractionType *it,const Point *points,int n,int *order) {
    std::vector<SLiM_kdNode> nodes(n);
    for (int i=0;i<n;++i) {
        nodes[i].x[0]=points[i].x;
        nodes[i].x[1]=points[i].y;
        nodes[i].individual_index_=i;
    }
    it->MakeKDTree2_p0(nodes.data(),n);
    for (int i=0;i<n;++i) order[i]=nodes[i].individual_index_;
}

bool weightedEvents(Community &community,Node first,Node early) {
    static const Pattern reflection(R"(
        if (bindScalarMovement > 0) {
            bindDeme.deviatePositions(bindDeme.individuals, "reflecting", INF, "n", bindScalarMovement);
        }
    )");
    static const Pattern evaluate("bindMates.evaluate(bindDeme);");
    static const Pattern newborns("bindVarOffspring=bindDeme.subsetIndividuals(maxAge=0);");
    static const Pattern disperse(R"(
        bindDeme.deviatePositions(bindVarOffspring, "reprising", INF, "n", bindScalarSD);
    )");
    static const Pattern change("bindMap.add(bindScalarIncrement);");
    static const Pattern density(R"(
        bindDensity.evaluate(bindDeme);
        bindVarAnimals = bindDeme.individuals;
        bindVarLocal = bindDensity.localPopulationDensity(bindVarAnimals);
    )");
    static const Pattern survival("bindVarAnimals.fitnessScaling = 1 / (1 + bindScalarRho * bindVarLocal);");

    auto &sym=community.SymbolTable();
    Bindings b(&sym);
    Statements before{first,b}, after{early,b};
    bool move=before.take(reflection);
    if (!before.take(evaluate) || !before.done() || !after.take(newborns)) return false;
    if (after.take(disperse)) {
        if (after.take(change)) {
            if (!landscape.temperature(*deme,after,density)) return false;
        } else if (!after.take(density) || !after.take(survival)) return false;
    } else if (move || !sexual || !landscape.byAge(*deme,after)) return false;

    if (!after.done() ||
        b.id("bindDeme")!=deme->SymbolTableEntry().first ||
        b.id("bindMates")!=mating.interaction->SymbolTableEntry().first) return false;
    if (landscape.printRange) {
        landscape.label=b.text("bindStringLabel");
        landscape.message=b.text("bindStringMessage");
    }
    auto scalar=[&](const char *key) {return constant(b.at(key),sym);};
    model.movement=move ? scalar("bindScalarMovement") : 0.;
    model.rho=scalar("bindScalarRho");
    mating.sd=mating.sonSD=scalar("bindScalarSD");
    auto &box=model.bounds;
    box={deme->bounds_x0_,deme->bounds_y0_,deme->bounds_x1_,deme->bounds_y1_,
         deme->bounds_x1_-deme->bounds_x0_,deme->bounds_y1_-deme->bounds_y0_};
    landscape.surface.bounds=box;
    model.maturation=landscape.surface.maturation;
    double extent=std::min(box.width,box.height);
    if (!(extent>0. && std::isfinite(box.width) && std::isfinite(box.height)) ||
        !(mating.sd>0. && mating.sd<=extent && model.movement>=0. && model.movement<=extent) ||
        !(model.rho>0. && std::isfinite(model.rho))) return false;
    model.exerters=mating.interaction;
    model.neighbors=interactionFor(community,b.id("bindDensity"));
    if (!model.neighbors || !matchesMatingSex(*model.exerters)) return false;
    if (model.maturation) {
        if (landscape.velocity>extent ||
            !landscape.ageConstraints(model.exerters->receiver_constraints_,model.exerters->exerter_constraints_,
                                      model.neighbors->receiver_constraints_,model.neighbors->exerter_constraints_)) return false;
    } else if (model.neighbors->receiver_constraints_.has_constraints_ ||
               model.neighbors->exerter_constraints_.has_constraints_ ||
               model.exerters->receiver_constraints_.has_nonsex_constraints_ ||
               model.exerters->exerter_constraints_.has_nonsex_constraints_) return false;
    auto kernel=[&](InteractionType *it,Weighted::Kernel &k,SpatialGridInfo &g) {
        k={it->max_distance_,it->max_distance_sq_,float(it->n_2param2sq_)};
        g={k.radius,k.squared,box.width,box.height,true,-1};
        return it->spatiality_string_=="xy" && it->if_type_==SpatialKernelType::kNormal &&
            it->if_param1_==1. && k.radius>0. && (it==model.exerters || 2*k.radius<extent) &&
            std::isnormal(float(k.squared)) &&
            std::isnormal(k.twiceVariance) && k.squared/double(k.twiceVariance)<31.;
    };
    if (!kernel(model.exerters,model.mating,matingGrid) ||
        !kernel(model.neighbors,model.competition,densityGrid)) return false;
    model.neighbors->CacheClippedIntegral_2D();
    model.integral=model.neighbors->clipped_integral_;
    model.side=integralSide();
    model.build=nativeOrder;
    capacity=model.rho;
    area=1.;
    return true;
}

// While an allele is segregating, neither the loss branch nor the
// fixation branch can execute. Leave both bodies to Eidos whenever
// the guard could be true, including restarts and terminal output.
static bool segregating(Community &community,Node first) {
    if (first->children_.size()!=1) return false;
    auto *x=first->children_[0];
    if (x->token_->token_type_!=Token::kTokenIf || x->children_.size()!=3) return false;
    auto *other=x->children_[2];
    if (other->token_->token_type_!=Token::kTokenIf || other->children_.size()!=2) return false;
    static const Pattern conditions(R"(
        bindRestart & !bindMutation.isSegregating & !bindMutation.isFixed;
        bindMutation.isFixed;
    )");
    Bindings names;
    if (!names.match(conditions[0],x->children_[0]) ||
        !names.match(conditions[1],other->children_[0])) return false;
    auto &sym=community.SymbolTable();
    auto *value=symbolValue(names.at("bindRestart"),sym);
    auto *allele=mutationSymbol(names.at("bindMutation"),sym);
    return value && value->Count()==1 && value->DimensionCount()==1 && value->Type()==EidosValueType::kValueLogical &&
        allele && allele->state_==MutationState::kInRegistry;
}
