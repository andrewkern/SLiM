// SpatialMap bindings are established from Eidos on each tick, before
// advancing the random streams. Only the raster is kept across ticks.
#pragma once
#include "spatial_map.h"
#include "gpu/spatial/age_structure.h"

namespace spatial {
struct Landscape {
    Surface surface{};
    SpatialMap *map = nullptr;
    double velocity = 0.;
    bool printRange = false;
    std::string label,message,path,separator;

    static SpatialMap *getMap(Node x,EidosSymbolTable &symbols) {
        return objectSymbol<SpatialMap>(x,symbols,gSLiM_SpatialMap_Class);
    }
    bool bindMap(Subpopulation &p,SpatialMap *m) {
        if (!m || m->spatiality_string_!="xy" || m->periodic_a_ || m->periodic_b_ ||
            m->bounds_a0_!=p.bounds_x0_ || m->bounds_b0_!=p.bounds_y0_ ||
            m->bounds_a1_!=p.bounds_x1_ || m->bounds_b1_!=p.bounds_y1_ ||
            m->values_size_<=0 || m->values_size_>INT_MAX/2 || !std::isfinite(m->values_min_) ||
            !std::isfinite(m->values_max_)) return false;
        map=m;
        surface.cols=int(m->grid_size_[0]);
        surface.rows=int(m->grid_size_[1]);
        surface.interpolate=m->interpolate_;
        return true;
    }
    // Temperature thresholds and the time series determine survival.
    // The range printout and the habitat log are independent observers.
    bool temperature(Subpopulation &p, Statements &early, const Pattern &density) {
        static const Pattern print(R"(
            catn(bindStringLabel + sim.cycle + bindStringMessage + paste(bindMap.range() + bindSeries[sim.cycle]));
        )");
        static const Pattern log(R"(
            bindVarTemps=bindMap.gridValues();
            bindVarRow=c(bindDeme.individualCount,mean(bindVarTemps>(bindMin+bindBuffer) & bindVarTemps<(bindMax-bindBuffer)));
            writeFile(bindFolder+bindStringFile,paste(bindVarRow,sep=bindStringSep),append=T);
        )");
        static const Pattern survival(R"(
            bindVarFitness=1/(1+bindScalarRho*bindVarLocal);
            bindVarTemps=bindMap.mapValue(bindVarAnimals.spatialPosition)+bindSeries[sim.cycle];
            bindVarFitness[bindVarTemps<(bindMin+bindBuffer) | bindVarTemps>(bindMax-bindBuffer)]=0.0;
            bindVarAnimals.fitnessScaling=bindVarFitness;
        )");
        printRange=early.take(print);
        bool logArea=early.take(log);
        if (!early.take(density) || !early.take(survival)) return false;

        auto &b=early.bindings;
        auto &sym=p.species_.community_.SymbolTable();
        if (!bindMap(p,getMap(b.at("bindMap"),sym))) return false;
        if (logArea) {
            auto *folder=symbolValue(b.at("bindFolder"),sym);
            if (!folder || folder->Type()!=EidosValueType::kValueString ||
                folder->Count()!=1 || folder->DimensionCount()!=1) return false;
            separator=b.text("bindStringSep");
            path=folder->StringAtIndex_NOCAST(0,nullptr)+b.text("bindStringFile");
            if (path.empty()) return false;
        }
        auto *series=symbolValue(b.at("bindSeries"),sym);
        auto cycle=p.species_.Cycle();
        if (!series || series->Type()!=EidosValueType::kValueFloat || series->DimensionCount()!=1 ||
            cycle<0 || cycle>=series->Count()) return false;
        auto scalar=[&](const char *key) { return constant(b.at(key),sym); };
        surface.increment=scalar("bindScalarIncrement");
        surface.low=scalar("bindMin")+scalar("bindBuffer");
        surface.high=scalar("bindMax")-scalar("bindBuffer");
        surface.fluctuation=series->FloatAtIndex_NOCAST(cycle,nullptr);
        return std::isfinite(surface.low) && std::isfinite(surface.high) &&
            std::isfinite(surface.fluctuation) && std::isfinite(map->values_min_+surface.increment) &&
            std::isfinite(map->values_max_+surface.increment);
    }

    bool byAge(Subpopulation &p, Statements &early) {
        static const Pattern disperse(R"(
            bindVarPoints=bindVarOffspring.spatialPosition;
            bindVarPoints=bindMap.sampleNearbyPoint(bindVarPoints,3*bindScalarSD,"n",bindScalarSD);
            bindVarOffspring.setSpatialPosition(bindVarPoints);
            bindVarAdults=bindDeme.subsetIndividuals(minAge=bindMaturity+1);
            bindDeme.deviatePositions(bindVarAdults,"reprising",INF,"n",bindScalarVelocity);
        )");
        static const Pattern season(R"(
            bindVarRain=(-cos(community.tick/bindScalarPeriod*2*PI)+cos((community.tick-1)/bindScalarPeriod*2*PI))*bindScalarAmplitude;
            bindMap.add(bindVarRain);
            bindMap.add(abs(min(0.0,min(bindMap.gridValues()))));
        )");
        static const Pattern print(R"(
            catn(bindStringLabel);
            catn(min(bindMap.gridValues()));
            catn(bindStringMessage);
            catn(max(bindMap.gridValues()));
        )");
        static const Pattern survival(R"(
            bindDensity.evaluate(bindDeme);
            bindVarAnimals=bindDeme.subsetIndividuals(maxAge=bindMaturity-1);
            bindVarLocal=bindDensity.localPopulationDensity(bindVarAnimals);
            bindVarValues=bindMap.mapValue(bindVarAnimals.spatialPosition);
            bindVarSlopes=bindScalarRho/bindVarValues;
            bindVarAnimals.fitnessScaling=(1-bindScalarJuv)/(1+bindVarSlopes*bindVarLocal);
            bindVarAdults=bindDeme.subsetIndividuals(minAge=bindMaturity);
            bindVarAdults.fitnessScaling=1-bindScalarAdult;
        )");
        static const Pattern colors(R"(
            bindVarAnimals.color=bindStringYoung;
            bindVarAdults.color=bindStringOld;
        )");
        if (!early.take(disperse)) return false;
        bool seasonal=early.take(season);
        printRange=early.take(print);
        if (!early.take(survival)) return false;
        early.take(colors);

        auto &b=early.bindings;
        auto &sym=p.species_.community_.SymbolTable();
        if (!bindMap(p,getMap(b.at("bindMap"),sym)) || map->interpolate_ ||
            map->values_min_<0. || !(map->values_max_>0.)) return false;
        auto scalar=[&](const char *key) { return constant(b.at(key),sym); };
        auto *age=symbolValue(b.at("bindMaturity"),sym);
        double maturation=scalar("bindMaturity");
        if (!age || age->Type()!=EidosValueType::kValueInt ||
            !(maturation>=1. && maturation<INT_MAX/2)) return false;
        velocity=scalar("bindScalarVelocity");
        surface.maturation=int(maturation);
        surface.juvenile=1.-scalar("bindScalarJuv");
        surface.adult=1.-scalar("bindScalarAdult");
        if (seasonal) {
            double period=scalar("bindScalarPeriod");
            if (!(period>=1. && std::isfinite(period))) return false;
            auto wave=[period](double t) { return std::cos(t/period*2.*M_PI); };
            int tick=p.species_.community_.Tick();
            surface.increment=(-wave(tick)+wave(tick-1))*scalar("bindScalarAmplitude");
            surface.correction=std::fabs(std::min(0.,map->values_min_+surface.increment));
        }
        return surface.juvenile>0. && surface.juvenile<=1. && surface.adult>0. && surface.adult<=1. &&
            velocity>0. && std::isfinite(velocity) &&
            std::isfinite((map->values_max_+surface.increment)+surface.correction);
    }
    bool ageConstraints(const InteractionConstraints &female,const InteractionConstraints &male,
                        const InteractionConstraints &receivers,const InteractionConstraints &exerters) const {
        auto matches=[](const InteractionConstraints &c,IndividualSex sex,int minAge,int maxAge) {
            return c.sex_==sex && c.min_age_==minAge && c.max_age_==maxAge &&
                c.migrant_==-1 && c.tag_==SLIM_TAG_UNSET_VALUE && !c.has_tagL_constraints_;
        };
        int a=surface.maturation;
        return matches(female,IndividualSex::kFemale,a+1,-1) &&
            matches(male,IndividualSex::kMale,a+1,-1) &&
            matches(receivers,IndividualSex::kUnspecified,-1,a) &&
            matches(exerters,IndividualSex::kUnspecified,-1,a);
    }
    void report(int cycle,int candidates,int habitat) const {
        // A scalar addition preserves the order of all finite values.
        map->values_min_+=surface.increment;
        map->values_max_+=surface.increment;
        if (surface.maturation) {
            map->values_min_+=surface.correction;
            map->values_max_+=surface.correction;
        }
        if (!map->palette_) {
            map->colors_min_=map->values_min_;
            map->colors_max_=map->values_max_;
        }
        if (printRange && surface.maturation) {
            SLIM_OUTSTREAM << label << std::endl << EidosStringForFloat(map->values_min_) << std::endl
                           << message << std::endl << EidosStringForFloat(map->values_max_) << std::endl;
            return;
        }
        if (printRange)
            SLIM_OUTSTREAM << label << cycle << message << EidosStringForFloat(map->values_min_+surface.fluctuation)
                           << " " << EidosStringForFloat(map->values_max_+surface.fluctuation) << std::endl;
        if (path.empty()) return;
        std::string row=EidosStringForFloat(double(candidates))+separator+
            EidosStringForFloat(double(habitat)/surface.count());
        Eidos_WriteToFile(Eidos_AbsolutePath(path),{&row},true,false,EidosFileFlush::kDefaultFlush);
    }
    bool colors(Subpopulation &p,Node body) const {
        if (!map) return false;
        static const Pattern style(R"(
            bindVarOptimum=(bindMax-bindMin)/2+bindMin;
            for (bindVarInd in bindDeme.individuals) {
                bindVarScore=abs(bindMap.mapValue(bindVarInd.spatialPosition)-bindVarOptimum)/((bindMax-bindMin)/10);
                bindVarInd.color=rgb2color(c(0,bindVarScore,0));
            }
        )");
        auto &sym=p.species_.community_.SymbolTable();
        Bindings b(&sym);
        Statements stmts(body,b);
        if (!stmts.take(style) || !stmts.done() ||
            b.id("bindDeme")!=p.SymbolTableEntry().first ||
            getMap(b.at("bindMap"),sym)!=map) return false;
        double low=constant(b.at("bindMin"),sym),high=constant(b.at("bindMax"),sym);
        double scale=(high-low)/10.,optimum=(high-low)/2.+low;
        if (!(scale>0. && std::isfinite(optimum))) return false;
        // CLI Individual.color has an empty setter. With a finite map
        // and positive scale this loop can produce no other side effects.
#ifdef SLIMGUI
        return false;
#endif
        return true;
    }
};
}
