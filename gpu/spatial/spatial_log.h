// Let LogFile supply its ordinary formatting, dictionary state and file
// handling. Only answer expressions whose values are known on the device.
// An unknown expression must see a materialized population before Eidos
// evaluates it, even if a previous column was accelerated.
#pragma once
#include "gpu/integration/spatial_log.h"
namespace spatial {
// The dictionary exposes the full double even when the file only needs
// six digits. Resolve that value before returning control to Eidos. The
// next AppendNewRow removes all keys, so an unread row needs no replay.
void Residents::resolveMean() {
    auto &p=pendingMean;
    if (!p.file) return;
    int count=p.n-p.ages.mature.size();
    auto *v=juvenileDensities(p.n,p.females,p.ages,DensityRead::Previous);
    double x=Eidos_SIMD::sum_float64(v,count)/double(count);
    p.file->SetKeyValue_StringKeys(p.key,EidosValue_SP(new (gEidosValuePool->AllocateChunk()) EidosValue_Float(x)));
    p.file=nullptr;
}

struct LogColumn {
    Residents &state;
    Subpopulation &sub;
    EidosValue_SP &result;
    LogFile &file;
    const std::string &key;
    int precision;

    bool integer(int64_t x) {
        result=EidosValue_SP(new (gEidosValuePool->AllocateChunk()) EidosValue_Int(x));
        return true;
    }
    bool real(double x) {
        result=EidosValue_SP(new (gEidosValuePool->AllocateChunk()) EidosValue_Float(x));
        return true;
    }
    bool custom(Node x) {
        static const Pattern reads(R"(
            mean(bindDeme.individuals.age);
            mean(bindDeme.lifetimeReproductiveOutput);
            return exists(bindStringLabel) ? bindSpecies.mutationFrequencies(NULL,bindMutation) else NAN;
        )");
        Bindings b;
        if (b.match(reads[0],x))
            return b.id("bindDeme")==sub.SymbolTableEntry().first &&
                sub.species_.PedigreesEnabledByUser() && real(double(state.stats.totalAge)/state.size);
        if (b.match(reads[1],x))
            return b.id("bindDeme")==sub.SymbolTableEntry().first &&
                sub.species_.PedigreesEnabledByUser() && state.deceased &&
                real(double(state.stats.totalOffspring)/state.deceased);
        if (b.match(reads[2],x) && b.id("bindSpecies")==sub.species_.SymbolTableEntry().first) {
            auto *id=b.at("bindMutation");
            if (b.text("bindStringLabel")!=id->token_->token_string_) return false;
            auto &sym=sub.species_.community_.SymbolTable();
            if (!sym.SymbolDefinedAnywhere(id->cached_stringID_)) return real(std::numeric_limits<double>::quiet_NaN());
            auto *m=mutationSymbol(id,sym);
            if (state.selectedSlot>=0 && m==sub.population_.mutation_block_->mutation_buffer_+state.selectedSlot)
                return real(double(state.stats.copies)/(2*state.size));
        }
        return false;
    }
    bool ageColumn(Node body) {
        static const Pattern reads(R"(
            bindDeme.subsetIndividuals(minAge=bindMaturity).size();
            bindDeme.subsetIndividuals(maxAge=bindMaturity-1).size();
            bindDensity.evaluate(bindDeme);
            mean(bindDensity.localPopulationDensity(bindDeme.subsetIndividuals(maxAge=bindMaturity-1)));
        )");
        const auto &a=body->children_;
        Bindings b;
        bool density=a.size()==2;
        bool countJuveniles=false;
        if (density) {
            if (!b.match(reads[2],a[0]) || !b.match(reads[3],a[1])) return false;
        } else {
            if (a.size()!=1) return false;
            if (!b.match(reads[0],a[0])) {
                if (!b.match(reads[1],a[0])) return false;
                countJuveniles=true;
            }
        }
        auto &community=sub.species_.community_;
        auto &sym=community.SymbolTable();
        if (b.id("bindDeme")!=sub.SymbolTableEntry().first ||
            constant(b.at("bindMaturity"),sym)!=state.landscape.surface.maturation) return false;
        int adults=state.stats.ages.mature.size();
        int juveniles=state.size-adults;
        if (!density) return integer(countJuveniles ? juveniles : adults);
        if (b.id("bindDensity")!=state.densityID) return false;
        TreeClock timer("spatial_log_density");
        if (!juveniles) return real(std::numeric_limits<double>::quiet_NaN());
        auto &pending=state.pendingMean;
        if (!pending.file && precision<=9) {
            auto *range=juvenileDensities(state.size,state.grid.females,state.stats.ages,DensityRead::Bounds);
            if (range) {
                // Only the formatted value is known until an Eidos read.
                double lo=range[0],hi=range[1];
                int old=gEidosFloatOutputPrecision;
                gEidosFloatOutputPrecision=precision;
                bool identical=std::isfinite(lo) && std::isfinite(hi) &&
                    EidosStringForFloat(lo)==EidosStringForFloat(hi);
                gEidosFloatOutputPrecision=old;
                if (identical) {
                    pending.file=&file;
                    pending.key=key;
                    pending.n=state.size;
                    pending.females=state.grid.females;
                    pending.ages=state.stats.ages;
                    return real(lo);
                }
            }
        }
        if (state.trace) std::fprintf(stderr,"SPATIAL_EXACT_MEAN %d\n",community.Tick());
        auto *v=juvenileDensities(state.size,state.grid.females,state.stats.ages,DensityRead::Current);
        return real(Eidos_SIMD::sum_float64(v,juveniles)/double(juveniles));
    }
    bool evaluate(const LogFileGeneratorInfo &g) {
        using G=LogFileGeneratorType;
        if (g.type_==G::kGenerator_SubpopulationSize && g.objectid_==sub.subpopulation_id_)
            return integer(state.size);
        if (g.type_!=G::kGenerator_CustomScript || !g.script_) return false;
        if (state.landscape.surface.maturation && ageColumn(g.script_->AST())) return true;
        auto &body=g.script_->AST()->children_;
        return body.size()==1 && custom(body[0]);
    }
};

bool generateColumn(const LogFileGeneratorInfo &info,EidosValue_SP &value,LogFile &file,
                    const std::string &key,int precision,bool first) {
    auto &s=residents();
    if (!s.active()) return false;
    if (first && s.pendingMean.file==&file) s.pendingMean.file=nullptr;
    using G=LogFileGeneratorType;
    if (info.type_==G::kGenerator_Cycle || info.type_==G::kGenerator_CycleStage ||
        info.type_==G::kGenerator_Tick || info.type_==G::kGenerator_SuppliedColumn) return false;
    int tick=s.sub->species_.community_.Tick();
    if (s.bounded && s.size && LogColumn{s,*s.sub,value,file,key,precision}.evaluate(info)) return true;
    if (s.trace) std::fprintf(stderr,"SPATIAL_LOG_RESTORE %d %d\n",tick,int(info.type_));
    s.restore(tick);
    return false;
}
}
