// Read-only late events. Evaluate supported reads straight from the
// current cohort. Stage a whole statement (including any helper body)
// before emitting anything so an unsupported expression can fall back.
#pragma once
#include <cfenv>
#include <sstream>

namespace spatial {
struct Readout {
    enum Field { Unknown, Deme, Simulation, Animals, Ages, XY, Fitness,
                 Mutations, IDs, Counts, Effects, Substitutions, Fixed, When };
    Residents &live;
    Subpopulation &p;
    Species &sp;
    Community &community;
    Chromosome &chr;
    int tick, size, slots, count;
    const int *registry;
    std::vector<Allele> &alleles;
    Census stats;
    std::map<EidosGlobalStringID,Field> locals;
    std::string &output;
    std::vector<ReadColumn> columns;

    explicit Readout(Residents &s)
        : live(s),p(*s.sub),sp(p.species_),community(sp.community_),chr(*sp.Chromosomes()[0]),
          tick(community.Tick()),size(live.size),slots(p.population_.mutation_block_->last_used_index_+1),
          registry(s.registryFor(chr,count)),alleles(s.alleleCache),stats(census(size,tick)),output(s.staged) {
        alleles.clear();
        output.clear();
    }

    static bool token(Node x,Token t) { return x->token_->token_type_==t; }
    static bool is(Node x,const char *name) {
        return token(x,Token::kTokenIdentifier) && x->token_->token_string_==name;
    }
    static bool call(Node x,int n) { return token(x,Token::kTokenLParen) && x->children_.size()==size_t(n+1); }
    static bool fn(Node x,const char *name,int n=1) { return call(x,n) && is(x->children_[0],name); }
    static bool dot(Node x) { return token(x,Token::kTokenDot) && x->children_.size()==2; }
    Field field(Node x) {
        auto &a = x->children_;
        if (token(x,Token::kTokenIdentifier)) {
            if (x->cached_stringID_==p.SymbolTableEntry().first) return Deme;
            if (x->cached_stringID_==sp.SymbolTableEntry().first) return Simulation;
            auto it = locals.find(x->cached_stringID_);
            if (it!=locals.end()) return it->second;
        }
        if (dot(x)) {
            auto base = field(a[0]);
            if (base==Deme && is(a[1],"individuals")) return Animals;
            if (base==Animals && is(a[1],"age")) return Ages;
            if (base==Animals && is(a[1],"spatialPosition")) return XY;
            if (base==Simulation && is(a[1],"mutations")) return Mutations;
            if (base==Simulation && is(a[1],"substitutions")) return Substitutions;
            if (base==Mutations && is(a[1],"id")) return IDs;
            if (base==Substitutions && is(a[1],"id")) return Fixed;
            if (base==Substitutions && is(a[1],"fixationTick")) return When;
        }
        if ((call(x,0) || call(x,1)) && dot(a[0])) {
            auto &method = a[0]->children_;
            auto owner = field(method[0]);
            if (call(x,0) && owner==Mutations && is(method[1],"effectSizeForTrait")) return Effects;
            if (call(x,1) && is(a[1],"NULL")) {
                if (owner==Simulation && is(method[1],"mutationCounts")) return Counts;
                if (owner==Deme && is(method[1],"cachedFitness")) return Fitness;
            }
        }
        return Unknown;
    }

    bool column(Column what,int n,int digits,bool newline=false) {
        columns.push_back({what,n,digits,newline,output.size(),0,0});
        return true;
    }
    // Keep literal text on the host. Wait for the entire statement to
    // succeed, then interleave it with writes from the transfer buffer.
    bool emit() {
        auto *data = columns.empty() ? nullptr :
            formatColumns(columns.data(),int(columns.size()),tick,p.subpopulation_id_,live.grid.females);
        if (!data && !columns.empty()) return false;
        size_t at = 0;
        for (const auto &c : columns) {
            if (c.position>at) SLIM_OUTSTREAM.write(output.data()+at,c.position-at);
            SLIM_OUTSTREAM.write(data+c.start,c.bytes-!c.newline);
            at = c.position;
        }
        if (output.size()>at) SLIM_OUTSTREAM.write(output.data()+at,output.size()-at);
        output.clear();
        columns.clear();
        return true;
    }
    bool index() {
        if (!count || !alleles.empty()) return true;
        alleles.reserve(count);
        auto &block = *p.population_.mutation_block_;
        for (int i=0;i<count;++i) {
            int id = registry[i];
            if (wfPool().reserved(id)) {
                const auto &event = wfPool().entries[id];
                auto *type = event.type;
                alleles.push_back({event.key,id,type->mutation_type_id_,event.position,p.subpopulation_id_,
                                  event.tick,event.effect,type->DefaultDominanceForTrait(0),
                                  type->DefaultHemizygousDominanceForTrait(0)});
                continue;
            }
            auto &m = block.mutation_buffer_[id];
            auto &effect = block.TraitInfoForIndex(id)[0];
            if (m.mutation_id_<0 || m.subpop_index_<0 || m.origin_tick_<0 ||
                !std::isfinite(effect.dominance_coeff_UNSAFE_)) return false;
            alleles.push_back({m.mutation_id_,id,m.mutation_type_ptr_->mutation_type_id_,
                                int(m.position_),m.subpop_index_,m.origin_tick_,effect.effect_size_,
                                effect.dominance_coeff_UNSAFE_,effect.hemizygous_dominance_coeff_});
        }
        return indexAlleles(size,slots,count,alleles.data());
    }
    bool full() {
        TreeClock timer("spatial_full_setup");
        if (!index()) return false;
        auto &trait = *sp.Traits()[0];
        char values[160];
        std::ostringstream header;
        header << "#OUT: " << tick << " " << sp.Cycle() << " A\nVersion: 9\nFlags: SPACE=2 AGES"
               << (live.grid.females>=0 ? " SEX" : "") << " TRAITS=1\n"
               << "Populations:\np" << p.subpopulation_id_ << " " << size;
        if (live.grid.females>=0) {
            header << " S " << (1.-live.grid.females/double(size));
            std::snprintf(values,sizeof(values),"%.*g %.*g %.*g %.*g",
                          EIDOS_DBL_DIGS,trait._BaselineOffset_M(),EIDOS_DBL_DIGS,trait._BaselineOffset_F(),
                          EIDOS_DBL_DIGS,trait._SubstitutionOffset_M(),EIDOS_DBL_DIGS,trait._SubstitutionOffset_F());
        } else {
            header << " H";
            std::snprintf(values,sizeof(values),"%.*g %.*g",EIDOS_DBL_DIGS,trait._BaselineOffset_H(),
                          EIDOS_DBL_DIGS,trait._SubstitutionOffset_H());
        }
        header << "\nTraits:\ntrait " << trait.Name() << " " << values << "\nIndividuals:\n";
        output += header.str();
        if (!column(Column::Individuals,size,EIDOS_DBL_DIGS,true)) return false;
        std::ostringstream rows;
        rows << "Chromosome: 0 " << chr.Type() << " " << chr.ID() << " " << chr.last_position_
             << " \"" << chr.Symbol() << "\"\nMutations:\n";
        output += rows.str();
        if (count && !column(Column::Mutations,count,EIDOS_FLT_DIGS,true)) return false;
        output += "Haplosomes:\n";
        return column(Column::Haplosomes,2*size,17,true);
    }

    bool vector(Field f,bool formatted) {
        if (f==XY && formatted) return column(Column::Positions,size,17);
        if (f==Fitness && formatted) return column(Column::Fitness,size,17);
        if (f==Ages && !formatted) return column(Column::Age,size,17);
        if ((f==Fixed || f==When) && !formatted) {
            for (size_t i=0;i<chr.substitutions_.size();++i) {
                auto *a = chr.substitutions_[i];
                if (i) output += ' ';
                output += std::to_string(f==Fixed ? a->mutation_id_ : a->fixation_tick_);
            }
            return true;
        }
        if (formatted ? (f!=Effects || !count) : (f!=IDs && f!=Counts)) return false;
        if (!count) return true;
        if (!index()) return false;
        return column(f==Effects ? Column::Effects : f==IDs ? Column::MutationIDs : Column::Counts,count,17);
    }
    bool value(Node x,bool scalar=false) {
        auto &a = x->children_;
        if (token(x,Token::kTokenString)) { output += x->token_->token_string_; return true; }
        if (dot(x) && is(a[0],"community") && is(a[1],"tick")) { output += std::to_string(tick); return true; }
        if (live.grid.females>=0 && dot(x) && field(a[0])==Deme && is(a[1],"firstMaleIndex")) {
            output += std::to_string(live.grid.females);
            return true;
        }
        if (fn(x,"size") && (field(a[1])==Ages || field(a[1])==Animals)) {
            output += std::to_string(size);
            return true;
        }
        if (fn(x,"max") && field(a[1])==Ages) { output += std::to_string(stats.oldest); return true; }
        if (fn(x,"sum")) {
            static const Pattern newborns("sum(bindAges == 0);");
            Bindings b;
            if (b.match(newborns[0],x) && field(b.at("bindAges"))==Ages) {
                output += std::to_string(stats.newborns);
                return true;
            }
        }
        if (fn(x,"paste")) return value(a[1]);
        if (scalar) return false;
        if (fn(x,"format",2) && token(a[1],Token::kTokenString) && a[1]->token_->token_string_=="%.17g")
            return vector(field(a[2]),true);
        return vector(field(x),false);
    }
    bool concatenate(Node x) {
        if (token(x,Token::kTokenString)) return value(x);
        if (!token(x,Token::kTokenPlus) || x->children_.size()!=2) return false;
        return concatenate(x->children_[0]) && value(x->children_[1],true);
    }
    // Let Eidos itself run statements that only read scalar state,
    // use the random stream, or request a simplified tree export. The
    // exporter knows how to consume an active spatial population.
    bool independent(Node x) {
        auto &a = x->children_;
        if (token(x,Token::kTokenNumber) || token(x,Token::kTokenString)) return true;
        if (token(x,Token::kTokenIdentifier)) {
            auto &sym = community.SymbolTable();
            bool fixed = false;
            if (!sym.SymbolDefinedAnywhere_IsConstant(x->cached_stringID_,&fixed) || !fixed) return false;
            return sym.GetValueRawOrRaiseForASTNode(x)->Type()!=EidosValueType::kValueObject;
        }
        if (dot(x)) return (field(a[0])==Deme && is(a[1],"tag")) ||
                            (is(a[0],"community") && is(a[1],"tick"));
        if (token(x,Token::kTokenPlus) && a.size()==2) return independent(a[0]) && independent(a[1]);
        if (!token(x,Token::kTokenLParen) || a.empty() ||
            !(is(a[0],"format") || is(a[0],"runif") || is(a[0],"rdunif") || is(a[0],"rnorm"))) return false;
        for (size_t k=1;k<a.size();++k) {
            Node arg = a[k];
            if (token(arg,Token::kTokenAssign) && arg->children_.size()==2)
                arg = arg->children_[1];
            if (!independent(arg)) return false;
        }
        return true;
    }
    bool host(Node x) {
        auto &a = x->children_;
        if (token(x,Token::kTokenIf) && a.size()==2) return independent(a[0]) && host(a[1]);
        if (fn(x,"catn")) return independent(a[1]);
        if (!(call(x,0) || call(x,1) || call(x,2)) || !dot(a[0])) return false;
        auto &m = a[0]->children_;
        if (field(m[0])!=Simulation) return false;
        if (call(x,0)) return is(m[1],"simulationFinished");
        if (!is(m[1],"treeSeqOutput") || !independent(a[1])) return false;
        if (call(x,1)) return true;
        if (!token(a[2],Token::kTokenAssign) || a[2]->children_.size()!=2) return false;
        auto *argument=a[2]->children_[1];
        if (is(a[2]->children_[0],"simplify")) return is(argument,"F") && live.rawExportable();
        if (!is(a[2]->children_[0],"metadata")) return false;
        bool fixed=false;
        return token(argument,Token::kTokenIdentifier) &&
            community.SymbolTable().SymbolDefinedAnywhere_IsConstant(argument->cached_stringID_,&fixed) && fixed;
    }
    bool statement(Node x,bool helper=false) {
        auto &a = x->children_;
        if (helper && token(x,Token::kTokenLBrace)) {
            for (auto *child : a) if (!statement(child,true)) return false;
            return true;
        }
        if (helper && token(x,Token::kTokenAssign) && a.size()==2 && token(a[0],Token::kTokenIdentifier)) {
            auto id = a[0]->cached_stringID_;
            auto f = field(a[1]);
            return f!=Unknown && !community.SymbolTable().SymbolDefinedAnywhere(id) && locals.emplace(id,f).second;
        }
        if (token(x,Token::kTokenIf) && a.size()==2 && fn(a[0],"size") && field(a[0]->children_[1])==Mutations)
            return !count || statement(a[1],helper);
        if (fn(x,"catn")) {
            if (!(token(a[1],Token::kTokenPlus) ? concatenate(a[1]) : value(a[1]))) return false;
            output += '\n';
            return true;
        }
        if (!call(x,0)) return false;
        if (dot(a[0]) && field(a[0]->children_[0])==Simulation && is(a[0]->children_[1],"outputFull"))
            return full();
        if (helper || !token(a[0],Token::kTokenIdentifier)) return false;
        auto &functions = community.FunctionMap();
        auto it = functions.find(a[0]->token_->token_string_);
        if (it==functions.end()) return false;
        auto &sig = *it->second;
        if (!sig.user_defined_ || !sig.body_script_ || !sig.arg_masks_.empty() ||
            sig.return_mask_!=kEidosValueMaskVOID) return false;
        locals.clear();
        const auto &body = sig.body_script_->AST()->children_;
        bool supported = std::all_of(body.begin(),body.end(),[&](Node child) { return statement(child,true); });
        locals.clear();
        return supported;
    }
};

// If an event ends in arbitrary Eidos, execute its remaining statements
// in the original environment. The view borrows (and never destroys)
// the existing AST nodes. Only complete, side-effect-free reads may be
// consumed before the boundary, so no local assignments cross it.
// Retain the stock file buffering and path handling. Reorder the two
// age classes and format their positions without materializing SLiM
// objects. All matching and rendering finish before opening the file.
inline bool positionFile(Residents &s,Node block,int tick) {
    int age=s.landscape.surface.maturation;
    if (!age || gEidosFloatOutputPrecision!=6) return false;
    static const Pattern pattern(R"(
        bindVarLines=bindStringHeader;
        bindVarAdults=bindDeme.subsetIndividuals(minAge=bindMaturity+1);
        bindVarNumber=size(bindVarAdults);
        bindVarLines=c(bindVarLines,rep(bindStringAdult,bindVarNumber)+bindVarAdults.x+rep(bindStringSeparator,bindVarNumber)+bindVarAdults.y);
        bindVarYoung=bindDeme.subsetIndividuals(maxAge=bindMaturity);
        bindVarCount=size(bindVarYoung);
        bindVarLines=c(bindVarLines,rep(bindStringYoung,bindVarCount)+bindVarYoung.x+rep(bindStringSeparator,bindVarCount)+bindVarYoung.y);
        bindVarFile=bindBase+bindStringPart+community.tick+bindStringSuffix;
        if (!writeFile(bindVarFile,bindVarLines)) stop(bindStringMessage);
    )");
    auto &sym=s.sub->species_.community_.SymbolTable();
    Bindings b(&sym);
    Statements linesToWrite{block,b};
    if (!linesToWrite.take(pattern) || !linesToWrite.done()) return false;
    if (b.id("bindDeme")!=s.sub->SymbolTableEntry().first ||
        constant(b.at("bindMaturity"),sym)!=age) return false;
    auto *base=symbolValue(b.at("bindBase"),sym);
    if (!base || base->Type()!=EidosValueType::kValueString || base->Count()!=1 || base->DimensionCount()!=1)
        return false;
    PositionRows rows{};
    rows.older=s.stats.ages.older;
    auto copy=[](PositionRows::Text &out,const std::string &value) {
        if (value.size()>sizeof(out.bytes)) return false;
        out.length=int(value.size());
        std::memcpy(out.bytes,value.data(),value.size());
        return true;
    };
    if (!copy(rows.adult,b.text("bindStringAdult")) || !copy(rows.young,b.text("bindStringYoung")) ||
        !copy(rows.separator,b.text("bindStringSeparator"))) return false;
    TreeClock timer("spatial_positions");
    ReadColumn col{Column::AgeLocations,s.size,6,true,0,0,0};
    const char *data=formatColumns(&col,1,tick,s.sub->subpopulation_id_,s.grid.females,rows);
    if (!data || col.bytes<1) return false;
    auto path=base->StringAtIndex_NOCAST(0,nullptr)+b.text("bindStringPart")+std::to_string(tick)+b.text("bindStringSuffix");
    std::string header=b.text("bindStringHeader"),lines(data,col.bytes-1);
    Eidos_WriteToFile(Eidos_AbsolutePath(path),{&header,&lines},false,false,EidosFileFlush::kDefaultFlush);
    return true;
}

struct LateEvent {
    SLiMEidosBlock *block;
    Node original;
    EidosASTNode tail;
    bool pending = true;
    LateEvent(SLiMEidosBlock *b,Residents &s,int tick)
        : block(b),original(b->compound_statement_node_),tail(original->token_) {
        if (!s.active() || !b->block_active_) return;
        size_t i = 0;
        bool safe = false;
        auto &body = original->children_;
        if (s.size && body.size()==1 && body[0]->token_->token_type_==Token::kTokenIf &&
            body[0]->children_.size()==2 && !std::getenv("SLIM_GPU_HOST_OBSERVERS")) {
            static const Pattern extinct("bindDeme.individualCount == 0;");
            Bindings guards;
            if (guards.match(extinct[0],body[0]->children_[0]) &&
                guards.id("bindDeme")==s.sub->SymbolTableEntry().first) {
                pending=false;
                return;
            }
        }
        if (s.size && !std::getenv("SLIM_GPU_HOST_OBSERVERS") && std::fegetround()==FE_TONEAREST) {
            TreeClock timer("spatial_observe");
            if (s.landscape.colors(*s.sub,original) || positionFile(s,original,tick)) {
                pending=false;
                return;
            }
            Readout reader(s);
            for (;i<body.size();++i) {
                if (!reader.statement(body[i]) || !reader.emit()) break;
            }
            safe = std::all_of(body.begin()+i,body.end(),[&](Node x) { return reader.host(x); });
            if (i) {
                SLIM_OUTSTREAM.flush();
                if (s.trace) std::fprintf(stderr,"SPATIAL_OBSERVE %d %zu\n",tick,i);
            }
        }
        pending = i<body.size();
        if (pending) {
            if (!safe) s.restore(tick);
            if (i) {
                tail.cached_evaluator_ = original->cached_evaluator_;
                tail.children_.assign(body.begin()+i,body.end());
                block->compound_statement_node_ = &tail;
            }
        }
    }
    ~LateEvent() {
        block->compound_statement_node_ = original;
        tail.children_.clear();
    }
};
}
