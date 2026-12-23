#pragma once
#include "gpu/common/eidos_pattern.h"

namespace slim_gpu {
// The interpreter still executes every statement, with the original
// rounding, console output and error handling. This check only identifies
// events that cannot inspect or modify the deferred individual state.
struct DemeEvent {
    using Node = syntax::Node;
    using Token = syntax::Token;
    Community &community;
    std::vector<EidosGlobalStringID> locals;
    std::string splitSymbol;
    explicit DemeEvent(Community &c) : community(c) {}

    static bool is(Node x,const char *name) {
        return x->token_->token_type_==Token::kTokenIdentifier && x->token_->token_string_==name;
    }
    bool deme(Node x) const {
        if (x->token_->token_type_!=Token::kTokenIdentifier) return false;
        if (!splitSymbol.empty() && is(x,splitSymbol.c_str())) return true;
        for (auto &entry:community.AllSpecies()[0]->population_.subpops_)
            if (x->cached_stringID_==entry.second->SymbolTableEntry().first) return true;
        return false;
    }
    bool numeric(Node x) const {
        auto &v=x->children_;
        switch (x->token_->token_type_) {
            case Token::kTokenNumber: return true;
            case Token::kTokenIdentifier: {
                if (std::find(locals.begin(),locals.end(),x->cached_stringID_)!=locals.end()) return true;
                bool fixed=false;
                auto &symbols=community.SymbolTable();
                if (!symbols.SymbolDefinedAnywhere_IsConstant(x->cached_stringID_,&fixed) || !fixed) return false;
                auto *value=symbols.GetValueRawOrRaiseForASTNode(x);
                return value->Count()==1 && (value->Type()==EidosValueType::kValueInt ||
                                             value->Type()==EidosValueType::kValueFloat);
            }
            case Token::kTokenDot:
                return v.size()==2 && ((is(v[0],"community") && is(v[1],"tick")) ||
                    (is(v[0],"sim") && is(v[1],"cycle")) || (deme(v[0]) && is(v[1],"individualCount")));
            case Token::kTokenPlus: case Token::kTokenMinus: case Token::kTokenMult:
            case Token::kTokenDiv: case Token::kTokenMod: case Token::kTokenExp:
                for (auto *child:v) if (!numeric(child)) return false;
                return true;
            case Token::kTokenLParen:
                if (v.size()!=2 || !(is(v[0],"asInteger") || is(v[0],"asFloat") || is(v[0],"exp") ||
                    is(v[0],"round") || is(v[0],"ceil") || is(v[0],"floor") || is(v[0],"log"))) return false;
                return numeric(v[1]);
            default: return false;
        }
    }

    bool migrationArgument(Node x,bool sources) const {
        auto scalar = [&](Node item) { return numeric(item) || (sources && deme(item)); };
        if (scalar(x)) return true;
        const auto &v = x->children_;
        return x->token_->token_type_==Token::kTokenLParen && v.size()>1 && is(v[0],"c") &&
               std::all_of(v.begin()+1,v.end(),scalar);
    }

    // Some generators print the event source before changing a parameter.
    // Check the actual helper definition. A function with the same name
    // could read individuals, draw random numbers or run arbitrary code.
    bool diagnostic(Node call) const {
        static const syntax::Pattern source("dbg(self.source);");
        static const syntax::Pattern body(R"(if (verbosity >= debug_level) { catn(community.tick + ": " + s); })");
        syntax::Bindings match;
        if (!match.match(source[0],call)) return false;
        auto &functions=community.FunctionMap();
        auto f=functions.find("dbg");
        if (f==functions.end()) return false;
        auto &sig=*f->second;
        if (!sig.user_defined_ || !sig.body_script_ || sig.arg_names_.size()!=2 ||
            sig.arg_names_[0]!="s" || sig.arg_names_[1]!="debug_level") return false;
        const auto &stmts=sig.body_script_->AST()->children_;
        if (stmts.size()!=1) return false;
        auto *test=stmts[0];
        if (test->token_->token_type_==Token::kTokenLBrace && test->children_.size()==1)
            test=test->children_[0];
        return match.match(body[0],test);
    }
    // Accept one late split followed by ordinary rate or size changes.
    // Eidos resolves the IDs, validates the actual arguments and performs
    // the sampling. This check must reject any access to the genotypes.
    bool split(Node call) {
        auto &loop=generationLoop();
        if (!loop.structured || loop.uniform || !splitSymbol.empty() ||
            community.CycleStage()!=SLiMCycleStage::kWFStage5ExecuteLateScripts ||
            std::getenv("SLIM_GPU_HOST_SPLITS")) return false;
        const auto &a=call->children_;
        if (call->token_->token_type_!=Token::kTokenLParen || a.size()!=4) return false;
        const auto &method=a[0]->children_;
        if (a[0]->token_->token_type_!=Token::kTokenDot || method.size()!=2 ||
            !is(method[0],"sim") || !is(method[1],"addSubpopSplit") ||
            !numeric(a[2]) || !(numeric(a[3]) || deme(a[3]))) return false;
        auto id=a[1]->token_->token_string_;
        if (a[1]->token_->token_type_==Token::kTokenString && !id.empty() && id[0]=='p')
            id.erase(0,1);
        else if (a[1]->token_->token_type_!=Token::kTokenNumber) return false;
        if (id.empty() || id.find_first_not_of("0123456789")!=std::string::npos) return false;
        splitSymbol="p"+id;
        return true;
    }
    bool allows(const SLiMEidosBlock &block) {
        locals.clear();
        bool change=false;
        Node splitResult=nullptr;
        for (auto *x:block.compound_statement_node_->children_) {
            auto &a=x->children_;
            if (x->token_->token_type_==Token::kTokenAssign && a.size()==2 &&
                a[0]->token_->token_type_==Token::kTokenIdentifier) {
                auto id=a[0]->cached_stringID_;
                if (id==gID_self || community.SymbolTable().SymbolDefinedAnywhere(id)) return false;
                if (numeric(a[1])) locals.push_back(id);
                else if (split(a[1])) {
                    splitResult=a[0];
                    change=true;
                } else return false;
                continue;
            }
            if (splitResult && x->token_->token_type_==Token::kTokenAssign && a.size()==2 &&
                a[0]->token_->token_type_==Token::kTokenDot && a[0]->children_.size()==2 &&
                is(a[0]->children_[0],splitResult->token_->token_string_.c_str()) &&
                is(a[0]->children_[1],"name") && a[1]->token_->token_type_==Token::kTokenString)
                continue;
            if (x->token_->token_type_!=Token::kTokenLParen || a.empty()) return false;
            if (a.size()==4 && split(x)) {
                change=true;
                continue;
            }
            if (a.size()==2 && diagnostic(x)) continue;
            const auto &method=a[0]->children_;
            if (a[0]->token_->token_type_!=Token::kTokenDot || method.size()!=2 || !deme(method[0]))
                return false;
            if (a.size()==2 && is(method[1],"setSubpopulationSize") && numeric(a[1]))
                change=true;
            else if (a.size()==3 && is(method[1],"setMigrationRates") &&
                     migrationArgument(a[1],true) && migrationArgument(a[2],false))
                change=true;
            else return false;
        }
        return change;
    }
};
}
