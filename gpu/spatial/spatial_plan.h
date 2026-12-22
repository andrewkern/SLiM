// Recognize a small expression language in the already parsed Eidos AST.
// No dependence on source formatting, the script filename, IDs or cohort size.
#pragma once
#include "gpu/spatial/spatial_mates.h"
#include "eidos_script.h"
#include <map>
#include <cmath>

namespace spatial {
using Node = const EidosASTNode *;
using Token = EidosTokenType;
struct Pattern {
    EidosScript script;
    explicit Pattern(const char *source) : script(source) {
        script.Tokenize();
        script.ParseInterpreterBlockToAST(false);
    }
    Node operator[](int i) const { return script.AST()->children_[i]; }
};

struct Bindings {
    std::map<std::string,Node> names;
    bool match(Node pattern, Node expr) {
        Token token = pattern->token_->token_type_;
        const auto &name = pattern->token_->token_string_;
        if (token==Token::kTokenIdentifier && name.compare(0,4,"bind")==0) {
            if (name=="bindLabel" || name=="bindMessage") {
                if (expr->token_->token_type_!=Token::kTokenString) return false;
            } else if (name!="bindSigma" && expr->token_->token_type_!=Token::kTokenIdentifier)
                return false;
            auto bound = names.emplace(name,expr);
            return bound.second || bound.first->second->cached_stringID_==expr->cached_stringID_;
        }
        if (token!=expr->token_->token_type_ ||
            pattern->children_.size()!=expr->children_.size()) return false;
        if ((token==Token::kTokenIdentifier || token==Token::kTokenNumber || token==Token::kTokenString)
            && name!=expr->token_->token_string_) return false;
        for (size_t i=0;i<pattern->children_.size();++i)
            if (!match(pattern->children_[i],expr->children_[i])) return false;
        return true;
    }
    // Assignments must create distinct locals. A constant binding would
    // make the assignment fail and must be handled by the interpreter.
    bool locals(EidosSymbolTable &symbols,std::initializer_list<const char *> keys) const {
        for (auto key : keys) {
            auto id = names.at(key)->cached_stringID_;
            if (id==gID_individual || id==gID_subpop || id==gID_self ||
                symbols.SymbolDefinedAnywhere(id)) return false;
            for (auto other : keys)
                if (key!=other && names.at(other)->cached_stringID_==id) return false;
        }
        return true;
    }
};

inline double constant(Node node, EidosSymbolTable &symbols) {
    EidosValue *value = nullptr;
    if (node->token_->token_type_==Token::kTokenNumber)
        value = node->cached_literal_value_.get();
    if (node->token_->token_type_==Token::kTokenIdentifier) {
        bool fixed = false;
        if (symbols.SymbolDefinedAnywhere_IsConstant(node->cached_stringID_, &fixed) && fixed)
            value = symbols.GetValueRawOrRaiseForASTNode(node);
    }
    if (!value || value->Count()!=1 || value->DimensionCount()!=1 ||
        (value->Type()!=EidosValueType::kValueInt && value->Type()!=EidosValueType::kValueFloat))
        return NAN;
    return value->NumericAtIndex_NOCAST(0,nullptr);
}

struct Mating {
    InteractionType *interaction = nullptr;
    double sd = 0.;
    bool countWraps = false;
    bool prepare(Community &community, Node body) {
        const auto &statements = body->children_;
        if (statements.size()!=5 && statements.size()!=6) return false;
        // Match the operations and data dependencies, including the
        // empty-result test. Counting wrapped births is optional.
        static const Pattern crossing(R"(
            bindMate = bindInteraction.nearestNeighbors(individual, 1);
            if (!size(bindMate)) return;
            bindChild = subpop.addCrossed(individual, bindMate);
            bindPos = individual.spatialPosition + rnorm(2, 0.0, bindSigma);
            if (!subpop.pointInBounds(bindPos)) subpop.tag = subpop.tag + 1;
            bindChild.setSpatialPosition(subpop.pointPeriodic(bindPos));
        )");
        countWraps = statements.size()==6;
        Bindings bindings;
        for (size_t i=0;i<statements.size();++i) {
            int k = (i==4 && !countWraps) ? 5 : int(i);
            if (!bindings.match(crossing[k],statements[i])) return false;
        }
        auto &symbols = community.SymbolTable();
        if (!bindings.locals(symbols,{"bindMate","bindChild","bindPos"})) return false;
        auto symbol = bindings.names.at("bindInteraction")->cached_stringID_;
        for (auto &entry : community.AllInteractionTypes())
            if (entry.second->SymbolTableEntry().first==symbol) interaction = entry.second;
        Node sigma = bindings.names.at("bindSigma");
        if (sigma->token_->token_type_==Token::kTokenDiv)
            sd = constant(sigma->children_[0],symbols)/constant(sigma->children_[1],symbols);
        else sd = constant(sigma,symbols);
        return interaction && sd>=0. && std::isfinite(sd);
    }
};

inline double periodic(double a,double extent) {
    while (a<0.) a+=extent;
    while (a>extent) a-=extent;
    return a;
}
}
