// Recognize a small expression language in the already parsed Eidos AST.
// No dependence on source formatting, the script filename, IDs or cohort size.
#pragma once
#include "gpu/spatial/spatial_mates.h"
#include "gpu/common/eidos_pattern.h"
#include <map>
#include <cmath>

namespace spatial {
using slim_gpu::syntax::Node;
using slim_gpu::syntax::Token;
using slim_gpu::syntax::Pattern;
using slim_gpu::syntax::Bindings;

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
    double sd = 0., sonSD = 0.;
    bool countWraps = false;
    static double deviation(Node sigma,EidosSymbolTable &symbols) {
        if (sigma->token_->token_type_==Token::kTokenDiv)
            return constant(sigma->children_[0],symbols)/constant(sigma->children_[1],symbols);
        return constant(sigma,symbols);
    }
    bool prepare(Community &community, Node body, bool sexual=false) {
        const auto &statements = body->children_;
        if (statements.size()<5 || statements.size()>(sexual ? 7u : 6u)) return false;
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
        static const Pattern mates("bindMate = bindInteraction.nearestInteractingNeighbors(individual, 1);");
        static const Pattern local("bindVariable = bindValue;");
        static const Pattern daughters("bindChild.sex == \"F\";");
        static const Pattern sons("bindChild.sex == \"M\";");
        Bindings bindings;
        if (!bindings.match(sexual ? mates[0] : crossing[0],statements[0]) ||
            !bindings.match(crossing[1],statements[1]) || !bindings.match(crossing[2],statements[2]))
            return false;
        size_t pos = 3;
        // Accept a direct SD expression or a separate local immediately
        // before the displacement. The local must feed rnorm() unchanged.
        if (sexual && statements.size()>5 && statements[pos]->children_.size()==2 &&
            statements[pos]->children_[1]->token_->token_type_==Token::kTokenConditional) {
            if (!bindings.match(local[0],statements[pos++])) return false;
        }
        if (!bindings.match(crossing[3],statements[pos++])) return false;
        countWraps = statements.size()==pos+2;
        if (countWraps && !bindings.match(crossing[4],statements[pos++])) return false;
        if (statements.size()!=pos+1 || !bindings.match(crossing[5],statements[pos])) return false;
        auto &symbols = community.SymbolTable();
        Node sigma = bindings.names.at("bindSigma");
        if (bindings.names.count("bindVariable")) {
            if (!bindings.locals(symbols,{"bindMate","bindChild","bindPos","bindVariable"}) ||
                sigma->token_->token_type_!=Token::kTokenIdentifier ||
                bindings.names.at("bindVariable")->cached_stringID_!=sigma->cached_stringID_) return false;
            sigma = bindings.names.at("bindValue");
        } else if (!bindings.locals(symbols,{"bindMate","bindChild","bindPos"})) return false;
        auto symbol = bindings.names.at("bindInteraction")->cached_stringID_;
        for (auto &entry : community.AllInteractionTypes())
            if (entry.second->SymbolTableEntry().first==symbol) interaction = entry.second;
        if (sexual && sigma->token_->token_type_==Token::kTokenConditional) {
            auto &args = sigma->children_;
            if (args.size()!=3) return false;
            bool female = bindings.match(daughters[0],args[0]);
            if (!female && !bindings.match(sons[0],args[0])) return false;
            sd = deviation(args[female ? 1 : 2],symbols);
            sonSD = deviation(args[female ? 2 : 1],symbols);
        } else sd = sonSD = deviation(sigma,symbols);
        return interaction && sd>=0. && std::isfinite(sd) && sonSD>=0. && std::isfinite(sonSD);
    }
};

inline double periodic(double a,double extent) {
    while (a<0.) a+=extent;
    while (a>extent) a-=extent;
    return a;
}
}
