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
using slim_gpu::syntax::Statements;

// Lookups are speculative. An undefined name or unexpected object
// belongs to the interpreter, which owns the script diagnostic.
inline EidosValue *symbolValue(Node x,EidosSymbolTable &symbols) {
    if (x->token_->token_type_!=Token::kTokenIdentifier ||
        !symbols.SymbolDefinedAnywhere(x->cached_stringID_)) return nullptr;
    return symbols.GetValueRawOrRaiseForASTNode(x);
}

template<class T> T *objectSymbol(Node x,EidosSymbolTable &symbols,const EidosClass *type) {
    auto *v=symbolValue(x,symbols);
    if (!v || v->Type()!=EidosValueType::kValueObject || v->Count()!=1 || v->DimensionCount()!=1 ||
        static_cast<EidosValue_Object *>(v)->Class()!=type) return nullptr;
    return static_cast<T *>(v->ObjectData()[0]);
}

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

inline InteractionType *interactionFor(Community &community, EidosGlobalStringID id) {
    for (auto &entry : community.AllInteractionTypes())
        if (entry.second->SymbolTableEntry().first == id) return entry.second;
    return nullptr;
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
        static const Pattern nearest("bindVarMate = bindInteraction.nearestNeighbors(individual, 1);");
        static const Pattern mates("bindVarMate = bindInteraction.nearestInteractingNeighbors(individual, 1);");
        static const Pattern crossing(R"(
            if (!size(bindVarMate)) return;
            bindVarChild = subpop.addCrossed(individual, bindVarMate);
        )");
        static const Pattern direct("bindVarPos = individual.spatialPosition + rnorm(2, 0.0, bindExprSigma);");
        static const Pattern local(R"(
            bindVarSD = bindExprSigma;
            bindVarPos = individual.spatialPosition + rnorm(2, 0.0, bindVarSD);
        )");
        static const Pattern wraps("if (!subpop.pointInBounds(bindVarPos)) subpop.tag = subpop.tag + 1;");
        static const Pattern place("bindVarChild.setSpatialPosition(subpop.pointPeriodic(bindVarPos));");
        static const Pattern daughters("bindVarChild.sex == \"F\";");
        static const Pattern sons("bindVarChild.sex == \"M\";");
        auto &symbols = community.SymbolTable();
        Bindings bindings(&symbols);
        Statements steps(body,bindings);
        if (!steps.take(sexual ? mates : nearest) || !steps.take(crossing)) return false;
        if (!(sexual && steps.take(local)) && !steps.take(direct)) return false;
        countWraps=steps.take(wraps);
        if (!steps.take(place) || !steps.done()) return false;

        interaction = interactionFor(community,bindings.id("bindInteraction"));
        Node sigma = bindings.at("bindExprSigma");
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
