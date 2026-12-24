// Recognize drawByStrength() and the Poisson brood rate. Schedule
// validates the interaction and callback before either RNG is used.
#pragma once
#include "gpu/spatial/spatial_plan.h"
#include "eidos_simd.h"
#include "mutation.h"

namespace spatial {
inline Mutation *mutationSymbol(Node x,EidosSymbolTable &symbols) {
    return objectSymbol<Mutation>(x,symbols,gSLiM_Mutation_Class);
}
struct WeightedMating {
    double fecundity = 0., broodRates[3]{};
    Mutation *allele = nullptr;
    bool variable = false;

    static double rate(Node node,EidosSymbolTable &symbols) {
        if (node->token_->token_type_==Token::kTokenMult && node->children_.size()==2) {
            double a = constant(node->children_[0],symbols);
            double b = constant(node->children_[1],symbols);
            if (a>0. && b>0. && a<=10. && b<=10.) return a*b;
            return NAN;
        }
        return constant(node,symbols);
    }
    bool prepare(Community &community, Node callback, Mating &pair) {
        static const Pattern mating(R"(
            bindVarMate = bindMates.drawByStrength(individual, 1);
            if (bindVarMate.size())
                subpop.addCrossed(individual, bindVarMate, count=rpois(1, bindExprValue));
        )");
        static const Pattern selection(R"(
            bindVarCount=sum(individual.haplosomes.containsMutations(bindMutation));
            bindVarAdvantage=2*bindEffect*(bindDominance*asFloat(bindVarCount==1)+asFloat(bindVarCount==2));
        )");
        static const Pattern adjusted("bindBase*(1+bindVarAdvantage)+bindVarAdvantage;");
        auto &symbols=community.SymbolTable();
        Bindings b(&symbols);
        Statements body(callback,b);
        bool selected=body.take(selection);
        if (!body.take(mating) || !body.done()) return false;
        Node expr=b.at("bindExprValue");
        if (selected) {
            if (!b.match(adjusted[0],expr)) return false;
            allele=mutationSymbol(b.at("bindMutation"),symbols);
            if (!allele || allele->state_!=MutationState::kInRegistry) return false;
            double base=constant(b.at("bindBase"),symbols);
            double effect=constant(b.at("bindEffect"),symbols);
            double dominance=constant(b.at("bindDominance"),symbols);
            for (int k=0;k<3;++k) {
                double advantage=2.*effect*(dominance*double(k==1)+double(k==2));
                broodRates[k]=base*(1.+advantage)+advantage;
                if (!(broodRates[k]>0. && broodRates[k]<=10.)) return false;
                if (broodRates[k]!=broodRates[0]) variable=true;
            }
            fecundity=broodRates[0];
        } else fecundity = rate(expr,symbols);
        if (!(fecundity>0. && fecundity<=10.)) return false;
        pair.interaction = interactionFor(community, b.id("bindMates"));
        return pair.interaction != nullptr;
    }
};
}
