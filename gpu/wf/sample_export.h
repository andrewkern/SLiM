#pragma once
#include "gpu/wf/deme_layout.h"
#include "gpu/wf/deme_events.h"

namespace slim_gpu {
// A terminal sample/export observes pedigree fields and the mutation
// registry, but does not inspect haplosomes. Check the complete statement
// list, including zero-argument helpers. The interpreter still draws the
// sample, remembers individuals, writes output and ends the simulation.
struct SampleExport : DemeEvent {
    using DemeEvent::DemeEvent;
    bool finished=false;

    bool terminal(Node output,Node finish) {
        static const syntax::Pattern plain("sim.treeSeqOutput(bindValue);");
        static const syntax::Pattern meta("sim.treeSeqOutput(bindValue, metadata=bindMeta);");
        static const syntax::Pattern done("sim.simulationFinished();");
        syntax::Bindings binding;
        if (!binding.match(done[0],finish)) return false;
        if (!binding.match(plain[0],output) && !binding.match(meta[0],output)) return false;
        auto *path=binding.names.at("bindValue");
        if (path->token_->token_type_!=Token::kTokenString &&
            path->token_->token_type_!=Token::kTokenIdentifier) return false;
        finished=true;
        return true;
    }

    bool permits(const SLiMEidosBlock &block) {
        const auto &body=block.compound_statement_node_->children_;
        if (finished || body.empty() || body.size()>3) return false;
        size_t first=diagnostic(body[0]) ? 1 : 0;
        if (body.size()==first+2) {
            static const syntax::Pattern sample(
                "bindGroup=bindPop.sampleIndividuals(bindValue); sim.treeSeqRememberIndividuals(bindGroup);");
            syntax::Bindings binding;
            if (binding.match(sample[0],body[first]) && binding.match(sample[1],body[first+1]))
                return deme(binding.names.at("bindPop")) && numeric(binding.names.at("bindValue")) &&
                       binding.locals(community.SymbolTable(),{"bindGroup"});
            return terminal(body[first],body[first+1]);
        }
        if (body.size()!=first+1) return false;
        auto *call=body[first];
        if (call->token_->token_type_!=Token::kTokenLParen || call->children_.size()!=1 ||
            call->children_[0]->token_->token_type_!=Token::kTokenIdentifier) return false;
        auto &functions=community.FunctionMap();
        auto f=functions.find(call->children_[0]->token_->token_string_);
        if (f==functions.end()) return false;
        auto &sig=*f->second;
        if (!sig.user_defined_ || !sig.body_script_ || !sig.arg_names_.empty()) return false;
        auto *node=sig.body_script_->AST();
        if (node->children_.size()==1 && node->children_[0]->token_->token_type_==Token::kTokenLBrace)
            node=node->children_[0];
        const auto &commands=node->children_;
        return commands.size()==2 && terminal(commands[0],commands[1]);
    }
};
}
