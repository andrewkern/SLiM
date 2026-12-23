// Match operations in parsed Eidos expressions without depending on
// whitespace, source positions or the name of a script.
#pragma once
#include "eidos_script.h"
#include <map>

namespace slim_gpu {
namespace syntax {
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
            } else if (name!="bindSigma" && name!="bindValue" && expr->token_->token_type_!=Token::kTokenIdentifier)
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
}
}
