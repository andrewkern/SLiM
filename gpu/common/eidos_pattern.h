// Match operations in parsed Eidos expressions without depending on
// whitespace, source positions or the name of a script.
#pragma once
#include "eidos_script.h"
#include <stdexcept>
#include <vector>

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
    size_t size() const { return script.AST()->children_.size(); }
    Node operator[](size_t i) const { return script.AST()->children_[i]; }
};

// Placeholders in a Pattern are ordinary Eidos identifiers. bindVar
// declares a distinct local, bindString takes a literal, bindScalar
// accepts a number or name, and bindExpr defers validation to the
// caller. All other bind names refer to identifiers.
struct Bindings {
private:
    friend struct Statements;
    struct Capture { Node pattern, value; };
    std::vector<Capture> captures;
    EidosSymbolTable *symbols;
public:
    explicit Bindings(EidosSymbolTable *table=nullptr) : symbols(table) {}

    Node find(const char *key) const {
        for (auto &c:captures)
            if (c.pattern->token_->token_string_==key) return c.value;
        return nullptr;
    }
    Node at(const char *key) const {
        if (auto node=find(key)) return node;
        throw std::logic_error(std::string("Missing Eidos pattern binding ") + key);
    }
    const std::string &text(const char *key) const { return at(key)->token_->token_string_; }
    EidosGlobalStringID id(const char *key) const { return at(key)->cached_stringID_; }

    // Alternatives must start with the same bindings, even after a
    // partial match inside a nested expression.
    bool match(Node pattern, Node expr) {
        size_t saved=captures.size();
        if (matchNode(pattern,expr)) return true;
        captures.resize(saved);
        return false;
    }
private:
    bool matchNode(Node pattern, Node expr) {
        Token token = pattern->token_->token_type_;
        const auto &name = pattern->token_->token_string_;
        if (token==Token::kTokenIdentifier && name.compare(0,4,"bind")==0) {
            // String and numeric literals do not have a symbol ID. A
            // repeated placeholder must still denote the same value.
            Token type = expr->token_->token_type_;
            if (name.compare(0,10,"bindString")==0) {
                if (type!=Token::kTokenString) return false;
            } else if (name.compare(0,10,"bindScalar")==0) {
                if (type!=Token::kTokenNumber && type!=Token::kTokenIdentifier) return false;
            } else if (name.compare(0,8,"bindExpr")!=0 && type!=Token::kTokenIdentifier) return false;
            if (auto prior=find(name.c_str())) {
                if (prior->token_->token_type_!=type) return false;
                if (type==Token::kTokenIdentifier) return prior->cached_stringID_==expr->cached_stringID_;
                if (type==Token::kTokenString || type==Token::kTokenNumber)
                    return prior->token_->token_string_==expr->token_->token_string_;
                return prior==expr;
            }
            if (name.compare(0,7,"bindVar")==0) {
                auto id=expr->cached_stringID_;
                if (!symbols || id==gID_individual || id==gID_subpop || id==gID_self ||
                    symbols->SymbolDefinedAnywhere(id)) return false;
                for (auto &c:captures)
                    if (c.pattern->token_->token_string_.compare(0,7,"bindVar")==0 && c.value->cached_stringID_==id)
                        return false;
            }
            captures.push_back({pattern,expr});
            return true;
        }
        if (token!=expr->token_->token_type_ ||
            pattern->children_.size()!=expr->children_.size()) return false;
        if ((token==Token::kTokenIdentifier || token==Token::kTokenNumber || token==Token::kTokenString)
            && name!=expr->token_->token_string_) return false;
        for (size_t i=0;i<pattern->children_.size();++i)
            if (!matchNode(pattern->children_[i],expr->children_[i])) return false;
        return true;
    }
};

// Match consecutive operations without assigning absolute statement
// numbers. take() consumes a group only on a complete match. Check
// the return value for required groups and call done() before accepting.
struct Statements {
    Node block;
    Bindings &bindings;
    size_t next = 0;
    Statements(Node body, Bindings &names) : block(body), bindings(names) {}

    bool done() const { return next == block->children_.size(); }
    bool take(const Pattern &group) {
        if (next + group.size() > block->children_.size()) return false;
        size_t saved=bindings.captures.size();
        for (size_t i=0; i<group.size(); ++i) {
            if (!bindings.matchNode(group[i],block->children_[next+i])) {
                bindings.captures.resize(saved);
                return false;
            }
        }
        next += group.size();
        return true;
    }
};
}
}
