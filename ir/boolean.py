"""Boolean query engine with AND, OR, NOT and parentheses.

Grammar (NOT binds tighter than AND, AND tighter than OR)::

    expr    := term (OR term)*
    term    := factor (AND factor)*
    factor  := NOT factor | '(' expr ')' | WORD
"""

from __future__ import annotations

import re

from .index import InvertedIndex

_LEXER = re.compile(r"\(|\)|[^\s()]+")


class BooleanQueryError(ValueError):
    """Raised when a Boolean query cannot be parsed."""


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise BooleanQueryError("unexpected end of query")
        self.position += 1
        return token

    def parse(self):
        if not self.tokens:
            raise BooleanQueryError("empty query")
        node = self.parse_or()
        if self.peek() is not None:
            raise BooleanQueryError(f"unexpected token {self.peek()!r}")
        return node

    def parse_or(self):
        node = self.parse_and()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_not()
        while self.peek() == "AND":
            self.take()
            node = ("and", node, self.parse_not())
        return node

    def parse_not(self):
        if self.peek() == "NOT":
            self.take()
            return ("not", self.parse_not())
        return self.parse_primary()

    def parse_primary(self):
        token = self.peek()
        if token == "(":
            self.take()
            node = self.parse_or()
            if self.peek() != ")":
                raise BooleanQueryError("missing closing parenthesis")
            self.take()
            return node
        if token is None or token in {"AND", "OR", "NOT", ")"}:
            raise BooleanQueryError(f"unexpected token {token!r}")
        self.take()
        return ("term", token)


class BooleanEngine:
    """Evaluate Boolean queries against an :class:`InvertedIndex`."""

    def __init__(self, index: InvertedIndex) -> None:
        self.index = index
        self._all_docs = set(range(index.num_docs))

    def search(self, query: str) -> list[str]:
        """Return the ids of documents matching ``query``, in index order."""
        tree = _Parser(_LEXER.findall(query)).parse()
        matches = self._evaluate(tree)
        return [self.index.doc_id(i) for i in sorted(matches)]

    def _evaluate(self, node) -> set[int]:
        kind = node[0]
        if kind == "term":
            terms = self.index.analyze(node[1])
            if not terms:
                # A pure stop-word or punctuation token matches nothing.
                return set()
            return self.index.docs_for_term(terms[0])
        if kind == "and":
            return self._evaluate(node[1]) & self._evaluate(node[2])
        if kind == "or":
            return self._evaluate(node[1]) | self._evaluate(node[2])
        if kind == "not":
            return self._all_docs - self._evaluate(node[1])
        raise BooleanQueryError(f"unknown node {kind!r}")
