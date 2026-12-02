"""Conservative query formatting cleanup for retrieval, never safety input.

Cache keys still describe the exact text encoded by BGE. Cleanup happens before
query expansion so an edge quote does not become internal to appended terms.
Internal quotations, numeric inch marks, apostrophes and identifiers are kept.
"""
from __future__ import annotations


NORMALIZATION_RULE = "boundary_double_quotes_and_outer_whitespace_v1"
_PAIRS = {'"': '"', '“': '”', '«': '»'}
_QUOTES = frozenset('"“”«»')


def normalize_query(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty text")
    text = question.strip()
    if all(char.isspace() or char in _QUOTES for char in text):
        raise ValueError("Question must contain text beyond quote wrappers")
    if (len(text) >= 2 and _PAIRS.get(text[0]) == text[-1]
            and not any(char in _QUOTES for char in text[1:-1])):
        text = text[1:-1].strip()
    elif text[0] in _QUOTES and not any(char in _QUOTES for char in text[1:]):
        text = text[1:].strip()
    elif text[-1] in _QUOTES and not any(char in _QUOTES for char in text[:-1]):
        preceding = text[:-1].rstrip()
        # A bare numeric suffix may denote inches, including 2.5" or ½”.
        if preceding and not preceding[-1].isnumeric():
            text = preceding
    if not text:
        raise ValueError("Question must be nonempty after formatting normalization")
    return text
