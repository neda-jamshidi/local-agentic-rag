"""Bounded glossary hints for retrieval, never replacements for a user's question.

Only unambiguous one-edit ordinary words are eligible. Codes, numbers, acronyms,
short words and condition/negation words are excluded. The temporary lookup text
is used to recognize reviewed glossary phrases, not for evidence or safety checks.
"""
from __future__ import annotations

import re


_TOKEN = re.compile(r"[^\W_]+(?:[-./][^\W_]+)*", re.UNICODE)
_CONDITIONS = {"non", "not", "no", "mai", "never", "senza", "without", "con", "with",
               "prima", "before", "dopo", "after", "sempre", "always", "solo", "only",
               "anche", "unless", "until", "finché", "tranne", "eccetto", "except"}


def _one_edit(left: str, right: str) -> bool:
    """One insertion, deletion, substitution or adjacent transposition."""
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        positions = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
        if len(positions) == 1:
            return True
        return (len(positions) == 2 and positions[1] == positions[0] + 1
                and left[positions[0]] == right[positions[1]]
                and left[positions[1]] == right[positions[0]])
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    for index, char in enumerate(shorter):
        if char != longer[index]:
            return shorter[index:] == longer[index + 1:]
    return True


def spelling_hints(question: str, glossary: list[dict], *, max_suggestions=3) -> tuple[str, list[dict]]:
    tokens = [match.group() for entry in glossary for lang in ("it", "en")
              for term in entry[lang] for match in _TOKEN.finditer(term)]
    vocabulary = {token.casefold() for token in tokens}
    acronyms = {token.casefold() for token in tokens if token.isupper()}
    candidates = sorted(word for word in vocabulary
                        if word.isalpha() and len(word) >= 5
                        and word not in _CONDITIONS and word not in acronyms)
    suggestions = []
    for match in _TOKEN.finditer(question):
        original = match.group()
        word = original.casefold()
        if (not original.isalpha() or original.isupper() or len(word) < 5
                or word in vocabulary or word in _CONDITIONS):
            continue
        close = [candidate for candidate in candidates if _one_edit(word, candidate)]
        if len(close) == 1:
            suggestions.append({"original": original, "suggested": close[0],
                                "start": match.start(), "end": match.end()})
        if len(suggestions) >= max_suggestions:
            break
    lookup = question
    for suggestion in reversed(suggestions):
        lookup = lookup[:suggestion["start"]] + suggestion["suggested"] + lookup[suggestion["end"]:]
    return lookup, suggestions
