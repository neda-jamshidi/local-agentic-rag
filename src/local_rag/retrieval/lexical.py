from __future__ import annotations

import re
from pathlib import Path

from local_rag.core.artifacts import read_json, write_json
from local_rag.core.observability import event, observed


TOKENIZER_ID = "unicode-technical-identifiers-v1"
# Generic function words only: no demonstration-specific vocabulary or answer rules.
STOPWORDS = frozenset("a ad al alla alle allo ai agli anche che chi con da dal dalla dalle dei del della delle di e ed gli i il in la le lo ne nei nel nella nelle o per se si su sul sulla tra un una uno the a an and or to of for in on is are be with from by at this that what which how do does it as".split())


def tokenize(text: str) -> list[str]:
    # Preserve full hyphenated technical identifiers and numeric unit strings.
    tokens = re.findall(r"[^\W_]+(?:[-./][^\W_]+)*", text.casefold(), flags=re.UNICODE)
    return [t for t in tokens if t not in STOPWORDS]


@observed("index.bm25_build")
def build_bm25(path: Path, generation_id: str, chunks: list[dict]):
    payload = {"schema_version": 1, "generation_id": generation_id,
               "tokenizer_id": TOKENIZER_ID,
               "chunk_ids": [c["chunk_id"] for c in chunks],
               "tokens": [tokenize(c["embedding_text"]) for c in chunks]}
    if not payload["chunk_ids"] or any(not t for t in payload["tokens"]):
        raise ValueError("Cannot index empty chunks")
    write_json(path, payload, immutable=True)
    event("index.bm25_written", generation_id=generation_id, chunk_count=len(chunks))


class LexicalIndex:
    def __init__(self, path: Path, generation_id: str, chunk_ids: list[str]):
        from rank_bm25 import BM25Okapi
        self.data = read_json(path)
        if (self.data["generation_id"] != generation_id or self.data["tokenizer_id"] != TOKENIZER_ID
                or self.data["chunk_ids"] != chunk_ids):
            raise ValueError("Lexical index does not match the pinned corpus generation")
        self.ids = chunk_ids
        self.tokens = self.data["tokens"]
        self.index = BM25Okapi(self.tokens)

    @observed("index.bm25_search")
    def search(self, question: str, *, eligible_ids: set[str], top_k=8) -> list[tuple[str, float]]:
        query = tokenize(question)
        if not query:
            return []
        scores = self.index.get_scores(query)
        query_tokens = set(query)
        # Exclude zero-overlap records rather than returning arbitrary zero-score matches.
        matched = [(identifier, float(score)) for identifier, score, tokens in zip(self.ids, scores, self.tokens)
                   if identifier in eligible_ids and query_tokens.intersection(tokens)]
        return sorted(matched, key=lambda pair: (-pair[1], pair[0]))[:top_k]
