"""Retrieve evidence from a pinned, fully built corpus generation."""
from __future__ import annotations

from pathlib import Path
import time

from local_rag.core.artifacts import file_sha256
from local_rag.core.observability import event, fingerprint, observed
from local_rag.retrieval.observability import sources
from local_rag.retrieval.lexical import LexicalIndex
from local_rag.retrieval.semantic import SemanticIndex
from local_rag.storage.registry import Registry


class RetrievalSnapshot:
    def __init__(self, registry: Registry, *, generation_id: str | None = None):
        active = registry.get_active_generation()
        generation = registry.get_generation(generation_id) if generation_id else active
        if generation is None or not generation["ready"]:
            raise ValueError("No complete corpus generation is available; ingest, index, and activate first")
        self.generation = generation
        self.generation_id = generation["generation_id"]
        self.historical = self.generation_id != (active or {}).get("generation_id")
        self.chunks = registry.get_chunks(self.generation_id)
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.documents = {version: registry.get_document(version) for version in generation["versions"].values()}
        self.lexical = None
        self.semantic = None

    def eligible(self, document_ids=None, scope=None) -> set[str]:
        requested = set(document_ids or [])
        if requested - set(self.generation["versions"]):
            raise ValueError("Unknown document family filter")
        def in_scope(chunk):
            values = {v.casefold() for v in chunk["scope"]}
            return scope is None or scope.casefold() in values or "site-wide" in values
        return {c["chunk_id"] for c in self.chunks
                if (not requested or c["document_id"] in requested) and in_scope(c)}

    def _results(self, pairs):
        results = []
        for rank, (identifier, score) in enumerate(pairs, start=1):
            chunk = self.by_id[identifier]
            source = self.documents[chunk["version_id"]]
            results.append({**chunk, "rank": rank, "score": score,
                            "generation_id": self.generation_id, "historical": self.historical,
                            "source_path": source["source_path"], "document_title": source["title"],
                            "effective_date": source.get("effective_date")})
        return results

    @observed("retrieval.branch")
    def retrieve(self, question: str, *, method: str, embedder=None, top_k=8, document_ids=None, scope=None) -> dict:
        if not question.strip() or not 1 <= top_k <= 100:
            raise ValueError("Provide a nonempty question and top_k from 1 to 100")
        eligible = self.eligible(document_ids, scope)
        start = time.perf_counter()
        ids = [c["chunk_id"] for c in self.chunks]
        if method == "lexical":
            if self.lexical is None:
                record = self.generation["indexes"]["bm25"]
                path = Path(record["artifact_path"])
                if file_sha256(path) != record["details"]["sha256"]:
                    raise ValueError("BM25 artifact checksum mismatch")
                self.lexical = LexicalIndex(path, self.generation_id, ids)
            pairs = self.lexical.search(question, eligible_ids=eligible, top_k=top_k)
        elif method == "semantic":
            if embedder is None:
                raise ValueError("Semantic retrieval requires the offline BGE embedder")
            if embedder.identity != self.generation["config"]["embedding_model"]:
                raise ValueError("Query embedding model differs from indexed model")
            if self.semantic is None:
                self.semantic = SemanticIndex(Path(self.generation["indexes"]["chroma"]["artifact_path"]), self.generation_id, ids)
            vector = embedder.encode([question])[0]
            pairs = self.semantic.search(vector, eligible_ids=eligible, top_k=top_k)
        else:
            raise ValueError("Select lexical or semantic retrieval; Phase 2 does not fuse rankings")
        results = self._results(pairs)
        event("retrieval.branch_results", level="DEBUG", method=method, query_fingerprint=fingerprint(question),
              generation_id=self.generation_id, historical=self.historical, eligible_chunks=len(eligible),
              top_k=top_k, duration_ms=(time.perf_counter()-start)*1000, results=sources(results))
        return {"question": question, "method": method, "generation_id": self.generation_id,
                "historical": self.historical, "top_k": top_k, "eligible_chunks": len(eligible),
                "query_expansion": None, "seconds": time.perf_counter() - start,
                "results": results}
