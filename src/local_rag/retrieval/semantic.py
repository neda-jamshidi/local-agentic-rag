from __future__ import annotations

from pathlib import Path
import json

from local_rag.core.observability import event, observed


@observed("database.chroma_open")
def open_collection(path: Path, *, create=False, generation_id=None):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    if create:
        collection = client.create_collection(
            "evidence", embedding_function=None,
            metadata={"hnsw:space": "cosine", "generation_id": generation_id},
        )
    else:
        collection = client.get_collection("evidence", embedding_function=None)
    return client, collection


@observed("index.chroma_build")
def build_chroma(path: Path, generation_id: str, chunks: list[dict], vectors):
    client, collection = open_collection(path, create=True, generation_id=generation_id)
    for start in range(0, len(chunks), 32):
        batch = chunks[start:start+32]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=vectors[start:start+32].tolist(),
            documents=[c["embedding_text"] for c in batch],
            metadatas=[{"chunk_id": c["chunk_id"], "document_id": c["document_id"],
                        "version_id": c["version_id"], "revision": c["revision"],
                        "language": c["language"], "section": c.get("section") or "",
                        "generation_id": generation_id,
                        "filename": c["filename"], "authority": c["authority"],
                        **({"page_start": min(c["pages"]), "page_end": max(c["pages"])} if c["pages"] else
                           {"document_format": "docx", "locations_json": json.dumps(c["locations"], ensure_ascii=False)}),
                        "pages_json": json.dumps(c["pages"]),
                        "scope_json": json.dumps(c["scope"]),
                        "procedure_id": c.get("procedure_id") or "",
                        "table_ids_json": json.dumps(c.get("table_ids", [])),
                        "step_numbers_json": json.dumps(c.get("step_numbers", [])),
                        "references_json": json.dumps(c.get("references", []), ensure_ascii=False)} for c in batch],
        )
    ids = collection.get(include=[])["ids"]
    if set(ids) != {c["chunk_id"] for c in chunks}:
        raise ValueError("Persisted Chroma chunk set differs from registry")
    event("index.chroma_written", generation_id=generation_id, chunk_count=len(chunks), dimension=int(vectors.shape[1]))
    return {"count": collection.count(), "dimension": int(vectors.shape[1]), "distance": "cosine"}


class SemanticIndex:
    def __init__(self, path: Path, generation_id: str, chunk_ids: list[str]):
        self.client, self.collection = open_collection(path)
        if self.collection.metadata.get("generation_id") != generation_id:
            raise ValueError("Chroma generation mismatch")
        if set(self.collection.get(include=[])["ids"]) != set(chunk_ids):
            raise ValueError("Chroma chunk IDs differ from the pinned registry")

    @observed("index.cosine_search")
    def search(self, vector, *, eligible_ids: set[str], top_k=8) -> list[tuple[str, float]]:
        if not eligible_ids:
            return []
        result = self.collection.query(
            query_embeddings=[vector.tolist()], n_results=min(top_k, len(eligible_ids)),
            where={"chunk_id": {"$in": sorted(eligible_ids)}}, include=["distances"],
        )
        pairs = [(identifier, 1.0 - float(distance))
                 for identifier, distance in zip(result["ids"][0], result["distances"][0])]
        return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))
