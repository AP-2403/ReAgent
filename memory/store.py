"""
memory/store.py - Day 5 COMPLETE
MSA Tier 2: ChromaDB full content KV store.
Holds full chunk text, source URL, doc_id, local_pos.
Two-tier retrieval: router finds IDs -> store fetches full content.
"""

import os
from state import MemoryChunk
from config import CHROMA_PERSIST_DIR, TOP_K_CHUNKS


class MemoryStore:
    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR):
        self.persist_dir = persist_dir
        self._collection = None
        self._doc_counters: dict[str, int] = {}
        os.makedirs(persist_dir, exist_ok=True)

    def _get_collection(self):
        if self._collection is None:
            import chromadb
            client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = client.get_or_create_collection(
                name="deepdossier",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add(self, chunk: MemoryChunk) -> None:
        doc_id = chunk["doc_id"]
        # MSA principle: reset position counter per new document
        if doc_id not in self._doc_counters:
            self._doc_counters[doc_id] = 0
        chunk["local_pos"] = self._doc_counters[doc_id]
        self._doc_counters[doc_id] += 1

        col = self._get_collection()
        col.upsert(
            ids=[chunk["chunk_id"]],
            documents=[chunk["text"]],
            metadatas=[{
                "doc_id":       chunk["doc_id"],
                "local_pos":    chunk["local_pos"],
                "source_url":   chunk["source_url"],
                "source_title": chunk["source_title"],
                "agent":        chunk["agent"],
            }],
        )

    def add_batch(self, chunks: list[MemoryChunk]) -> None:
        if not chunks:
            return
        for chunk in chunks:
            doc_id = chunk["doc_id"]
            if doc_id not in self._doc_counters:
                self._doc_counters[doc_id] = 0
            chunk["local_pos"] = self._doc_counters[doc_id]
            self._doc_counters[doc_id] += 1

        col = self._get_collection()
        col.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{
                "doc_id":       c["doc_id"],
                "local_pos":    c["local_pos"],
                "source_url":   c["source_url"],
                "source_title": c["source_title"],
                "agent":        c["agent"],
            } for c in chunks],
        )

    def fetch(self, chunk_ids: list[str]) -> list[MemoryChunk]:
        if not chunk_ids:
            return []
        col = self._get_collection()
        try:
            result = col.get(ids=chunk_ids, include=["documents", "metadatas"])
        except Exception:
            return []
        chunks = []
        for i, cid in enumerate(result["ids"]):
            meta = result["metadatas"][i]
            chunks.append(MemoryChunk(
                chunk_id=       cid,
                doc_id=         meta.get("doc_id", ""),
                local_pos=      meta.get("local_pos", 0),
                text=           result["documents"][i],
                source_url=     meta.get("source_url", ""),
                source_title=   meta.get("source_title", ""),
                agent=          meta.get("agent", ""),
                relevance_score=0.0,
            ))
        return chunks

    def retrieve(self, query_text: str, router, k: int = TOP_K_CHUNKS) -> list[MemoryChunk]:
        """
        Full MSA two-tier retrieval:
        1. Router (FAISS) finds top-k chunk IDs via fast cosine similarity
        2. Store (ChromaDB) fetches full content for those IDs
        """
        chunk_ids = router.query(query_text, k=k)
        return self.fetch(chunk_ids)

    def fetch_all(self) -> list[MemoryChunk]:
        col = self._get_collection()
        result = col.get(include=["documents", "metadatas"])
        chunks = []
        for i, cid in enumerate(result["ids"]):
            meta = result["metadatas"][i]
            chunks.append(MemoryChunk(
                chunk_id=       cid,
                doc_id=         meta.get("doc_id", ""),
                local_pos=      meta.get("local_pos", 0),
                text=           result["documents"][i],
                source_url=     meta.get("source_url", ""),
                source_title=   meta.get("source_title", ""),
                agent=          meta.get("agent", ""),
                relevance_score=0.0,
            ))
        return chunks

    def clear(self) -> None:
        try:
            import chromadb
            client = chromadb.PersistentClient(path=self.persist_dir)
            client.delete_collection("deepdossier")
        except Exception:
            pass
        self._collection   = None
        self._doc_counters = {}

    def __len__(self) -> int:
        try:
            return self._get_collection().count()
        except Exception:
            return 0
