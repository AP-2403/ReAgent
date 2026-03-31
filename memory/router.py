import os
import json
import numpy as np
from config import FAISS_INDEX_DIR, TOP_K_CHUNKS, EMBEDDING_MODEL

_MODEL_CACHE = None

class MemoryRouter:
    def __init__(self, index_dir: str = FAISS_INDEX_DIR):
        self.index_dir = index_dir
        self.id_map: list[str] = []
        self.index = None
        os.makedirs(index_dir, exist_ok=True)

    def _get_model(self):
        global _MODEL_CACHE
        if _MODEL_CACHE is None:
            import warnings
            warnings.filterwarnings("ignore")
            from sentence_transformers import SentenceTransformer
            _MODEL_CACHE = SentenceTransformer(EMBEDDING_MODEL)
        return _MODEL_CACHE

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._get_model().encode(texts, normalize_embeddings=True).astype("float32")

    def _init_index(self, dim: int):
        import faiss
        self.index = faiss.IndexFlatIP(dim)

    def add(self, chunk_id: str, text: str) -> None:
        vec = self._embed([text])
        if self.index is None:
            self._init_index(vec.shape[1])
        self.index.add(vec)
        self.id_map.append(chunk_id)

    def add_batch(self, chunk_ids: list[str], texts: list[str]) -> None:
        if not texts:
            return
        vecs = self._embed(texts)
        if self.index is None:
            self._init_index(vecs.shape[1])
        self.index.add(vecs)
        self.id_map.extend(chunk_ids)

    def query(self, query_text: str, k: int = TOP_K_CHUNKS) -> list[str]:
        if self.index is None or not self.id_map:
            return []
        k = min(k, len(self.id_map))
        vec = self._embed([query_text])
        scores, indices = self.index.search(vec, k)
        return [
            self.id_map[idx] for idx, score in zip(indices[0], scores[0])
            if 0 <= idx < len(self.id_map)
        ]

    def save(self) -> None:
        import faiss
        if self.index is None:
            return
        faiss.write_index(self.index, os.path.join(self.index_dir, "router.index"))
        with open(os.path.join(self.index_dir, "id_map.json"), "w") as f:
            json.dump(self.id_map, f)

    def load(self) -> None:
        import faiss
        index_path = os.path.join(self.index_dir, "router.index")
        map_path   = os.path.join(self.index_dir, "id_map.json")
        if os.path.exists(index_path) and os.path.exists(map_path):
            self.index = faiss.read_index(index_path)
            with open(map_path) as f:
                self.id_map = json.load(f)

    def clear(self) -> None:
        self.index  = None
        self.id_map = []

    def __len__(self) -> int:
        return len(self.id_map)
