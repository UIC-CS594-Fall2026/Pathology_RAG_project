from pathlib import Path

import faiss
import numpy as np

from pathrag.utils import load_json, save_json


class VectorIndex:
    def __init__(self, dim, index_type="flat", hnsw_m=32, ef_search=64, ef_construction=200):
        self.dim = dim
        self.index_type = index_type
        if index_type == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = ef_construction
            self.index.hnsw.efSearch = ef_search
        else:
            raise ValueError(f"unknown index type: {index_type}")
        self.meta = []

    def __len__(self):
        return self.index.ntotal

    def add(self, vectors, meta):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        assert vectors.shape[1] == self.dim, f"expected dim {self.dim}, got {vectors.shape[1]}"
        assert len(vectors) == len(meta), "need one metadata entry per vector"
        self.index.add(vectors)
        self.meta.extend(meta)

    def search(self, queries, k=5):
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        k = min(k, len(self))
        scores, ids = self.index.search(np.ascontiguousarray(q), k)
        results = []
        for row_scores, row_ids in zip(scores, ids):
            hits = []
            for rank, (s, i) in enumerate(zip(row_scores, row_ids)):
                if i < 0:  
                    continue
                hit = dict(self.meta[i])
                hit["score"] = float(s)
                hit["rank"] = rank + 1
                hits.append(hit)
            results.append(hits)
        return results

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path) + ".faiss")
        save_json({"dim": self.dim, "index_type": self.index_type, "meta": self.meta},
                  str(path) + ".meta.json")

    @classmethod
    def load(cls, path, ef_search=None):
        path = Path(path)
        info = load_json(str(path) + ".meta.json")
        obj = cls.__new__(cls)
        obj.dim = info["dim"]
        obj.index_type = info["index_type"]
        obj.index = faiss.read_index(str(path) + ".faiss")
        if ef_search is not None and obj.index_type == "hnsw":
            obj.index.hnsw.efSearch = ef_search
        obj.meta = info["meta"]
        return obj

    @staticmethod
    def exists(path):
        return Path(str(path) + ".faiss").exists()
