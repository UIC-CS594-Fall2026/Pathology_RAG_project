import numpy as np

from pathrag.data import image_path
from pathrag.embed import Embedder
from pathrag.index import VectorIndex
from pathrag.utils import load_config, load_json


def rrf(ranked_lists, k=60, weights=None):
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores = {}
    for lst, w in zip(ranked_lists, weights):
        for rank, item in enumerate(lst, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def collapse_to_images(text_hits, k):
    out, seen = [], set()
    for h in text_hits:
        for img_id in h["image_ids"]:
            if img_id in seen:
                continue
            seen.add(img_id)
            out.append({"image_id": img_id, "score": h["score"], "matched_text": h["text"]})
            if len(out) == k:
                break
        if len(out) == k:
            break
    for i, h in enumerate(out, start=1):
        h["rank"] = i
    return out


class Retriever:
    def __init__(self, model="plip", index_type="flat", cfg=None, embedder=None):
        self.cfg = cfg or load_config()
        self.model = model
        art = self.cfg["paths"]["artifacts"] / model
        self.processed = self.cfg["paths"]["processed"]
        ef = self.cfg["index"]["hnsw_ef_search"]
        self.image_index = VectorIndex.load(art / f"image_{index_type}", ef_search=ef)
        self.text_index = VectorIndex.load(art / f"text_{index_type}", ef_search=ef)
        self.records = {r["image_id"]: r for r in load_json(self.processed / "kb_records.json")}
        self._embedder = embedder
        self.rrf_k = self.cfg["retrieval"]["rrf_k"]

    @property
    def embedder(self):
        if self._embedder is None:
            e = self.cfg["embedding"]
            self._embedder = Embedder(self.model, e["device"], e["batch_size"])
        return self._embedder

    def _image_vec(self, img):
        if isinstance(img, np.ndarray):  # already an embedding
            return img
        return self.embedder.embed_images([img])[0]

    def _text_vec(self, text):
        if isinstance(text, np.ndarray):
            return text
        return self.embedder.embed_texts([text])[0]

    def _attach(self, hits):
        for h in hits:
            h["record"] = self.records.get(h["image_id"])
            h["path"] = str(image_path(self.processed, h["image_id"]))
        return hits

    def search_by_image(self, img, k=5):
        return self._attach(self.image_index.search(self._image_vec(img), k)[0])

    def search_by_text(self, query, k=5):
        return self.text_index.search(self._text_vec(query), k)[0]

    def text_to_images(self, query, k=5, depth=None):
        depth = depth or max(50, 10 * k)  # several text items per image
        hits = self.text_index.search(self._text_vec(query), depth)[0]
        return self._attach(collapse_to_images(hits, k))

    def image_to_text_images(self, img, k=5, depth=None):
        depth = depth or max(50, 10 * k)
        hits = self.text_index.search(self._image_vec(img), depth)[0]
        return self._attach(collapse_to_images(hits, k))

    def hybrid(self, img=None, question=None, k=5, depth=50, use_cross_modal=False, weights=None):
        lists = []
        if img is not None:
            lists.append([h["image_id"] for h in self.image_index.search(self._image_vec(img), depth)[0]])
        if question:
            lists.append([h["image_id"] for h in self.text_to_images(question, depth)])
        if img is not None and use_cross_modal:
            lists.append([h["image_id"] for h in self.image_to_text_images(img, depth)])
        if not lists:
            raise ValueError("need an image or a question")
        fused = rrf(lists, k=self.rrf_k, weights=weights)[:k]
        hits = [{"image_id": i, "score": s, "rank": r}
                for r, (i, s) in enumerate(fused, start=1)]
        return self._attach(hits)
