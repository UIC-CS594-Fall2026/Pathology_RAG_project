import numpy as np
import pytest

from pathrag.embed import l2_normalize
from pathrag.index import VectorIndex


def _random_unit(n, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.normal(size=(n, dim)))


def test_l2_normalize():
    x = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(x[0], [0.6, 0.8])
    assert np.allclose(x[1], [0.0, 0.0])  # zero vector stays zero, no nan


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
def test_search_finds_itself(kind):
    vecs = _random_unit(200)
    idx = VectorIndex(16, kind)
    idx.add(vecs, [{"image_id": f"img{i}"} for i in range(200)])
    hits = idx.search(vecs[42], k=3)[0]
    assert hits[0]["image_id"] == "img42"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert hits[0]["rank"] == 1
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
def test_save_load_roundtrip(tmp_path, kind):
    vecs = _random_unit(50)
    meta = [{"image_id": f"img{i}", "text": f"t{i}"} for i in range(50)]
    idx = VectorIndex(16, kind)
    idx.add(vecs, meta)
    idx.save(tmp_path / "test_index")

    loaded = VectorIndex.load(tmp_path / "test_index")
    assert len(loaded) == 50
    assert loaded.meta == meta
    a = idx.search(vecs[:5], k=5)
    b = loaded.search(vecs[:5], k=5)
    assert [[h["image_id"] for h in r] for r in a] == [[h["image_id"] for h in r] for r in b]


def test_add_checks_shapes():
    idx = VectorIndex(16)
    with pytest.raises(AssertionError):
        idx.add(_random_unit(3, dim=8), [{}] * 3)
    with pytest.raises(AssertionError):
        idx.add(_random_unit(3), [{}] * 2)
