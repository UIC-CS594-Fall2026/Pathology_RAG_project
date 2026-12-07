import math

import pytest

from pathrag import evaluate as E
from pathrag.retrieve import collapse_to_images, rrf


def test_rrf_prefers_items_high_in_both_lists():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    ids = [i for i, _ in fused]
    assert set(ids[:2]) == {"a", "b"}
    assert ids[-1] in ("c", "d")
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_weights():
    fused = rrf([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"


def test_collapse_to_images():
    hits = [{"image_ids": ["x"], "score": 0.9, "text": "t1"},
            {"image_ids": ["x", "z"], "score": 0.8, "text": "t2"},
            {"image_ids": ["y"], "score": 0.7, "text": "t3"}]
    out = collapse_to_images(hits, k=5)
    assert [h["image_id"] for h in out] == ["x", "z", "y"]
    assert out[0]["matched_text"] == "t1"
    assert out[1]["matched_text"] == "t2"
    assert [h["rank"] for h in out] == [1, 2, 3]
    assert len(collapse_to_images(hits, k=2)) == 2


def test_merge_duplicate_texts():
    from pathrag.data import merge_duplicate_texts
    items = [{"image_id": "a", "type": "qa", "text": "Oral is present."},
             {"image_id": "b", "type": "qa", "text": "Oral is present."},
             {"image_id": "b", "type": "qa", "text": "Liver is present."}]
    merged = merge_duplicate_texts(items)
    assert len(merged) == 2
    assert merged[0]["image_ids"] == ["a", "b"]
    assert "image_id" not in merged[0]


def test_metrics_simple_case():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d", "z"}
    assert E.precision_at_k(retrieved, relevant, 2) == 0.5
    assert E.recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)
    assert E.hit_at_k(retrieved, relevant, 1) == 0.0
    assert E.hit_at_k(retrieved, relevant, 2) == 1.0
    assert E.reciprocal_rank(retrieved, relevant) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # 3 relevant items in total
    assert E.ndcg_at_k(retrieved, relevant, 4) == pytest.approx(dcg / idcg)


def test_perfect_ranking_gets_ndcg_1():
    assert E.ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)


def test_retrieval_metrics_skips_queries_without_relevant():
    m = E.retrieval_metrics([["a"], ["b"]], [{"a"}, set()], ks=(1,))
    assert m["n_queries"] == 1 and m["n_skipped_no_relevant"] == 1
    assert m["Hit@1"] == 1.0


def test_answer_metrics():
    assert E.exact_match("The Liver.", "liver") == 1.0
    assert E.token_f1("fat necrosis", "foci of fat necrosis") == pytest.approx(2 * 1 * 0.5 / 1.5)
    assert E.token_f1("kidney", "liver") == 0.0
    assert E.to_yes_no("Yes, it is") == "yes"
    assert E.to_yes_no("normal") == "other"
    m = E.closed_metrics(["yes", "no", "insufficient evidence", "yes"], ["yes", "yes", "no", "yes"])
    assert m["accuracy"] == 0.5
    assert m["abstain_or_other"] == 0.25
    assert m["f1_yes"] == pytest.approx(2 * 2 / (2 * 2 + 0 + 1))


def _rec(img_id, answers):
    return {"image_id": img_id, "qa_pairs": [{"question": "q", "answer": a} for a in answers]}


def test_relevance_proxy():
    kb = [_rec("k1", ["oral", "sialolith"]), _rec("k2", ["oral", "cyst"]),
          _rec("k3", ["oral", "yes"]), _rec("k4", ["heart"])]
    proxy = E.RelevanceProxy(kb, generic_frac=0.5)
    q = _rec("q", ["oral", "sialolith", "no"])
    assert proxy.loose(q) == {"k1", "k2", "k3"}
    assert proxy.strict(q) == {"k1"}
    assert proxy.answer_relevant("Heart") == {"k4"}
