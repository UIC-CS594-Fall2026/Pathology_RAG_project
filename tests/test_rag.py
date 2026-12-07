import json

import numpy as np

from pathrag import rag as R
from pathrag.llm import EchoLLM, LLMCache


def _hit(n, score, desc, qa):
    return {"image_id": f"img{n}", "image_score": score, "path": None,
            "record": {"description": desc, "qa_pairs": qa}}


HITS = [
    _hit(1, 0.93, "Liver is present. Cirrhosis is present.",
         [{"question": "what is present?", "answer": "liver"},
          {"question": "is cirrhosis present?", "answer": "yes"},
          {"question": "is edema present?", "answer": "no"}]),
    _hit(2, 0.90, "Kidney is present.", [{"question": "what is present?", "answer": "kidney"}]),
]


def test_context_is_numbered_and_has_scores():
    ctx = R.build_context(HITS, "is cirrhosis present?")
    assert ctx.startswith("[1] (similarity 0.930)")
    assert "[2] (similarity 0.900)" in ctx
    first_qa = ctx.split("QA pairs from this image:\n")[1].splitlines()[0]
    assert first_qa == "- Q: is cirrhosis present? A: yes"


def test_long_descriptions_are_cut():
    long = " ".join(["word"] * 500)
    assert len(R.shorten(long).split()) == R.MAX_DESC_WORDS + 1  # + "..."


def test_prompt_marks_yes_no_questions():
    p = R.build_user_prompt("ctx", "is cirrhosis present?")
    assert "yes/no question" in p
    p = R.build_user_prompt("ctx", "what is present?")
    assert "yes/no" not in p
    p = R.build_user_prompt("ctx", None)
    assert "No question was asked" in p


def test_system_prompt_has_grounding_rules():
    s = R.SYSTEM_PROMPT.lower()
    assert "only the information in the context" in s
    assert "insufficient evidence" in s
    assert "cite" in s


def test_parse_output_json():
    raw = json.dumps({"answer": "Liver [1].", "description": "Liver tissue [1][2].", "citations": [1, 7]})
    answer, desc, cites = R.parse_output(raw, k=5)
    assert answer == "Liver"
    assert cites == [1, 2]  # 7 is out of range, [2] picked up from the text


def test_parse_output_broken_json():
    answer, _, cites = R.parse_output('{"answer": "yes", "citations": [1', k=3)
    assert answer == "yes"


def test_question_overlap():
    assert R.question_overlap("what is present?", "what is present?") == 1.0
    assert R.question_overlap("is edema present?", "what does this show?") == 0.0


def test_llm_cache(tmp_path):
    c = LLMCache(tmp_path / "c.jsonl")
    c.put("k1", "hello")
    assert LLMCache(tmp_path / "c.jsonl").get("k1") == "hello"


class FakeIndex:
    def __init__(self):
        self.meta = [{"image_id": "img1"}, {"image_id": "img2"}]
        self.vecs = np.eye(2, dtype=np.float32)

        class _I:
            def __init__(s, v):
                s.v = v

            def reconstruct(s, i):
                return s.v[i]
        self.index = _I(self.vecs)


class FakeRetriever:
    def __init__(self):
        self.records = {h["image_id"]: h["record"] for h in HITS}
        self.image_index = FakeIndex()

    def _image_vec(self, img):
        return np.array([0.6, 0.8], dtype=np.float32)

    def _attach(self, hits):
        for h in hits:
            h["record"] = self.records[h["image_id"]]
            h["path"] = None
        return hits

    def search_by_image(self, vec, k=5):
        return self._attach([{"image_id": "img2", "rank": 1}, {"image_id": "img1", "rank": 2}][:k])

    def hybrid(self, vec, question, k=5, weights=None):
        return self.search_by_image(vec, k)


def _cfg(min_score=0.5):
    return {"seed": 42, "llm": {"min_score": min_score}, "retrieval": {"question_weight": 0.25}}


def test_describe_returns_all_fields():
    llm = EchoLLM()
    p = R.RAGPipeline(_cfg(), llm=llm, retriever=FakeRetriever())
    out = p.describe(None, "is cirrhosis present?", k=2)
    for key in ("answer", "description", "retrieved_items", "scores", "prompt_used", "citations"):
        assert key in out
    assert out["answer"] == "yes"
    assert out["citations"] == [1]
    assert out["scores"] == [0.8, 0.6]  # cosine of query with img2, img1
    assert out["retrieved_items"][0]["cited"] is True
    assert len(llm.calls) == 1


def test_low_similarity_skips_llm():
    llm = EchoLLM()
    p = R.RAGPipeline(_cfg(min_score=0.95), llm=llm, retriever=FakeRetriever())
    out = p.describe(None, "what is present?", k=2)
    assert out["answer"] == R.INSUFFICIENT
    assert out["guard"] == "similarity"
    assert llm.calls == []


def test_llm_saying_insufficient_is_flagged():
    llm = EchoLLM(response=json.dumps({"answer": "Insufficient evidence", "citations": []}))
    p = R.RAGPipeline(_cfg(), llm=llm, retriever=FakeRetriever())
    out = p.describe(None, "what is present?", k=2)
    assert out["insufficient_evidence"] and out["guard"] == "llm"


def test_blank_image_check():
    from PIL import Image
    assert R.is_blank_image(Image.new("RGB", (64, 64), (230, 150, 200)))
    noisy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    assert not R.is_blank_image(noisy)
    assert not R.is_blank_image(np.zeros(512))  # embeddings are not checked


def test_blank_image_skips_llm():
    from PIL import Image
    llm = EchoLLM()
    p = R.RAGPipeline(_cfg(), llm=llm, retriever=FakeRetriever())
    out = p.describe(Image.new("RGB", (64, 64), "white"), "what is present?", k=2)
    assert out["guard"] == "blank_image" and llm.calls == []


def test_nn_copy_uses_most_similar_question():
    p = R.RAGPipeline(_cfg(), llm=EchoLLM(), retriever=FakeRetriever())
    out = p.nn_copy(None, "what is present?", k=1)
    assert out["answer"] == "kidney" and out["image_id"] == "img2"
