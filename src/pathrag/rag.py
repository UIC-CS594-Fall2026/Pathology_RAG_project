

import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from pathrag.data import normalize_answer
from pathrag.llm import get_llm
from pathrag.retrieve import Retriever
from pathrag.utils import load_config

INSUFFICIENT = "insufficient evidence"
MAX_DESC_WORDS = 60     # descriptions can be 300+ words, cut them for the prompt
QA_PER_ITEM = 3         # QA pairs per context item that best match the question

SYSTEM_PROMPT = """You are a pathology assistant helping to describe pathology images for research and education (not for clinical use).
You can NOT see the query image. You are given numbered context items. Each item comes from a DIFFERENT image in a reference collection that looks similar to the query image, with that image's description and some of its question-answer pairs.
Rules:
1. Use ONLY the information in the context items. Do not use outside knowledge.
2. Cite the items you used with their numbers, like [1] or [2][4].
3. Items with higher similarity are more likely to show the same thing as the query image. If items disagree, prefer the ones that agree with each other.
4. If the context does not give enough support to answer, set the answer to "insufficient evidence".
5. For a yes/no question the answer must be exactly "yes" or "no". For other questions answer with a short phrase (1-5 words), in the same style as the answers in the context.
Reply with JSON only: {"answer": "<short answer>", "description": "<1-3 sentences on what the query image most likely shows, with citations>", "citations": [<item numbers>]}"""

SYSTEM_PROMPT_BALANCED = """You are a pathology assistant helping to describe pathology images for research and education (not for clinical use).
You can NOT see the query image. You are given numbered context items. Each item comes from a DIFFERENT image in a reference collection that looks similar to the query image, with that image's description and some of its question-answer pairs.
Rules:
1. Base your answer on the context items. The question itself may also describe the query image, you can use that too. Do not add other outside facts.
2. Cite the items you used with their numbers, like [1] or [2][4].
3. Items with higher similarity are more likely to show the same thing as the query image. If items disagree, go with what most of the similar items say.
4. Always give your best short answer. Only answer "insufficient evidence" if none of the context items is related to the question at all.
5. For a yes/no question the answer must be exactly "yes" or "no". For other questions answer with a short phrase (1-5 words), in the same style as the answers in the context.
Reply with JSON only: {"answer": "<short answer>", "description": "<1-3 sentences on what the query image most likely shows, with citations>", "citations": [<item numbers>]}"""

PROMPTS = {"strict": SYSTEM_PROMPT, "balanced": SYSTEM_PROMPT_BALANCED}

NO_RAG_SYSTEM ="""You are a pathology assistant. You can NOT see the image; you only get the question.
Answer from your general knowledge. For a yes/no question the answer must be exactly "yes" or "no". For other questions answer with a short phrase (1-5 words).
Reply with JSON only: {"answer": "<short answer>", "description": "<one sentence>", "citations": []}"""


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def question_overlap(q1, q2):
    a, b = tokens(q1), tokens(q2)
    return len(a & b) / len(a | b) if a | b else 0.0


def is_yes_no_question(question):
    q = question.strip().lower()
    return bool(re.match(r"^(is|are|does|do|did|was|were|can|could|has|have|will|should)\b", q))


def is_blank_image(img, min_std=4.0):
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        return False  # e.g. already an embedding, can't check pixels
    gray = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
    return float(gray.std()) < min_std


def shorten(text, n_words=MAX_DESC_WORDS):
    words = text.split()
    return text if len(words) <= n_words else " ".join(words[:n_words]) + " ..."


def best_qa_pairs(record, question, n=QA_PER_ITEM):
    pairs = record["qa_pairs"]
    if not question:
        return []
    ranked = sorted(pairs, key=lambda qa: -question_overlap(question, qa["question"]))
    out, seen = [], set()
    for qa in ranked:
        key = (qa["question"].lower(), qa["answer"].lower())
        if key not in seen:
            seen.add(key)
            out.append(qa)
        if len(out) == n:
            break
    return out


def build_context(hits, question=None):
    blocks = []
    for n, h in enumerate(hits, start=1):
        rec = h["record"]
        lines = [f"[{n}] (similarity {h['image_score']:.3f})"]
        lines.append(f"Description: {shorten(rec['description']) or '(none)'}")
        qas = best_qa_pairs(rec, question)
        if qas:
            lines.append("QA pairs from this image:")
            lines += [f"- Q: {qa['question']} A: {qa['answer']}" for qa in qas]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_user_prompt(context, question=None):
    if question:
        task = f"Question about the query image: {question}"
        if is_yes_no_question(question):
            task += "\n(This is a yes/no question.)"
    else:
        task = ("No question was asked. Describe what the query image most likely shows "
                "(organ/system, main finding). Put the main finding as a short phrase in \"answer\".")
    return f"Context items:\n\n{context}\n\n{task}"


def parse_output(raw, k):
    answer, description, cites = "", "", []
    try:
        obj = json.loads(raw)
        answer = str(obj.get("answer", "")).strip()
        description = str(obj.get("description", "")).strip()
        c = obj.get("citations", [])
        cites = [int(x) for x in c if str(x).strip().isdigit()] if isinstance(c, list) else []
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        m = re.search(r'"answer"\s*:\s*"([^"]*)"', raw)
        answer = m.group(1) if m else raw.strip()[:100]
        description = raw.strip()
    # also collect [n] citations written inside the text
    for m in re.finditer(r"\[(\d+)\]", description + " " + answer):
        cites.append(int(m.group(1)))
    cites = sorted({c for c in cites if 1 <= c <= k})
    answer = re.sub(r"\s*\[\d+\]", "", answer).strip().rstrip(".")
    return answer, description, cites



class RAGPipeline:
    def __init__(self, cfg=None, model="plip", llm=None, retriever=None, prompt_style=None):
        self.cfg = cfg or load_config()
        style = prompt_style or self.cfg["llm"].get("prompt_style", "strict")
        self.system_prompt = PROMPTS[style]
        self.prompt_style = style
        self.retriever = retriever or Retriever(model, "flat", self.cfg)
        self.llm = llm or get_llm(self.cfg)
        self.min_score = self.cfg["llm"]["min_score"]
        self.q_weight = self.cfg["retrieval"].get("question_weight", 0.25)
        self.rng = random.Random(self.cfg["seed"])

    def retrieve(self, img, question=None, k=5, mode="rag"):
        """Returns hits with 'record', 'image_score' (cosine to the query image)."""
        r = self.retriever
        qvec = r._image_vec(img)
        if mode == "random_rag":
            ids = self.rng.sample(list(r.records), k)
            hits = [{"image_id": i, "rank": n} for n, i in enumerate(ids, start=1)]
            hits = r._attach(hits)
        elif question:
            hits = r.hybrid(qvec, question, k=k, weights=[1.0, self.q_weight])
        else:
            hits = r.search_by_image(qvec, k=k)
        # always reporting the real image-image cosine so scores are comparable
        for h in hits:
            h["image_score"] = self._cosine(qvec, h["image_id"])
        return hits, qvec

    def _cosine(self, qvec, image_id):
        idx = self.retriever.image_index
        if not hasattr(self, "_row_of"):
            self._row_of = {m["image_id"]: i for i, m in enumerate(idx.meta)}
        vec = idx.index.reconstruct(self._row_of[image_id])
        return float(vec @ qvec)

    def describe(self, img, question=None, k=5, mode="rag"):
        question = question.strip() if question else None
        if mode == "no_rag":
            if not question:
                raise ValueError("no_rag mode needs a question")
            user = f"Question about a pathology image: {question}"
            raw = self.llm.chat(NO_RAG_SYSTEM, user)
            answer, description, _ = parse_output(raw, 0)
            return self._result(answer, description, [], [], NO_RAG_SYSTEM + "\n\n" + user,
                                raw, mode, question)

        hits, _ = self.retrieve(img, question, k, mode)
        top = max((h["image_score"] for h in hits), default=0.0)
        context = build_context(hits, question)
        user = build_user_prompt(context, question)
        prompt = self.system_prompt + "\n\n" + user

        if mode == "rag" and is_blank_image(img):
            return self._result(INSUFFICIENT, "Insufficient evidence: the image is blank / a single flat colour.",
                                [], hits, prompt, "", mode, question, guard="blank_image")
        if mode == "rag" and top < self.min_score:
            return self._result(INSUFFICIENT,
                                f"Insufficient evidence: the most similar reference image has "
                                f"similarity {top:.3f}, below the threshold {self.min_score:.3f}.",
                                [], hits, prompt, "", mode, question, guard="similarity")

        raw = self.llm.chat(self.system_prompt, user)
        answer, description, cites = parse_output(raw, len(hits))
        guard = "llm" if normalize_answer(answer) == INSUFFICIENT else None
        return self._result(answer, description, cites, hits, prompt, raw, mode, question, guard)

    def _result(self, answer, description, cites, hits, prompt, raw, mode, question, guard=None):
        items = [{
            "n": n,
            "image_id": h["image_id"],
            "image_score": round(h["image_score"], 4),
            "path": h.get("path"),
            "description": h["record"]["description"],
            "qa_pairs": h["record"]["qa_pairs"],
            "cited": n in cites,
        } for n, h in enumerate(hits, start=1)]
        return {
            "question": question,
            "answer": answer,
            "description": description,
            "citations": cites,
            "retrieved_items": items,
            "scores": [it["image_score"] for it in items],
            "prompt_used": prompt,
            "insufficient_evidence": guard is not None,
            "guard": guard,
            "raw_output": raw,
            "mode": mode,
        }

    def nn_copy(self, img, question, k=1):
        hits = self.retriever.search_by_image(self.retriever._image_vec(img), k=k)
        best, best_s = None, -1.0
        for h in hits:
            for qa in h["record"]["qa_pairs"]:
                s = question_overlap(question, qa["question"])
                if s > best_s:
                    best, best_s = (qa, h), s
        if best is None:
            return {"answer": INSUFFICIENT, "matched_question": None, "image_id": None}
        qa, h = best
        return {"answer": qa["answer"], "matched_question": qa["question"],
                "overlap": round(best_s, 3), "image_id": h["image_id"]}
