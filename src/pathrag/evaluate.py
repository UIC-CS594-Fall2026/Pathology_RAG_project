import math
from collections import Counter

import numpy as np

from pathrag.data import normalize_answer


def precision_at_k(retrieved, relevant, k):
    return sum(1 for r in retrieved[:k] if r in relevant) / k


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / len(relevant)


def hit_at_k(retrieved, relevant, k):
    return float(any(r in relevant for r in retrieved[:k]))


def reciprocal_rank(retrieved, relevant):
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(retrieved[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def retrieval_metrics(all_retrieved, all_relevant, ks=(1, 5, 10)):
    rows = [(ret, rel) for ret, rel in zip(all_retrieved, all_relevant) if rel]
    out = {"n_queries": len(rows), "n_skipped_no_relevant": len(all_retrieved) - len(rows)}
    if not rows:
        return out
    for k in ks:
        out[f"P@{k}"] = float(np.mean([precision_at_k(a, b, k) for a, b in rows]))
        out[f"R@{k}"] = float(np.mean([recall_at_k(a, b, k) for a, b in rows]))
        out[f"Hit@{k}"] = float(np.mean([hit_at_k(a, b, k) for a, b in rows]))
        out[f"nDCG@{k}"] = float(np.mean([ndcg_at_k(a, b, k) for a, b in rows]))
    out["MRR"] = float(np.mean([reciprocal_rank(a, b) for a, b in rows]))
    return out



def open_answers(record):
    return {normalize_answer(q["answer"]) for q in record["qa_pairs"]} - {"yes", "no"}


class RelevanceProxy:
    def __init__(self, kb_records, generic_frac=0.02):
        self.kb_ids = [r["image_id"] for r in kb_records]
        answers = {r["image_id"]: open_answers(r) for r in kb_records}
        counts = Counter(a for s in answers.values() for a in s)
        n = len(kb_records)
        self.generic = {a for a, c in counts.items() if c / n > generic_frac}
        # inverted index: answer to set of KB image ids
        self.inv = {}
        for img_id, s in answers.items():
            for a in s:
                self.inv.setdefault(a, set()).add(img_id)

    def _lookup(self, answers):
        out = set()
        for a in answers:
            out |= self.inv.get(a, set())
        return out

    def loose(self, query_record):
        return self._lookup(open_answers(query_record))

    def strict(self, query_record):
        return self._lookup(open_answers(query_record) - self.generic)

    def answer_relevant(self, answer):
        return set(self.inv.get(normalize_answer(answer), set()))


_ARTICLES = {"a", "an", "the"}


def answer_tokens(text):
    return [t for t in normalize_answer(text).split() if t not in _ARTICLES]


def exact_match(pred, gold):
    return float(answer_tokens(pred) == answer_tokens(gold))


def token_f1(pred, gold):
    p, g = answer_tokens(pred), answer_tokens(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def to_yes_no(pred):
    t = normalize_answer(pred)
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no") and not t.startswith(("none", "normal", "nodul", "node")):
        return "no"
    return "other"


def closed_metrics(preds, golds):
    p = [to_yes_no(x) for x in preds]
    g = [normalize_answer(x) for x in golds]
    n = len(g)
    acc = sum(a == b for a, b in zip(p, g)) / n if n else 0.0

    def f1_for(label):
        tp = sum(a == label and b == label for a, b in zip(p, g))
        fp = sum(a == label and b != label for a, b in zip(p, g))
        fn = sum(a != label and b == label for a, b in zip(p, g))
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    return {"n": n, "accuracy": acc, "f1_yes": f1_for("yes"),
            "macro_f1": (f1_for("yes") + f1_for("no")) / 2,
            "abstain_or_other": sum(x == "other" for x in p) / n if n else 0.0}


def open_metrics(preds, golds):
    n = len(golds)
    return {"n": n,
            "exact_match": float(np.mean([exact_match(a, b) for a, b in zip(preds, golds)])) if n else 0.0,
            "token_f1": float(np.mean([token_f1(a, b) for a, b in zip(preds, golds)])) if n else 0.0}


def bleu_rouge(preds, golds):
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from rouge_score import rouge_scorer

    smooth = SmoothingFunction().method1
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    b1, b4, rl = [], [], []
    for p, g in zip(preds, golds):
        pt, gt = answer_tokens(p), answer_tokens(g)
        if not pt or not gt:
            b1.append(0.0)
            b4.append(0.0)
        else:
            b1.append(sentence_bleu([gt], pt, weights=(1, 0, 0, 0), smoothing_function=smooth))
            b4.append(sentence_bleu([gt], pt, weights=(0.25,) * 4, smoothing_function=smooth))
        rl.append(scorer.score(normalize_answer(g), normalize_answer(p))["rougeL"].fmeasure)
    return {"bleu1": float(np.mean(b1)), "bleu4": float(np.mean(b4)), "rougeL": float(np.mean(rl))}


def bertscore_f1(preds, golds, device=None):
    try:
        from bert_score import score
    except ImportError:
        return None
    preds = [p if p.strip() else "none" for p in preds]
    _, _, f = score(preds, golds, lang="en", rescale_with_baseline=True,
                    device=device, verbose=False, batch_size=64)
    return float(f.mean())


def bootstrap_ci(values, n_boot=1000, seed=42):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def latency_stats(seconds):
    ms = np.asarray(seconds) * 1000
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean())}
