import json
import re

import pandas as pd

from pathrag.utils import ROOT, load_config

cfg = load_config()
RES = cfg["paths"]["results"]
README = ROOT / "README.md"


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


# tables
def t_index_build():
    d = json.load(open(RES / "index_build.json"))
    rows = []
    for model, m in d.items():
        for name in ("image_flat", "image_hnsw", "text_flat", "text_hnsw"):
            kind = name.split("_")[0]
            rows.append({"model": model, "index": name, "vectors": m[name]["n_vectors"],
                         "embed time (s)": m[f"{kind}_embed_seconds"],
                         "build time (s)": m[name]["build_seconds"], "file size (MB)": m[name]["faiss_file_mb"]})
    return md_table(pd.DataFrame(rows), "{:.3g}")


def t_retrieval_image():
    df = pd.read_csv(RES / "retrieval" / "image_level.csv")
    df = df[df.split == "test"]
    out = df[["model", "relevance", "mode", "n_queries", "P@5", "Hit@1", "Hit@5", "Hit@10", "nDCG@10", "MRR"]]
    return md_table(out.rename(columns={"n_queries": "n"}))


def t_retrieval_qa():
    df = pd.read_csv(RES / "retrieval" / "qa_level.csv")
    df = df[df.split == "test"]
    return md_table(df[["model", "mode", "n_queries", "Hit@1", "Hit@5", "Hit@10", "MRR"]].rename(
        columns={"n_queries": "n"}))


def t_question_weight():
    df = pd.read_csv(RES / "retrieval" / "val_question_weight.csv")
    return md_table(df)


def t_ann():
    df = pd.read_csv(RES / "retrieval" / "ann_tradeoff.csv")
    df = df[df.model == "plip"].copy()
    df["ef_search"] = df["ef_search"].map(lambda v: "-" if pd.isna(v) else str(int(v)))
    return md_table(df[["index", "type", "ef_search", "n_vectors", "recall@10", "p50_ms", "p95_ms"]], "{:.4f}")


def t_latency():
    ret = pd.read_csv(RES / "retrieval" / "e2e_latency.csv")
    rows = [{"stage": f"retrieval ({r.model}, embed + search, {r.device})", "p50 (ms)": r.p50_ms, "p95 (ms)": r.p95_ms}
            for r in ret.itertuples()]
    sysres = {s["system"]: s for s in json.load(open(RES / "eval" / "results.json"))["systems"]}
    for name in ("no_rag", "rag@1", "rag@5", "rag@10"):
        s = sysres[name]
        rows.append({"stage": f"end-to-end {name} (incl. LLM)", "p50 (ms)": s["latency_p50_ms"],
                     "p95 (ms)": s["latency_p95_ms"]})
    return md_table(pd.DataFrame(rows), "{:.1f}")


def t_threshold():
    rows = []
    for model in ("plip", "clip"):
        t = json.load(open(RES / "rag" / f"threshold_{model}.json"))
        rows.append({"model": model, "threshold": t["threshold"],
                     "val queries rejected": f"{t['val_rejected_frac']:.1%}",
                     "synthetic non-pathology images rejected": f"{t['ood_rejected_frac']:.0%}",
                     "not rejected": ", ".join(k for k, v in t["ood_rejected"].items() if not v)})
    return md_table(pd.DataFrame(rows), "{:.4f}")


def t_prompt():
    df = pd.read_csv(RES / "rag" / "prompt_comparison.csv")
    return md_table(df.drop(columns=["seconds"]))


def t_answer_main():
    d = json.load(open(RES / "eval" / "results.json"))
    rows = []
    for s in d["systems"]:
        rows.append({
            "system": s["system"],
            "yes/no acc [95% CI]": f"{s['closed_acc']:.3f} {ci(s['closed_acc_ci'])}",
            "yes/no macro-F1": s["closed_macro_f1"],
            "open EM [95% CI]": f"{s['open_em']:.3f} {ci(s['open_em_ci'])}",
            "open F1": s["open_f1"],
            "BLEU-1": s["open_bleu1"],
            "ROUGE-L": s["open_rougeL"],
            "BERTScore": s.get("open_bertscore"),
        })
    return md_table(pd.DataFrame(rows))


def t_grounding():
    d = json.load(open(RES / "eval" / "results.json"))
    rows = []
    for s in d["systems"]:
        if s.get("cites_at_least_one") is None:
            continue
        rows.append({"system": s["system"], "cites >= 1 item": s["cites_at_least_one"],
                     "abstain rate": s["abstain_rate"],
                     "open: gold answer in retrieved context": s["open_answer_in_context"],
                     "predicted 'yes' share (yes/no qs)": s["closed_pred_yes_frac"]})
    return md_table(pd.DataFrame(rows))


def t_errors():
    e = json.load(open(RES / "eval" / "error_analysis.json"))
    n = e["open_n"]
    rows = [{"bucket": b, "count": c, "share": f"{c / n:.1%}"} for b, c in e["open_buckets"].items()]
    return md_table(pd.DataFrame(rows))


def t_confusion():
    e = json.load(open(RES / "eval" / "error_analysis.json"))
    c = e["closed_confusion"]
    rows = []
    for g in ("yes", "no"):
        rows.append({"gold \\ predicted": g, **{p: c.get(f"gold={g}/pred={p}", 0) for p in ("yes", "no", "other")}})
    return md_table(pd.DataFrame(rows)) + (f"\n\nCompared with the no-retrieval LLM, rag@5 fixed "
                                           f"**{e['fixed_vs_no_rag']}** questions and broke **{e['broken_vs_no_rag']}**.")


def t_manual():
    p = RES / "eval" / "manual_review_summary.json"
    if not p.exists():
        return ("_Not done yet._ The review sheet (`results/eval/manual_review.csv`, 25 random rag@5 outputs) "
                "and rubric are generated; the scores still have to be filled in by hand, then "
                "`python scripts/manual_review.py --summarize` and rerun this script.")
    s = json.load(open(p))
    counts = s["usefulness_counts"]
    table = md_table(pd.DataFrame([{
        "reviewed": s["n_reviewed"], "hallucination rate": s["hallucination_rate"],
        "citations OK (of rows with citations)": s["citation_ok_rate"],
        "rows without citations": s.get("citation_na", ""),
        "usefulness mean (1-3)": s["usefulness_mean"],
        "usefulness 1 / 2 / 3": " / ".join(str(counts.get(str(k), counts.get(k, 0))) for k in (1, 2, 3))}]))
    return table + f"\n\nReviewer: **{s.get('reviewer', 'not recorded')}**."


TABLES = {
    "index_build": t_index_build, "retrieval_image": t_retrieval_image, "retrieval_qa": t_retrieval_qa,
    "question_weight": t_question_weight, "ann": t_ann, "latency": t_latency, "threshold": t_threshold,
    "prompt": t_prompt, "answer_main": t_answer_main, "grounding": t_grounding, "errors": t_errors,
    "confusion": t_confusion, "manual": t_manual,
}


def main():
    text = README.read_text(encoding="utf-8")
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table:{name} -->)", re.S)
        if not pat.search(text):
            print(f"  (no block for {name} in README, skipped)")
            continue
        body = fn()
        text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
        print(f"filled {name}")
    README.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
