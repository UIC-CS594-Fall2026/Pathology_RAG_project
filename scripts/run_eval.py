import argparse
import copy
import json
import random
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathrag import data as D
from pathrag import evaluate as E
from pathrag.rag import INSUFFICIENT, RAGPipeline
from pathrag.retrieve import Retriever
from pathrag.utils import load_config, load_json, save_json, set_seed

CLIP_OVERRIDES = {"min_score": 0.8102, "question_weight": 0.1}


def sample_test_qa(cfg):
    rng = random.Random(cfg["seed"])
    qa = D.load_qa(cfg["paths"]["processed"], "test")
    n = cfg["eval"]["n_qa_samples"]
    closed = [r for r in qa if r["type"] == "closed"]
    opened = [r for r in qa if r["type"] == "open"]
    sample = rng.sample(closed, n // 2) + rng.sample(opened, n - n // 2)
    for i, r in enumerate(sample):
        r["qid"] = i
    return sample


def system_list(cfg):
    systems = ["majority", "nn_copy@1", "nn_copy@5", "no_rag", "random_rag@5"]
    systems += [f"rag@{k}" for k in cfg["eval"]["rag_k_values"]]
    systems.append("rag_clip@5")
    return systems


def load_done(path):
    done = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done[row["qid"]] = row
                except json.JSONDecodeError:
                    continue
    return done


def answers_of(record):
    return {D.normalize_answer(q["answer"]) for q in record["qa_pairs"]}


# predict

def predict(cfg, sample, systems):
    out_dir = cfg["paths"]["results"] / "eval" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed = cfg["paths"]["processed"]

    train_open = [D.normalize_answer(r["answer"]) for r in D.load_qa(processed, "train") if r["type"] == "open"]
    majority_open = Counter(train_open).most_common(1)[0][0]

    plip = RAGPipeline(cfg)
    clip_cfg = copy.deepcopy(cfg)
    clip_cfg["llm"]["min_score"] = CLIP_OVERRIDES["min_score"]
    clip_cfg["retrieval"]["question_weight"] = CLIP_OVERRIDES["question_weight"]
    clip = None  # loading only when needed

    for system in systems:
        path = out_dir / f"{system}.jsonl"
        done = load_done(path)
        todo = [r for r in sample if r["qid"] not in done]
        print(f"[{system}] {len(done)} done, {len(todo)} to go")
        if not todo:
            continue
        if system == "rag_clip@5" and clip is None:
            clip = RAGPipeline(clip_cfg, model="clip", llm=plip.llm,
                               retriever=Retriever("clip", "flat", clip_cfg))

        t_start = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for n, r in enumerate(todo, start=1):
                img = D.image_path(processed, r["image_id"])
                row = {"qid": r["qid"], "image_id": r["image_id"], "question": r["question"],
                       "gold": r["answer"], "type": r["type"], "system": system}
                t0 = time.perf_counter()

                if system == "majority":
                    row["answer"] = "yes" if r["type"] == "closed" else majority_open
                elif system.startswith("nn_copy"):
                    k = int(system.split("@")[1])
                    res = plip.nn_copy(img, r["question"], k=k)
                    row.update(answer=res["answer"], matched_question=res["matched_question"],
                               retrieved_ids=[res["image_id"]])
                else:
                    if system == "no_rag":
                        res = plip.describe(img, r["question"], mode="no_rag")
                    elif system.startswith("random_rag"):
                        res = plip.describe(img, r["question"], k=5, mode="random_rag")
                    elif system.startswith("rag_clip"):
                        res = clip.describe(img, r["question"], k=5)
                    else:
                        res = plip.describe(img, r["question"], k=int(system.split("@")[1]))
                    items = res["retrieved_items"]
                    ctx = set().union(*[answers_of(it) for it in items]) if items else set()
                    cited = [it for it in items if it["cited"]]
                    cited_ans = set().union(*[answers_of(it) for it in cited]) if cited else set()
                    gold = D.normalize_answer(r["answer"])
                    row.update(
                        answer=res["answer"], description=res["description"],
                        citations=res["citations"], guard=res["guard"],
                        retrieved_ids=[it["image_id"] for it in items], scores=res["scores"],
                        answer_in_context=gold in ctx, answer_in_cited=gold in cited_ans,
                        llm_cached=plip.llm.last_call_cached,
                    )
                row["latency_s"] = round(time.perf_counter() - t0, 4)
                f.write(json.dumps(row) + "\n")
                f.flush()
                if n % 50 == 0:
                    rate = (time.time() - t_start) / n
                    print(f"  {n}/{len(todo)}  ({rate:.2f}s per question, "
                          f"~{rate * (len(todo) - n) / 60:.0f} min left)")


# score

def score_system(rows, with_bertscore=True):
    closed = [r for r in rows if r["type"] == "closed"]
    opened = [r for r in rows if r["type"] == "open"]
    res = {"system": rows[0]["system"], "n": len(rows)}

    cm = E.closed_metrics([r["answer"] for r in closed], [r["gold"] for r in closed])
    acc_each = [float(E.to_yes_no(r["answer"]) == D.normalize_answer(r["gold"])) for r in closed]
    res.update({"closed_acc": cm["accuracy"], "closed_acc_ci": E.bootstrap_ci(acc_each),
                "closed_f1_yes": cm["f1_yes"], "closed_macro_f1": cm["macro_f1"],
                "closed_pred_yes_frac": float(np.mean([E.to_yes_no(r["answer"]) == "yes" for r in closed]))})

    preds, golds = [r["answer"] for r in opened], [r["gold"] for r in opened]
    em_each = [E.exact_match(p, g) for p, g in zip(preds, golds)]
    f1_each = [E.token_f1(p, g) for p, g in zip(preds, golds)]
    res.update({"open_em": float(np.mean(em_each)), "open_em_ci": E.bootstrap_ci(em_each),
                "open_f1": float(np.mean(f1_each)), "open_f1_ci": E.bootstrap_ci(f1_each)})
    res.update({f"open_{k}": v for k, v in E.bleu_rouge(preds, golds).items()})
    res["open_bertscore"] = E.bertscore_f1(preds, golds) if with_bertscore else None

    # grounding 
    if rows[0]["system"] not in ("majority", "no_rag") and not rows[0]["system"].startswith("nn_copy"):
        res["cites_at_least_one"] = float(np.mean([bool(r["citations"]) for r in rows]))
        res["abstain_rate"] = float(np.mean([D.normalize_answer(r["answer"]) == INSUFFICIENT for r in rows]))
        res["guard_similarity_rate"] = float(np.mean([r["guard"] == "similarity" for r in rows]))
        res["open_answer_in_context"] = float(np.mean([r["answer_in_context"] for r in opened]))
        right = [r for r in opened if E.exact_match(r["answer"], r["gold"])]
        res["open_correct_and_cited_support"] = float(np.mean([r["answer_in_cited"] for r in right])) if right else None

    lat = [r["latency_s"] for r in rows if not r.get("llm_cached", False)]
    if lat:
        res.update({f"latency_{k}": v for k, v in E.latency_stats(lat).items()})
    return res


def make_plots(df, out):
    order = list(df["system"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col, ci, title in [(axes[0], "closed_acc", "closed_acc_ci", "Yes/no accuracy"),
                               (axes[1], "open_em", "open_em_ci", "Open exact match"),
                               (axes[2], "open_f1", "open_f1_ci", "Open token F1")]:
        vals = df[col].values
        err = np.array([[v - c[0], c[1] - v] for v, c in zip(vals, df[ci])]).T
        colors = ["tab:orange" if s.startswith("rag@") else "tab:gray" for s in order]
        ax.bar(range(len(order)), vals, yerr=err, capsize=3, color=colors)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
        ax.set_title(title + " (test, 95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(out / "systems.png", dpi=150)
    plt.close(fig)

    rag = df[df.system.str.match(r"^rag@\d+$")].copy()
    rag["k"] = rag.system.str.split("@").str[1].astype(int)
    rag = rag.sort_values("k")
    fig, ax = plt.subplots(figsize=(6, 4))
    for col, label in [("closed_acc", "yes/no accuracy"), ("open_em", "open EM"),
                       ("open_f1", "open token F1"), ("open_answer_in_context", "open: gold answer in context")]:
        ax.plot(rag["k"], rag[col], "o-", label=label)
    ax.set_xlabel("k (retrieved images in the prompt)")
    ax.set_xticks(rag["k"])
    ax.set_title("Effect of k (PLIP RAG, test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "k_ablation.png", dpi=150)
    plt.close(fig)


def score(cfg, systems, with_bertscore=True):
    out = cfg["paths"]["results"] / "eval"
    rows_all, table = {}, []
    for s in systems:
        rows = list(load_done(out / "predictions" / f"{s}.jsonl").values())
        if len(rows) < cfg["eval"]["n_qa_samples"]:
            print(f"[{s}] only {len(rows)} predictions, skipping (run --stage predict)")
            continue
        rows_all[s] = rows
        table.append(score_system(rows, with_bertscore))
        print(f"scored {s}")
    df = pd.DataFrame(table)
    df.to_csv(out / "results.csv", index=False, float_format="%.4f")
    save_json({"config": {k: cfg[k] for k in ("seed", "retrieval", "llm", "eval")},
               "clip_overrides": CLIP_OVERRIDES, "systems": table}, out / "results.json")
    make_plots(df, out)

    # yes/no confusion matrices 
    conf = {}
    for s, rows in rows_all.items():
        c = Counter((D.normalize_answer(r["gold"]), E.to_yes_no(r["answer"])) for r in rows if r["type"] == "closed")
        conf[s] = {f"gold={g}/pred={p}": n for (g, p), n in sorted(c.items())}
    save_json(conf, out / "closed_confusion.json")

    show = ["system", "closed_acc", "closed_macro_f1", "closed_pred_yes_frac", "open_em", "open_f1",
            "open_bleu1", "open_rougeL", "open_bertscore", "cites_at_least_one", "abstain_rate",
            "open_answer_in_context", "latency_p50_ms"]
    pd.set_option("display.width", 250)
    print(df[[c for c in show if c in df]].round(3).to_string(index=False))
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["predict", "score", "all"], default="all")
    parser.add_argument("--systems", nargs="+", default=None)
    parser.add_argument("--no-bertscore", action="store_true")
    parser.add_argument("--n", type=int, default=None,
                        help="smaller sample for a quick test; results go to results/eval_n<N>/")
    args = parser.parse_args()

    cfg = load_config()
    if args.n:
        cfg["eval"]["n_qa_samples"] = args.n
        cfg["paths"]["results"] = cfg["paths"]["results"] / f"eval_n{args.n}"
    set_seed(cfg["seed"])
    sample = sample_test_qa(cfg)
    save_json(sample, cfg["paths"]["results"] / "eval" / "test_sample.json")
    systems = args.systems or system_list(cfg)
    if args.stage in ("predict", "all"):
        predict(cfg, sample, systems)
    if args.stage in ("score", "all"):
        score(cfg, systems, not args.no_bertscore)


if __name__ == "__main__":
    main()
