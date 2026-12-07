import argparse
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathrag import data as D
from pathrag import evaluate as E
from pathrag.embed import Embedder
from pathrag.index import VectorIndex
from pathrag.retrieve import collapse_to_images, rrf
from pathrag.utils import load_config, load_json, save_json, set_seed

DEPTH = 50       
TOP = 10         


def image_lists(index, Q, depth):
    return [[h["image_id"] for h in hits] for hits in index.search(Q, depth)]


def text_image_lists(text_index, Q, depth):
    out = []
    for hits in text_index.search(Q, depth * 8):
        out.append([h["image_id"] for h in collapse_to_images(hits, depth)])
    return out


def fuse(list_a, list_b, rrf_k):
    return [[i for i, _ in rrf([a, b], k=rrf_k)] for a, b in zip(list_a, list_b)]


def random_lists(kb_ids, n, depth, seed):
    rng = random.Random(seed)
    return [rng.sample(kb_ids, depth) for _ in range(n)]


def embed_questions_cached(model, art, split, questions, cfg):
    path = art / f"questions_{split}.npy"
    if path.exists():
        vecs = np.load(path)
        if len(vecs) == len(questions):
            return vecs
    emb = Embedder(model, cfg["embedding"]["device"], cfg["embedding"]["batch_size"])
    vecs = emb.embed_texts(questions, show_progress=True)
    np.save(path, vecs)
    return vecs



def eval_image_level(model, split, cfg, proxy, kb_ids):
    art = cfg["paths"]["artifacts"] / model
    Q = np.load(art / f"queries_{split}.npy")
    ids = load_json(art / f"queries_{split}_ids.json")
    recs = {r["image_id"]: r for r in D.load_records(cfg["paths"]["processed"], split)}
    img_idx = VectorIndex.load(art / "image_flat")
    txt_idx = VectorIndex.load(art / "text_flat")

    lists = {}
    lists["image"] = image_lists(img_idx, Q, DEPTH)
    lists["image->text"] = text_image_lists(txt_idx, Q, DEPTH)
    lists["hybrid(image+image->text)"] = fuse(lists["image"], lists["image->text"], cfg["retrieval"]["rrf_k"])
    lists["random"] = random_lists(kb_ids, len(ids), DEPTH, cfg["seed"])

    rows = []
    for level in ("loose", "strict"):
        relevant = [getattr(proxy, level)(recs[i]) for i in ids]
        for mode, L in lists.items():
            m = E.retrieval_metrics(L, relevant, ks=cfg["eval"]["k_values"])
            rows.append({"model": model, "split": split, "relevance": level, "mode": mode, **m})
    return rows


def eval_qa_level(model, split, cfg, proxy, kb_ids, tuned_w=None):
    art = cfg["paths"]["artifacts"] / model
    Q_img = np.load(art / f"queries_{split}.npy")
    img_ids = load_json(art / f"queries_{split}_ids.json")
    row_of = {i: n for n, i in enumerate(img_ids)}
    qa = [r for r in D.load_qa(cfg["paths"]["processed"], split) if r["type"] == "open"]

    Q_q = embed_questions_cached(model, art, split, [r["question"] for r in qa], cfg)
    Q_i = Q_img[[row_of[r["image_id"]] for r in qa]]
    img_idx = VectorIndex.load(art / "image_flat")
    txt_idx = VectorIndex.load(art / "text_flat")

    lists = {}
    lists["image"] = image_lists(img_idx, Q_i, DEPTH)
    lists["question->text"] = text_image_lists(txt_idx, Q_q, DEPTH)
    lists["hybrid(image+question)"] = fuse(lists["image"], lists["question->text"], cfg["retrieval"]["rrf_k"])
    if tuned_w is not None:
        lists[f"hybrid(image+question, w={tuned_w} tuned on val)"] = [
            [i for i, _ in rrf([a, b], k=cfg["retrieval"]["rrf_k"], weights=[1.0, tuned_w])]
            for a, b in zip(lists["image"], lists["question->text"])]
    lists["random"] = random_lists(kb_ids, len(qa), DEPTH, cfg["seed"])

    relevant = [proxy.answer_relevant(r["answer"]) for r in qa]
    coverage = float(np.mean([len(s) > 0 for s in relevant]))
    rows = []
    for mode, L in lists.items():
        m = E.retrieval_metrics(L, relevant, ks=cfg["eval"]["k_values"])
        keep = {k: v for k, v in m.items() if k.startswith(("Hit", "MRR", "n_"))}
        rows.append({"model": model, "split": split, "mode": mode,
                     "answer_in_kb_frac": coverage, **keep})
    return rows


def eval_ann(model, split, cfg):
    art = cfg["paths"]["artifacts"] / model
    Q_img = np.load(art / f"queries_{split}.npy")
    Q_txt = np.load(art / f"questions_{split}.npy")
    rows = []
    for name, Q in (("image", Q_img), ("text", Q_txt)):
        Q = Q[:500]  # 500 single queries is enough for latency percentiles
        flat = VectorIndex.load(art / f"{name}_flat")
        D_true, I_true = flat.index.search(Q, TOP)
        kth = D_true[:, -1]

        def timed(index):
            times, Ds, Is = [], [], []
            for q in Q:
                t0 = time.perf_counter()
                Dq, Iq = index.index.search(q[None, :], TOP)
                times.append(time.perf_counter() - t0)
                Ds.append(Dq[0])
                Is.append(Iq[0])
            return times, np.array(Ds), np.array(Is)

        def recalls(Ds, Is):
            by_score = float(np.mean((Ds >= kth[:, None] - 1e-5).sum(1) / TOP))
            by_id = float(np.mean([len(set(a) & set(b)) / TOP for a, b in zip(Is, I_true)]))
            return by_score, by_id

        t, _, _ = timed(flat)
        rows.append({"model": model, "index": name, "type": "flat", "ef_search": None,
                     "n_vectors": len(flat), "recall@10": 1.0, "recall@10_by_id": 1.0,
                     **E.latency_stats(t)})
        for ef in (8, 16, 32, 64, 128):
            h = VectorIndex.load(art / f"{name}_hnsw", ef_search=ef)
            t, Ds, Is = timed(h)
            by_score, by_id = recalls(Ds, Is)
            rows.append({"model": model, "index": name, "type": "hnsw", "ef_search": ef,
                         "n_vectors": len(h), "recall@10": by_score, "recall@10_by_id": by_id,
                         **E.latency_stats(t)})
    return rows


def tune_question_weight(model, cfg, proxy, weights=(0.0, 0.1, 0.25, 0.5, 1.0)):
    art = cfg["paths"]["artifacts"] / model
    split = "validation"
    Q_img = np.load(art / f"queries_{split}.npy")
    row_of = {i: n for n, i in enumerate(load_json(art / f"queries_{split}_ids.json"))}
    qa = [r for r in D.load_qa(cfg["paths"]["processed"], split) if r["type"] == "open"]
    Q_q = embed_questions_cached(model, art, split, [r["question"] for r in qa], cfg)
    Q_i = Q_img[[row_of[r["image_id"]] for r in qa]]
    L_img = image_lists(VectorIndex.load(art / "image_flat"), Q_i, DEPTH)
    L_q = text_image_lists(VectorIndex.load(art / "text_flat"), Q_q, DEPTH)
    relevant = [proxy.answer_relevant(r["answer"]) for r in qa]
    rows = []
    for w in weights:
        fused = [[i for i, _ in rrf([a, b], k=cfg["retrieval"]["rrf_k"], weights=[1.0, w])]
                 for a, b in zip(L_img, L_q)]
        m = E.retrieval_metrics(fused, relevant, ks=(1, 5, 10))
        rows.append({"model": model, "question_weight": w, "Hit@1": m["Hit@1"],
                     "Hit@5": m["Hit@5"], "Hit@10": m["Hit@10"], "MRR": m["MRR"]})
    return rows


def eval_e2e_latency(model, split, cfg, n=100):
    art = cfg["paths"]["artifacts"] / model
    ids = load_json(art / f"queries_{split}_ids.json")[:n]
    paths = [D.image_path(cfg["paths"]["processed"], i) for i in ids]
    emb = Embedder(model, cfg["embedding"]["device"])
    img_idx = VectorIndex.load(art / "image_flat")
    emb.embed_images(paths[:3])  # warm up the GPU
    times = []
    for p in paths:
        t0 = time.perf_counter()
        v = emb.embed_images([p])
        img_idx.search(v, 5)
        times.append(time.perf_counter() - t0)
    return {"model": model, "device": emb.device, "n": n, **E.latency_stats(times)}




def plot_results(img_df, qa_df, ann_df, out):
    test = img_df[img_df.split == "test"]
    if not test.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, level in zip(axes, ("loose", "strict")):
            d = test[test.relevance == level].pivot(index="mode", columns="model", values="nDCG@10")
            d.plot.bar(ax=ax, rot=15)
            ax.set_title(f"Image-level retrieval, {level} relevance (test)")
            ax.set_ylabel("nDCG@10")
        fig.tight_layout()
        fig.savefig(out / "image_level_ndcg.png", dpi=150)
        plt.close(fig)

    test = qa_df[qa_df.split == "test"]
    if not test.empty:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        test.pivot(index="mode", columns="model", values="Hit@5").plot.bar(ax=ax, rot=15)
        ax.set_title("QA-level: gold answer in top-5 retrieved images (test)")
        ax.set_ylabel("Hit@5")
        fig.tight_layout()
        fig.savefig(out / "qa_level_hit5.png", dpi=150)
        plt.close(fig)

    if not ann_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, name in zip(axes, ("image", "text")):
            for model, g in ann_df[ann_df["index"] == name].groupby("model"):
                h = g[g.type == "hnsw"]
                ax.plot(h["p50_ms"], h["recall@10"], "o-", label=f"{model} hnsw")
                for _, r in h.iterrows():
                    ax.annotate(f"ef={int(r.ef_search)}", (r.p50_ms, r["recall@10"]), fontsize=7)
                fl = g[g.type == "flat"]
                ax.scatter(fl["p50_ms"], fl["recall@10"], marker="*", s=120, label=f"{model} flat")
            n = int(ann_df[ann_df["index"] == name]["n_vectors"].iloc[0])
            ax.set_title(f"{name} index ({n} vectors)")
            ax.set_xlabel("p50 latency per query (ms)")
            ax.set_ylabel("recall@10 vs exact search")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "ann_tradeoff.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["plip", "clip"])
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    out = cfg["paths"]["results"] / "retrieval"
    out.mkdir(parents=True, exist_ok=True)

    kb = load_json(cfg["paths"]["processed"] / "kb_records.json")
    kb_ids = [r["image_id"] for r in kb]
    proxy = E.RelevanceProxy(kb, generic_frac=0.02)
    print(f"KB {len(kb)} images, {len(proxy.generic)} generic answers excluded in strict mode")

    img_rows, qa_rows, ann_rows, lat_rows, tune_rows = [], [], [], [], []
    for model in args.models:
        print(f"[{model}] tuning question weight on validation ...")
        t = tune_question_weight(model, cfg, proxy)
        tune_rows += t
        best_w = max(t, key=lambda r: (r["Hit@5"], r["MRR"]))["question_weight"]
        print(f"[{model}] best question weight on val: {best_w}")
        for split in args.splits:
            print(f"[{model} / {split}] image-level ...")
            img_rows += eval_image_level(model, split, cfg, proxy, kb_ids)
            print(f"[{model} / {split}] QA-level ...")
            qa_rows += eval_qa_level(model, split, cfg, proxy, kb_ids, tuned_w=best_w)
        split = args.splits[-1]
        print(f"[{model}] flat vs hnsw + latency ...")
        ann_rows += eval_ann(model, split, cfg)
        lat_rows.append(eval_e2e_latency(model, split, cfg))

    img_df, qa_df = pd.DataFrame(img_rows), pd.DataFrame(qa_rows)
    ann_df, lat_df = pd.DataFrame(ann_rows), pd.DataFrame(lat_rows)
    img_df.to_csv(out / "image_level.csv", index=False, float_format="%.4f")
    qa_df.to_csv(out / "qa_level.csv", index=False, float_format="%.4f")
    ann_df.to_csv(out / "ann_tradeoff.csv", index=False, float_format="%.4f")
    lat_df.to_csv(out / "e2e_latency.csv", index=False, float_format="%.2f")
    tune_df = pd.DataFrame(tune_rows)
    if not tune_df.empty:
        tune_df.to_csv(out / "val_question_weight.csv", index=False, float_format="%.4f")
    save_json({"config": {k: cfg[k] for k in ("seed", "index", "retrieval", "eval")},
               "depth_per_list": DEPTH, "generic_frac": 0.02,
               "generic_answers": sorted(proxy.generic)}, out / "run_config.json")
    plot_results(img_df, qa_df, ann_df, out)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    cols = ["model", "split", "relevance", "mode", "n_queries", "Hit@1", "Hit@5", "P@5", "R@10", "MRR", "nDCG@10"]
    print(img_df[cols].round(3).to_string(index=False))
    print(qa_df.round(3).to_string(index=False))
    print(ann_df.round(3).to_string(index=False))
    print(lat_df.round(2).to_string(index=False))
    if not tune_df.empty:
        print(tune_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
