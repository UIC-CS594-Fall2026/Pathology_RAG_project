import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from pathrag import data as D
from pathrag.embed import Embedder
from pathrag.evaluate import RelevanceProxy
from pathrag.index import VectorIndex
from pathrag.utils import load_config, load_json, save_json, set_seed

PERCENTILE = 1.0


def ood_probes(seed=0):
    rng = np.random.default_rng(seed)
    probes = {}
    probes["uniform noise"] = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    probes["gaussian noise"] = Image.fromarray(
        np.clip(rng.normal(128, 40, (256, 256, 3)), 0, 255).astype(np.uint8))
    for name, color in [("black", (0, 0, 0)), ("white", (255, 255, 255)),
                        ("red", (220, 30, 30)), ("green", (40, 160, 60)), ("pink (H&E-like colour)", (230, 150, 200))]:
        probes[f"flat {name}"] = Image.new("RGB", (256, 256), color)
    board = np.kron([[1, 0] * 4, [0, 1] * 4] * 4, np.ones((32, 32)))
    probes["checkerboard"] = Image.fromarray((board * 255).astype(np.uint8)).convert("RGB")
    txt = Image.new("RGB", (256, 256), "white")
    d = ImageDraw.Draw(txt)
    for i in range(10):
        d.text((10, 10 + 24 * i), "The quick brown fox jumps", fill="black")
    probes["text document"] = txt
    shapes = Image.new("RGB", (256, 256), (135, 190, 235))
    d = ImageDraw.Draw(shapes)
    d.ellipse((150, 20, 220, 90), fill=(250, 220, 50))       # "sun"
    d.rectangle((0, 180, 256, 256), fill=(60, 140, 60))     # "grass"
    d.polygon([(40, 180), (100, 110), (160, 180)], fill=(150, 80, 40))
    probes["cartoon landscape"] = shapes
    return probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="plip")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    art = cfg["paths"]["artifacts"] / args.model
    out = cfg["paths"]["results"] / "rag"
    out.mkdir(parents=True, exist_ok=True)

    index = VectorIndex.load(art / "image_flat")
    Q = np.load(art / "queries_validation.npy")
    ids = load_json(art / "queries_validation_ids.json")
    hits = index.search(Q, 5)
    top1 = np.array([h[0]["score"] for h in hits])
    threshold = float(np.percentile(top1, PERCENTILE))

    # retrieval usefulness vs top-1 score 
    kb = load_json(cfg["paths"]["processed"] / "kb_records.json")
    proxy = RelevanceProxy(kb)
    row_of = {i: n for n, i in enumerate(ids)}
    qa = [r for r in D.load_qa(cfg["paths"]["processed"], "validation") if r["type"] == "open"]
    s, h = [], []
    for r in qa:
        rel = proxy.answer_relevant(r["answer"])
        if not rel:
            continue
        n = row_of[r["image_id"]]
        s.append(top1[n])
        h.append(float(any(x["image_id"] in rel for x in hits[n])))
    s, h = np.array(s), np.array(h)
    edges = np.quantile(s, np.linspace(0, 1, 6))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s <= hi)
        bins.append({"score_from": float(lo), "score_to": float(hi), "n": int(m.sum()),
                     "answer_hit@5": float(h[m].mean())})

    emb = Embedder(args.model, cfg["embedding"]["device"])
    probes = ood_probes(cfg["seed"])
    pv = emb.embed_images(list(probes.values()))
    ood = {name: float(r[0]["score"]) for name, r in zip(probes, index.search(pv, 1))}
    rejected = {n: v < threshold for n, v in ood.items()}

    result = {
        "model": args.model,
        "rule": f"{PERCENTILE} percentile of validation top-1 image similarity",
        "threshold": round(threshold, 4),
        "val_top1": {"min": float(top1.min()), "p1": threshold, "p5": float(np.percentile(top1, 5)),
                     "median": float(np.median(top1)), "max": float(top1.max())},
        "val_rejected_frac": float((top1 < threshold).mean()),
        "hit_rate_by_top1_bin": bins,
        "ood_top1": ood,
        "ood_rejected": rejected,
        "ood_rejected_frac": float(np.mean(list(rejected.values()))),
    }
    save_json(result, out / f"threshold_{args.model}.json")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(top1, bins=40, alpha=0.7, label="validation images")
    for name, v in ood.items():
        axes[0].axvline(v, color="red", alpha=0.4, lw=1)
    axes[0].axvline(threshold, color="black", ls="--", label=f"threshold {threshold:.3f}")
    axes[0].plot([], [], color="red", alpha=0.4, label="out-of-domain probes")
    axes[0].set_xlabel("top-1 image similarity to KB")
    axes[0].set_ylabel("count")
    axes[0].set_title(f"Top-1 similarity ({args.model})")
    axes[0].legend(fontsize=8)
    mids = [(b["score_from"] + b["score_to"]) / 2 for b in bins]
    axes[1].plot(mids, [b["answer_hit@5"] for b in bins], "o-")
    axes[1].set_xlabel("top-1 similarity (quintile bins)")
    axes[1].set_ylabel("gold answer in top-5 (hit@5)")
    axes[1].set_title("Retrieval usefulness vs top-1 similarity (validation)")
    fig.tight_layout()
    fig.savefig(out / f"threshold_{args.model}.png", dpi=150)
    plt.close(fig)

    print(f"threshold = {threshold:.4f}  (val rejected {result['val_rejected_frac']:.1%})")
    for b in bins:
        print(f"  top1 {b['score_from']:.3f}-{b['score_to']:.3f}: n={b['n']}, hit@5={b['answer_hit@5']:.3f}")
    for n, v in sorted(ood.items(), key=lambda x: x[1]):
        print(f"  OOD {n:28s} {v:.3f}  {'rejected' if rejected[n] else 'ACCEPTED'}")


if __name__ == "__main__":
    main()
