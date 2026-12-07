import argparse
import random
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pathrag import data as D
from pathrag.embed import Embedder
from pathrag.index import VectorIndex
from pathrag.utils import load_config, load_json

TEXT_QUERIES = [
    "adenocarcinoma of the colon",
    "liver cirrhosis",
    "glomerulus in the kidney",
    "gross photo of the heart",
]


def short(s, n=160):
    return s if len(s) <= n else s[:n] + "..."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="plip")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config()
    processed = cfg["paths"]["processed"]
    art = cfg["paths"]["artifacts"] / args.model
    out_dir = cfg["paths"]["results"] / "sanity"
    out_dir.mkdir(parents=True, exist_ok=True)

    kb = {r["image_id"]: r for r in load_json(processed / "kb_records.json")}
    test = {r["image_id"]: r for r in D.load_records(processed, "test")}
    q_vecs = np.load(art / "queries_test.npy")
    q_ids = load_json(art / "queries_test_ids.json")
    img_index = VectorIndex.load(art / "image_flat")
    txt_index = VectorIndex.load(art / "text_flat")

    rng = random.Random(cfg["seed"])
    picks = rng.sample(range(len(q_ids)), args.n)

    md = [f"# Sanity check: {args.model}", "",
          f"{args.n} random test images (seed {cfg['seed']}), top-{args.k} KB neighbours.", ""]
    fig, axes = plt.subplots(args.n, args.k + 1, figsize=(2.2 * (args.k + 1), 2.5 * args.n))

    for row, qi in enumerate(picks):
        qid = q_ids[qi]
        img_hits = img_index.search(q_vecs[qi], k=args.k)[0]
        txt_hits = txt_index.search(q_vecs[qi], k=3)[0]

        ax = axes[row, 0]
        ax.imshow(Image.open(D.image_path(processed, qid)))
        ax.set_title("QUERY (test)", fontsize=8, color="red")
        ax.axis("off")
        for col, h in enumerate(img_hits, start=1):
            ax = axes[row, col]
            ax.imshow(Image.open(D.image_path(processed, h["image_id"])))
            ax.set_title(f"#{h['rank']}  {h['score']:.3f}", fontsize=8)
            ax.axis("off")

        md.append(f"## Query {row + 1}: `{qid}`")
        md.append(f"**Query description (ground truth, not used for search):** "
                  f"{short(test[qid]['description'], 300) or '(empty)'}")
        md.append("")
        md.append("| rank | score | KB image | description |")
        md.append("|---|---|---|---|")
        for h in img_hits:
            md.append(f"| {h['rank']} | {h['score']:.3f} | `{h['image_id']}` | "
                      f"{short(kb[h['image_id']]['description']).replace('|', '/')} |")
        md.append("")
        md.append("Top text hits for the query image (image -> text):")
        for h in txt_hits:
            md.append(f"- ({h['score']:.3f}, {h['type']}) {short(h['text'], 120)}")
        md.append("")

    fig.tight_layout()
    fig.savefig(out_dir / f"neighbors_{args.model}.png", dpi=110)
    plt.close(fig)

    #text to image
    emb = Embedder(args.model, cfg["embedding"]["device"])
    t_vecs = emb.embed_texts(TEXT_QUERIES)
    md.append("## Text -> image queries")
    md.append("")
    for query, vec in zip(TEXT_QUERIES, t_vecs):
        hits = img_index.search(vec, k=3)[0]
        md.append(f"**\"{query}\"**")
        for h in hits:
            md.append(f"- {h['score']:.3f} `{h['image_id']}`: "
                      f"{short(kb[h['image_id']]['description'], 120)}")
        md.append("")

    (out_dir / f"sanity_{args.model}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
