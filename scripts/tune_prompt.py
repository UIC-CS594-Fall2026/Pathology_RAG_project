import argparse
import random
import time

import pandas as pd

from pathrag import data as D
from pathrag import evaluate as E
from pathrag.rag import INSUFFICIENT, PROMPTS, RAGPipeline
from pathrag.utils import load_config, save_json


def sample_qa(cfg, split, n):
    rng = random.Random(cfg["seed"])
    qa = D.load_qa(cfg["paths"]["processed"], split)
    closed = [r for r in qa if r["type"] == "closed"]
    opened = [r for r in qa if r["type"] == "open"]
    return rng.sample(closed, n // 2) + rng.sample(opened, n - n // 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    cfg = load_config()
    out_dir = cfg["paths"]["results"] / "rag"
    sample = sample_qa(cfg, "validation", args.n)

    rag = RAGPipeline(cfg)
    rows, details = [], []
    for style in PROMPTS:
        rag.system_prompt = PROMPTS[style]
        preds, t0 = [], time.time()
        for r in sample:
            img = D.image_path(cfg["paths"]["processed"], r["image_id"])
            out = rag.describe(img, r["question"], k=args.k)
            preds.append(out)
            details.append({"style": style, "question": r["question"], "gold": r["answer"],
                            "type": r["type"], "answer": out["answer"], "citations": out["citations"],
                            "guard": out["guard"]})
        closed = [(p["answer"], r["answer"]) for p, r in zip(preds, sample) if r["type"] == "closed"]
        opened = [(p["answer"], r["answer"]) for p, r in zip(preds, sample) if r["type"] == "open"]
        cm = E.closed_metrics(*zip(*closed))
        om = E.open_metrics(*zip(*opened))
        rows.append({
            "prompt_style": style,
            "n": len(sample),
            "closed_accuracy": cm["accuracy"],
            "closed_macro_f1": cm["macro_f1"],
            "open_exact_match": om["exact_match"],
            "open_token_f1": om["token_f1"],
            "abstain_rate": sum(E.normalize_answer(p["answer"]) == INSUFFICIENT for p in preds) / len(preds),
            "cites_at_least_one": sum(bool(p["citations"]) for p in preds) / len(preds),
            "seconds": round(time.time() - t0, 1),
        })
        print(rows[-1])

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "prompt_comparison.csv", index=False, float_format="%.4f")
    save_json({"n": args.n, "k": args.k, "seed": cfg["seed"], "llm": cfg["llm"], "outputs": details},
              out_dir / "prompt_comparison_outputs.json")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
