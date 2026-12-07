import argparse
import random

from pathrag import data as D
from pathrag.rag import RAGPipeline
from pathrag.utils import load_config, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-question", action="store_true")
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()

    cfg = load_config()
    rng = random.Random(cfg["seed"])
    records = D.load_records(cfg["paths"]["processed"], args.split)
    rag = RAGPipeline(cfg)

    outputs = []
    for rec in rng.sample(records, args.n):
        img = D.image_path(cfg["paths"]["processed"], rec["image_id"])
        if args.no_question:
            q, gold = None, rec["description"][:150]
        else:
            qa = rng.choice(rec["qa_pairs"])
            q, gold = qa["question"], qa["answer"]
        out = rag.describe(img, q, k=args.k)
        out["image_id"] = rec["image_id"]
        out["gold"] = gold
        outputs.append(out)

        print("=" * 80)
        print(f"image {rec['image_id']}   cached={rag.llm.last_call_cached}")
        print(f"Q: {q}")
        print(f"gold:   {gold}")
        print(f"answer: {out['answer']}   (guard={out['guard']})")
        print(f"description: {out['description']}")
        print(f"citations: {out['citations']}   scores: {out['scores']}")

    # dropping the long qa lists to keep the file readable
    for o in outputs:
        for it in o["retrieved_items"]:
            it.pop("qa_pairs", None)
    save_json(outputs, cfg["paths"]["results"] / "rag" / "examples.json")


if __name__ == "__main__":
    main()
