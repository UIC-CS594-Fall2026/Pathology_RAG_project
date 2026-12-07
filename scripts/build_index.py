import argparse
import os
import time

import numpy as np

from pathrag import data as D
from pathrag.embed import Embedder
from pathrag.index import VectorIndex
from pathrag.utils import load_config, load_json, save_json, set_seed


def file_mb(path):
    return round(os.path.getsize(path) / 1e6, 2)


def build_pair(name, vectors, meta, out_dir, cfg, info):
    for kind in ("flat", "hnsw"):
        t0 = time.time()
        idx = VectorIndex(vectors.shape[1], kind,
                          hnsw_m=cfg["index"]["hnsw_m"],
                          ef_search=cfg["index"]["hnsw_ef_search"])
        idx.add(vectors, meta)
        build_s = time.time() - t0
        path = out_dir / f"{name}_{kind}"
        idx.save(path)
        info[f"{name}_{kind}"] = {
            "n_vectors": len(idx),
            "build_seconds": round(build_s, 3),
            "faiss_file_mb": file_mb(str(path) + ".faiss"),
        }
        print(f"  {name}_{kind}: {len(idx)} vectors, {build_s:.2f}s")


def embed_cached(path, fn): 
    if path.exists():
        return np.load(path), 0.0
    t0 = time.time()
    vecs = fn()
    np.save(path, vecs)
    return vecs, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["plip", "clip"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    processed = cfg["paths"]["processed"]
    kb = load_json(processed / "kb_records.json")
    raw_items = D.build_text_items(kb)
    text_items = D.merge_duplicate_texts(raw_items)
    print(f"knowledge base: {len(kb)} images, {len(raw_items)} text items "
          f"-> {len(text_items)} unique texts")

    for model in args.models:
        out_dir = cfg["paths"]["artifacts"] / model
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.force:
            for f in out_dir.glob("*"):
                f.unlink()
        if VectorIndex.exists(out_dir / "text_hnsw") and not args.force:
            print(f"[{model}] indexes already built, skipping (use --force to rebuild)")
            continue

        print(f"[{model}] loading model ...")
        emb = Embedder(model, cfg["embedding"]["device"], cfg["embedding"]["batch_size"])
        print(f"[{model}] device = {emb.device}")
        info = {"model": model, "hf_name": emb.model.name_or_path, "device": emb.device, "dim": emb.dim}
 
        paths = [D.image_path(processed, r["image_id"]) for r in kb]
        img_vecs, t = embed_cached(out_dir / "image_emb.npy",
                                   lambda: emb.embed_images(paths, show_progress=True))
        info["image_embed_seconds"] = round(t, 1)
        img_meta = [{"image_id": r["image_id"]} for r in kb]
        build_pair("image", img_vecs, img_meta, out_dir, cfg, info)

        # knowledge base texts 
        txt_vecs, t = embed_cached(out_dir / "text_emb.npy",
                                   lambda: emb.embed_texts([x["text"] for x in text_items],
                                                           show_progress=True))
        info["text_embed_seconds"] = round(t, 1)
        build_pair("text", txt_vecs, text_items, out_dir, cfg, info)

        #  query images (val + test), cached for evaluation 
        for split in ("validation", "test"):
            recs = D.load_records(processed, split)
            q_paths = [D.image_path(processed, r["image_id"]) for r in recs]
            q_vecs, t = embed_cached(out_dir / f"queries_{split}.npy",
                                     lambda: emb.embed_images(q_paths, show_progress=True))
            save_json([r["image_id"] for r in recs], out_dir / f"queries_{split}_ids.json")
            info[f"queries_{split}_embed_seconds"] = round(t, 1)

        save_json(info, out_dir / "build_info.json")

        # freeing the GPU memory before loading into the next model
        del emb
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # collecting build info of all models into results/
    summary = {}
    for model in args.models:
        p = cfg["paths"]["artifacts"] / model / "build_info.json"
        if p.exists():
            summary[model] = load_json(p)
    save_json(summary, cfg["paths"]["results"] / "index_build.json")
    print("done, build info written to results/index_build.json")


if __name__ == "__main__":
    main()
