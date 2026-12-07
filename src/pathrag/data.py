import hashlib
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from pathrag.utils import load_json, save_json

SPLITS = ["train", "validation", "test"]

# loading and hashing

def load_pathvqa(name="flaviagiammarino/path-vqa", cache_dir=None):
    from datasets import load_dataset
    return load_dataset(name, cache_dir=str(cache_dir) if cache_dir else None)


def to_rgb(img):
    # some images in PathVQA are CMYK or grayscale, so converting everything
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def image_hash(img):
    img = to_rgb(img)
    h = hashlib.md5()
    h.update(str(img.size).encode())
    h.update(img.tobytes())
    return h.hexdigest()


def average_hash(img, size=8):
    small = to_rgb(img).convert("L").resize((size, size), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.float32).flatten()
    bits = "".join("1" if p > pixels.mean() else "0" for p in pixels)
    return f"{int(bits, 2):0{size * size // 4}x}"


def normalize_answer(ans):
    ans = str(ans).lower().strip()
    ans = re.sub(r"[^\w\s]", " ", ans)
    ans = re.sub(r"\s+", " ", ans).strip()
    return ans


def is_closed(answer):
    return normalize_answer(answer) in ("yes", "no")


def _cap(s):
    s = s.strip()
    return s[:1].upper() + s[1:] if s else s


def qa_to_sentence(question, answer):
    q = question.strip().rstrip("?").strip()
    ql = q.lower()
    a = answer.strip()
    yes = normalize_answer(a) == "yes"
    no = normalize_answer(a) == "no"

    if yes or no:
        m = re.match(r"^(is|are) there (.+)$", ql)
        if m:
            return f"There {m.group(1)} {'' if yes else 'no '}{m.group(2)}."
        m = re.match(r"^(is|are) (.+) present$", ql)
        if m:
            neg = "" if yes else "not "
            return f"{_cap(m.group(2))} {m.group(1)} {neg}present."
        m = re.match(r"^does (this image|this|the image) show (.+)$", ql)
        if m:
            verb = "shows" if yes else "does not show"
            return f"{_cap(m.group(1))} {verb} {m.group(2)}."
        return f"{_cap(q)}? {'Yes' if yes else 'No'}."

    if ql in ("what is present", "what are present"):
        return f"{_cap(a)} is present."
    if ql in ("where is this from", "where is this"):
        return f"This is from the {a}."
    if ql in ("what does this image show", "what does this show"):
        return f"This image shows {a}."
    m = re.match(r"^how (is|are) (.+) characterized$", ql)
    if m:
        return f"{_cap(m.group(2))} {m.group(1)} characterized {a}."
    return f"{_cap(q)}? {_cap(a)}."


def build_description(qa_pairs):
    sentences = []
    seen = set()
    for qa in qa_pairs:
        if normalize_answer(qa["answer"]) == "no":
            continue
        s = qa_to_sentence(qa["question"], qa["answer"])
        if s.lower() not in seen:
            seen.add(s.lower())
            sentences.append(s)
    return " ".join(sentences)


def add_text_fields(records):
    for rec in records:
        rec["sentences"] = [qa_to_sentence(q["question"], q["answer"]) for q in rec["qa_pairs"]]
        rec["description"] = build_description(rec["qa_pairs"])
    return records


def build_text_items(records):
    items = []
    for rec in records:
        if rec["description"]:
            items.append({
                "image_id": rec["image_id"],
                "type": "description",
                "text": rec["description"],
            })
        seen = set()
        for qa in rec["qa_pairs"]:
            if normalize_answer(qa["answer"]) == "no":
                continue
            s = qa_to_sentence(qa["question"], qa["answer"])
            if s.lower() in seen:
                continue
            seen.add(s.lower())
            items.append({
                "image_id": rec["image_id"],
                "type": "qa",
                "text": s,
                "question": qa["question"],
                "answer": qa["answer"],
            })
    return items


def merge_duplicate_texts(items):
    merged = {}
    for it in items:
        key = (it["type"], it["text"])
        if key not in merged:
            new = {k: v for k, v in it.items() if k != "image_id"}
            new["image_ids"] = []
            merged[key] = new
        merged[key]["image_ids"].append(it["image_id"])
    return list(merged.values())



def group_split(ds_split, split_name, image_dir=None):
    records = OrderedDict()
    qa_rows = []
    if image_dir is not None:
        Path(image_dir).mkdir(parents=True, exist_ok=True)

    for row in tqdm(ds_split, desc=f"grouping {split_name}"):
        img = row["image"]
        full_hash = image_hash(img)
        image_id = full_hash[:16]

        if image_id not in records:
            records[image_id] = {
                "image_id": image_id,
                "md5": full_hash,
                "ahash": average_hash(img),
                "split": split_name,
                "width": img.size[0],
                "height": img.size[1],
                "qa_pairs": [],
            }
            if image_dir is not None:
                out = Path(image_dir) / f"{image_id}.jpg"
                if not out.exists():
                    to_rgb(img).save(out, quality=95)

        qa = {"question": row["question"], "answer": str(row["answer"])}
        records[image_id]["qa_pairs"].append(qa)
        qa_rows.append({
            "image_id": image_id,
            "split": split_name,
            "question": qa["question"],
            "answer": qa["answer"],
            "type": "closed" if is_closed(qa["answer"]) else "open",
        })

    return add_text_fields(list(records.values())), qa_rows


def find_overlap(records_by_split):
    md5 = {s: {r["md5"] for r in recs} for s, recs in records_by_split.items()}
    ah = {s: {r["ahash"] for r in recs} for s, recs in records_by_split.items()}
    report = {}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        report[f"{a}&{b}"] = {
            "exact": len(md5[a] & md5[b]),
            "ahash_near_duplicate": len(ah[a] & ah[b]),
        }
    return report


def hamming(h1, h2):
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def thumb(path, size=32):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32).flatten()


def find_near_duplicates(train_records, other_records, image_dir, max_ham=6, min_corr=0.92):
    A = np.array([int(r["ahash"], 16) for r in train_records], dtype=np.uint64)
    B = np.array([int(r["ahash"], 16) for r in other_records], dtype=np.uint64)
    x = A[:, None] ^ B[None, :]
    dist = np.zeros(x.shape, dtype=np.int32)
    for bit in range(64):  # popcount, numpy has no built in one for uint64
        dist += ((x >> np.uint64(bit)) & np.uint64(1)).astype(np.int32)

    dupes = set()
    for i, j in zip(*np.where(dist <= max_ham)):
        a = thumb(Path(image_dir) / f"{train_records[i]['image_id']}.jpg")
        b = thumb(Path(image_dir) / f"{other_records[j]['image_id']}.jpg")
        if np.corrcoef(a, b)[0, 1] >= min_corr:
            dupes.add(train_records[i]["md5"])
    return dupes


def remove_leaked(train_records, other_records, near_dup_md5s=()):
    exact = {r["md5"] for r in other_records}
    near = set(near_dup_md5s)
    kept, n_exact, n_near = [], 0, 0
    for r in train_records:
        if r["md5"] in exact:
            n_exact += 1
        elif r["md5"] in near:
            n_near += 1
        else:
            kept.append(r)
    return kept, n_exact, n_near


def records_path(processed_dir, split):
    return Path(processed_dir) / f"{split}_records.json"


def qa_path(processed_dir, split):
    return Path(processed_dir) / f"{split}_qa.json"


def save_split(processed_dir, split, records, qa_rows):
    save_json(records, records_path(processed_dir, split))
    save_json(qa_rows, qa_path(processed_dir, split))


def load_records(processed_dir, split):
    return load_json(records_path(processed_dir, split))


def load_qa(processed_dir, split):
    return load_json(qa_path(processed_dir, split))


def image_path(processed_dir, image_id):
    return Path(processed_dir) / "images" / f"{image_id}.jpg"
