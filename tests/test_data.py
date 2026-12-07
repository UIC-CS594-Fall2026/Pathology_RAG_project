from PIL import Image

from pathrag import data as D


def _img(color, size=(32, 32), mode="RGB"):
    return Image.new(mode, size, color)


def test_same_pixels_same_hash():
    a = _img((200, 100, 50))
    b = _img((200, 100, 50))
    assert D.image_hash(a) == D.image_hash(b)


def test_different_pixels_different_hash():
    assert D.image_hash(_img((0, 0, 0))) != D.image_hash(_img((255, 255, 255)))


def test_cmyk_converted_before_hashing():
    rgb = _img((255, 0, 0))
    cmyk = rgb.convert("CMYK")
    assert D.image_hash(cmyk) == D.image_hash(rgb)


def test_group_split_dedupes():
    red, blue = _img((255, 0, 0)), _img((0, 0, 255))
    rows = [
        {"image": red, "question": "is necrosis present?", "answer": "yes"},
        {"image": red, "question": "what is present?", "answer": "liver"},
        {"image": blue, "question": "is edema present?", "answer": "no"},
    ]
    records, qa_rows = D.group_split(rows, "train")
    assert len(records) == 2
    assert len(qa_rows) == 3
    assert len(records[0]["qa_pairs"]) == 2
    assert qa_rows[0]["type"] == "closed" and qa_rows[1]["type"] == "open"


def test_remove_leaked():
    train = [{"md5": "a"}, {"md5": "b"}, {"md5": "c"}]
    test = [{"md5": "b"}]
    kept, n_exact, n_near = D.remove_leaked(train, test, near_dup_md5s={"c"})
    assert (n_exact, n_near) == (1, 1)
    assert [r["md5"] for r in kept] == ["a"]


def test_near_duplicate_found(tmp_path):
    import numpy as np
    grad = np.tile(np.linspace(0, 200, 64, dtype=np.uint8), (64, 1))
    img = Image.fromarray(np.stack([grad] * 3, axis=-1))
    copy = Image.fromarray(np.clip(np.asarray(img).astype(int) + 10, 0, 255).astype(np.uint8))
    other = _img((0, 120, 0), size=(64, 64))

    recs = []
    for name, im in [("t1", img), ("v1", copy), ("v2", other)]:
        im.save(tmp_path / f"{name}.jpg")
        recs.append({"image_id": name, "md5": name, "ahash": D.average_hash(im)})
    dupes = D.find_near_duplicates([recs[0]], recs[1:], tmp_path)
    assert dupes == {"t1"}


def test_qa_to_sentence_rules():
    assert D.qa_to_sentence("is necrosis present?", "yes") == "Necrosis is present."
    assert D.qa_to_sentence("is edema present?", "no") == "Edema is not present."
    assert D.qa_to_sentence("what is present?", "colon") == "Colon is present."
    assert D.qa_to_sentence("where is this from?", "gastrointestinal system") == \
        "This is from the gastrointestinal system."
    assert D.qa_to_sentence("does this image show adenocarcinoma?", "yes") == \
        "This image shows adenocarcinoma."
    # fallback keeps question and answer
    assert D.qa_to_sentence("what do the deposits represent?", "fat necrosis") == \
        "What do the deposits represent? Fat necrosis."


def test_description_skips_negatives_and_dupes():
    qa = [
        {"question": "is edema present?", "answer": "no"},
        {"question": "what is present?", "answer": "colon"},
        {"question": "what is present?", "answer": "colon"},
        {"question": "is necrosis present?", "answer": "yes"},
    ]
    desc = D.build_description(qa)
    assert desc == "Colon is present. Necrosis is present."


def test_normalize_answer():
    assert D.normalize_answer("  Yes. ") == "yes"
    assert D.normalize_answer("Foci, of  fat") == "foci of fat"
