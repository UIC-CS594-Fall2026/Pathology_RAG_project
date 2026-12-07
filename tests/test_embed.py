import numpy as np
import pytest
from PIL import Image


def _plip_or_skip():
    try:
        from huggingface_hub import try_to_load_from_cache
        if try_to_load_from_cache("vinid/plip", "config.json") is None:
            pytest.skip("PLIP not downloaded")
    except ImportError:
        pytest.skip("huggingface_hub missing")
    from pathrag.embed import Embedder
    return Embedder("plip", device="cpu", batch_size=4)


@pytest.fixture(scope="module")
def emb():
    return _plip_or_skip()


def test_image_embedding_shape_and_norm(emb):
    imgs = [Image.new("RGB", (100, 80), c) for c in ["red", "blue", "white"]]
    v = emb.embed_images(imgs)
    assert v.shape == (3, 512)
    assert v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_text_embedding_shape_and_norm(emb):
    v = emb.embed_texts(["necrosis is present", "liver", "x " * 500])  # last one is too long
    assert v.shape == (3, 512)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_cmyk_and_grayscale_images_work(emb):
    imgs = [Image.new("CMYK", (50, 50)), Image.new("L", (50, 50))]
    assert emb.embed_images(imgs).shape == (2, 512)


def test_similar_text_closer_than_unrelated(emb):
    a, b, c = emb.embed_texts(["necrosis of the liver", "liver necrosis", "a photo of a cat"])
    assert a @ b > a @ c
