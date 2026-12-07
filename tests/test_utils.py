from pathlib import Path

import numpy as np

from pathrag.utils import load_config, set_seed, save_json, load_json


def test_config_loads():
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["embedding"]["model"] in ("plip", "clip")
    assert isinstance(cfg["paths"]["processed"], Path)
    assert cfg["paths"]["processed"].is_absolute()


def test_seed_is_reproducible():
    set_seed(123)
    a = np.random.rand(5)
    set_seed(123)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_json_roundtrip(tmp_path):
    data = {"a": 1, "b": [1, 2, 3]}
    save_json(data, tmp_path / "x.json")
    assert load_json(tmp_path / "x.json") == data
