from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from pathrag.utils import get_device

MODEL_NAMES = {
    "plip": "vinid/plip",
    "clip": "openai/clip-vit-base-patch32",
}

MAX_TEXT_TOKENS = 77


def l2_normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _features(out):
    if torch.is_tensor(out):
        return out
    return out.pooler_output


class Embedder:
    def __init__(self, model="plip", device="auto", batch_size=64):
        from transformers import CLIPModel, CLIPProcessor

        self.name = model
        hf_name = MODEL_NAMES.get(model, model)
        self.device = get_device(device)
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(hf_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(hf_name)
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def embed_images(self, images, show_progress=False):
        out = []
        batches = range(0, len(images), self.batch_size)
        for i in tqdm(batches, desc=f"{self.name} images", disable=not show_progress):
            batch = [self._open(x) for x in images[i:i + self.batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            feats = _features(self.model.get_image_features(**inputs))
            out.append(feats.float().cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.concatenate(out))

    @torch.no_grad()
    def embed_texts(self, texts, show_progress=False):
        out = []
        batches = range(0, len(texts), self.batch_size)
        for i in tqdm(batches, desc=f"{self.name} texts", disable=not show_progress):
            inputs = self.processor.tokenizer(
                list(texts[i:i + self.batch_size]),
                padding=True,
                truncation=True,
                max_length=MAX_TEXT_TOKENS,
                return_tensors="pt",
            ).to(self.device)
            feats = _features(self.model.get_text_features(**inputs))
            out.append(feats.float().cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.concatenate(out))

    @staticmethod
    def _open(x):
        if isinstance(x, (str, Path)):
            x = Image.open(x)
        return x.convert("RGB")
