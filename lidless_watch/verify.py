"""A second look at each candidate: CLIP on its crop alone, with few choices.

YOLOv8 on Open Images learned from close-up photos; at low confidence over
600 labels it calls a distant speck a Dairy Product. CLIP (open_clip's
ViT-L-14, trained on LAION-2B) compares a crop with text instead: each class
in the config has a few prompts ("a bird flying in the sky"), their text
embeddings averaged, and the crop's image embedding is scored against the
choices that make sense for its zone, as a probability (softmax). Only the
image runs per crop; the text is embedded once.

Torch and open_clip are imported only when a Verifier is made: the tests use
a stand-in with the same call.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import cv2
import numpy as np

from .config import Config

Box = tuple[int, int, int, int]


def crop(frame: np.ndarray, box: Box, pad: float = 2.0, smallest: int = 32) -> np.ndarray:
    """A square around box, pad times its longer side (smallest pixels at
    least), kept inside the frame: a small thing with some of what's around it.

    Tight on purpose: CLIP sees the crop at 224 pixels, so a 25-pixel squirrel
    in a 112-pixel crop was a speck it called an insect. On pasted planes,
    birds and squirrels in this camera's frames (2026-12-01), 2x and 32 named
    20 of 21 right, against 13 for 3x and 112, and passed none of 12 crops of
    sky, branches and roof."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    side = min(max(round(pad * max(x2 - x1, y2 - y1)), smallest), width, height)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    left = min(max(cx - side // 2, 0), width - side)
    top = min(max(cy - side // 2, 0), height - side)
    return frame[top:top + side, left:left + side]


class Verifier:
    """Scores crops against classes: verifier(crops, choices) gives, for each
    crop, each choice's probability."""

    def __init__(self, config: Config, weights: str, model: str = "ViT-L-14", device: str | None = None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # everything is in the image
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=weights,
                                                                               device=self.device)
        self.model.eval()
        tokenize = open_clip.get_tokenizer(model)
        self.text: dict[str, torch.Tensor] = {}
        with torch.no_grad(), self._autocast():
            for c in config.classes.values():
                each = self.model.encode_text(tokenize(list(c.prompts)).to(self.device)).float()
                each /= each.norm(dim=-1, keepdim=True)
                mean = each.mean(dim=0)
                self.text[c.name] = mean / mean.norm()

    def _autocast(self):
        return self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.device.startswith("cuda"))

    def __call__(self, crops: Sequence[np.ndarray], choices: Sequence[str]) -> list[dict[str, float]]:
        if not crops:
            return []
        from PIL import Image

        torch = self.torch
        images = torch.stack([self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
        text = torch.stack([self.text[c] for c in choices])
        with torch.no_grad():
            with self._autocast():
                seen = self.model.encode_image(images.to(self.device)).float()
            seen /= seen.norm(dim=-1, keepdim=True)
            odds = (self.model.logit_scale.exp().float() * seen @ text.T).softmax(dim=-1).cpu().numpy()
        return [{c: round(float(p), 3) for c, p in zip(choices, row, strict=True)} for row in odds]
