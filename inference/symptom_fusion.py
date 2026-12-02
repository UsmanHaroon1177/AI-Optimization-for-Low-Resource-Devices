"""Combine the skin model's image prediction with the patient's symptom text (late fusion).

    fused log p = log_softmax(image logits) + lambda * (log p_text(embedding) - log prior)

p_text is a 7-class logistic regression on the EmbeddingGemma 2 embedding of the text (models/text/symptom_head_v1.json,
written by notebooks/export_symptom_head.py). The text only shifts the image prediction: with no text the result is
the image prediction unchanged, and every photo check (blur, skin, not-a-lesion, out-of-distribution) stays on the image.

Measured on the 2,114 test images (documentation/TEXT_FUSION.md): photo only 75.4 %; with a handwritten Urdu
description 79.8 %, English 81.0 %; with a typical generated description 75.4 %, a vague one 73.6 %, a description of
the wrong condition 72.9 %.
"""
import json

import numpy as np

MAX_TEXT_CHARS = 2000


def log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


class SymptomHead:
    def __init__(self, path, class_names):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d["classes"] != list(class_names):
            raise ValueError(f"{path} was fitted for classes {d['classes']}, the skin model has {list(class_names)}")
        self.version = d["version"]
        self.lam = float(d["lambda"])
        self.weight = np.asarray(d["weight"], np.float64)      # (7, 768)
        self.bias = np.asarray(d["bias"], np.float64)          # (7,)
        self.log_prior = np.asarray(d["log_prior"], np.float64)

    def shift(self, embedding):
        """lambda * (log p_text - log prior) for one L2-normalised text embedding."""
        return self.lam * (log_softmax(self.weight @ np.asarray(embedding, np.float64) + self.bias) - self.log_prior)

    def fuse(self, image_logits, embedding):
        """Fused class probabilities from the 7 disease logits and the text embedding."""
        z = log_softmax(image_logits) + self.shift(embedding)
        p = np.exp(z - z.max())
        return p / p.sum()


def clean_text(text):
    """The symptom text as the encoder should see it, or None when there is none."""
    if text is None:
        return None
    text = " ".join(str(text).split())[:MAX_TEXT_CHARS]
    return text or None
