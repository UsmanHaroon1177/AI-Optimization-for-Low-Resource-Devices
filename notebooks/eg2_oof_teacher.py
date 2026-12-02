"""EmbeddingGemma 2 as a distillation teacher: out-of-fold soft targets for every training image.

A linear probe on EG2's (frozen) image embedding is fitted 5 times, each time without one fifth of the training images,
and predicts that fifth. Every training image therefore gets probabilities from a probe that never saw it - genuinely
soft targets (mean top probability ~0.8), unlike an in-sample teacher that is near one-hot on its own training images.
Zero-shot EG2 (29.9% on test) was not used: it carries the same kind of signal as CLIP zero-shot (27%).

Embeddings come from models/fusion_cache/<split>_image.npz (cache_fusion_features.py), matched by image path, so a new
label version (e.g. *_clean_v2.csv) needs no new GPU pass.
    python notebooks/eg2_oof_teacher.py --train-csv .bench/labels/train_clean_v2.csv --out models/eg2_oof_train_v2.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]


def eg2_lookup():
    lut = {}
    for split in ("train", "val", "test"):
        z = np.load(ROOT / "models" / "fusion_cache" / f"{split}_image.npz", allow_pickle=True)
        lut.update(zip(z["paths"], z["eg2_image"]))
    return lut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / a.train_csv)
    lut = eg2_lookup()
    X = np.stack([lut[p] for p in df.image_path])
    y = df.unified_label.map(CLASSES.index).values
    probs = np.zeros((len(df), len(CLASSES)), dtype=np.float32)
    for tr, te in StratifiedKFold(a.folds, shuffle=True, random_state=0).split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X[tr]), y[tr])
        probs[te] = clf.predict_proba(sc.transform(X[te]))
    acc = 100 * np.mean(probs.argmax(1) == y)
    np.savez(ROOT / a.out, paths=df.image_path.values, probs=probs)
    print(f"EG2 out-of-fold teacher: {len(df)} train images, OOF accuracy {acc:.1f}%, "
          f"mean top prob {probs.max(1).mean():.2f} -> {a.out}")


if __name__ == "__main__":
    main()
