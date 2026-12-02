"""Step 3 of the Gemma text-fusion plan: cache the image-side features of every clean-split image once, so the fusion
heads (and their seeds) train in minutes instead of re-running two vision models every epoch.

Per split (.bench/labels/{train,val,test}_clean.csv) it writes models/fusion_cache/<split>_image.npz with:
  student_feat  (N, 512)  shipped MobileNetV3 student, the 512-d vector after classifier[0] + Hardswish
                          (the input of its last Linear layer: what branch B's fusion head consumed)
  student_logits (N, 8)   its 7 disease logits + the not-a-lesion logit
  eg2_image     (N, 768)  EmbeddingGemma 2 image embedding, classification prompt, L2-normalised
  labels, paths
Then a quick read-out: logistic regression fitted on train, scored on test, for each image representation. That
answers "can EmbeddingGemma 2's own image embedding classify these conditions as well as the student?" (Gemini's
design makes EG2 the diagnosing model; the October CLIP linear probe got 61.5%).

TF32 is switched off: on this RTX 4060 it flips borderline images (74.54% vs 74.67% on CPU for the shipped model).
    python notebooks/cache_fusion_features.py            # both models
    python notebooks/cache_fusion_features.py --only student
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / ".bench" / "labels"
OUT = ROOT / "models" / "fusion_cache"
STUDENT = ROOT / "inference" / "models" / "student_clean_res320_s2_notlesion_v2.pth"
SPLITS = ["train", "val", "test"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rows_of(split, suffix=""):
    with open(LABELS / f"{split}_clean{suffix}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def img_path(r):
    return os.path.normpath(ROOT / "notebooks" / r["image_path"])


def student_features(rows, ckpt=STUDENT):
    from torchvision import models, transforms

    m = models.mobilenet_v3_large(weights=None)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    m.classifier = nn.Sequential(nn.Linear(960, 512), nn.Hardswish(), nn.Dropout(0.3),
                                 nn.Linear(512, sd["classifier.3.weight"].shape[0]))  # 7 or 8 outputs
    m.load_state_dict(sd)
    m = m.to(DEV).eval()
    tf = transforms.Compose([transforms.Resize((320, 320)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats, logits = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            x = torch.stack([tf(Image.open(img_path(r)).convert("RGB")) for r in rows[i:i + 64]]).to(DEV)
            h = torch.flatten(m.avgpool(m.features(x)), 1)
            f = m.classifier[1](m.classifier[0](h))
            feats.append(f.cpu().numpy())
            logits.append(m.classifier[3](f).cpu().numpy())
    return np.concatenate(feats).astype(np.float32), np.concatenate(logits).astype(np.float32)


_eg2 = None


def eg2_image(rows):
    global _eg2
    from sentence_transformers import SentenceTransformer

    if _eg2 is None:
        dtype = torch.bfloat16 if DEV == "cuda" and torch.cuda.is_bf16_supported() else torch.float32  # never fp16
        _eg2 = SentenceTransformer("google/embeddinggemma-2", device=DEV, model_kwargs={"torch_dtype": dtype},
                                   config_kwargs={"audio_config": None})
    out = []
    for i in range(0, len(rows), 16):
        batch = [{"text": "task: classification | query: <|image|>", "image": [Image.open(img_path(r)).convert("RGB")]}
                 for r in rows[i:i + 16]]
        out.append(_eg2.encode(batch, normalize_embeddings=True, convert_to_numpy=True))
    return np.concatenate(out).astype(np.float32)


def probe(cache):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    res = {}
    tr, te = cache["train"], cache["test"]
    res["student_own_head_test_acc"] = round(100 * float(np.mean(te["student_logits"][:, :7].argmax(1) == te["labels"])), 2)
    for key in ("student_feat", "eg2_image"):
        if key not in tr:
            continue
        sc = StandardScaler().fit(tr[key])
        clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(tr[key]), tr["labels"])
        res[f"{key}_logreg_test_acc"] = round(100 * clf.score(sc.transform(te[key]), te["labels"]), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["student", "eg2"])
    ap.add_argument("--student", default=str(STUDENT), help="student checkpoint (7 or 8 outputs)")
    ap.add_argument("--labels", default="", help="label-file suffix, e.g. _v2")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--eg2-from", default="", help="cache dir whose eg2_image rows are reused by image path")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse = {}
    if a.eg2_from:
        for sp in SPLITS:
            z = np.load(Path(a.eg2_from) / f"{sp}_image.npz", allow_pickle=True)
            if "eg2_image" in z:
                reuse.update(zip(z["paths"], z["eg2_image"]))
    cache = {}
    for split in SPLITS:
        rows = rows_of(split, a.labels)
        f = out_dir / f"{split}_image.npz"
        d = dict(np.load(f, allow_pickle=True)) if f.exists() else {}
        d["labels"] = np.array([int(r["numeric_label"]) for r in rows])
        d["paths"] = np.array([r["image_path"] for r in rows])
        t0 = time.time()
        if a.only in (None, "student"):
            d["student_feat"], d["student_logits"] = student_features(rows, a.student)
        if a.only in (None, "eg2"):
            if reuse and all(r["image_path"] in reuse for r in rows):
                d["eg2_image"] = np.stack([reuse[r["image_path"]] for r in rows]).astype(np.float32)
            else:
                d["eg2_image"] = eg2_image(rows)
        np.savez(f, **d)
        cache[split] = d
        print(f"{split}: {len(rows)} images in {time.time() - t0:.0f}s -> {sorted(k for k in d if k not in ('paths',))}",
              flush=True)
    res = probe(cache)
    (out_dir / "image_probe.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
