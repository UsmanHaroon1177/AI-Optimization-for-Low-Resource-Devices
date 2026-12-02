"""Design D3 (Gemini's proposal): ONE EmbeddingGemma 2 embedding of the photo and the symptom text together.

Input format as proposed:  "task: classification | query: <|image|> Patient reported symptoms: {text}"
with "none provided" when there is no text. Embeds, for the given text level (blend):
  train: 2 descriptions per image (first two generated variants) + "none provided"
  val:   held-out matched description + "none provided"            (early stopping)
  test:  matched, vague, mismatched, handwritten + "none provided"  (the evaluation conditions)
Writes models/fusion_text/eg2_interleaved_blend<b><labels>.npz: emb (float16), img (row index into the split's CSV),
split, kind. Resumable per split. About 8 embeddings/s on the RTX 4060 (the image dominates).
    python notebooks/embed_interleaved.py --blend 0.50 --labels _v2 [--limit 20]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "symptom_text" / "generated"
OUT = ROOT / "models" / "fusion_text"
TEMPLATE = "task: classification | query: <|image|> Patient reported symptoms: {}"
NONE = "none provided"


def items_for(split, recs):
    out = []  # (row index, kind, text)
    for i, r in enumerate(recs):
        v = {x["kind"]: x["text"] for x in r["variants"]}
        if split == "train":
            out += [(i, "fit", r["variants"][0]["text"]), (i, "fit", r["variants"][1]["text"]), (i, "empty", NONE)]
        elif split == "val":
            out += [(i, "matched", v["matched"]), (i, "empty", NONE)]
        else:
            out += [(i, k, v[k]) for k in ("matched", "vague", "mismatched", "handwritten")] + [(i, "empty", NONE)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default="0.50")
    ap.add_argument("--labels", default="_v2")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images per split")
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float32  # never fp16
    m = SentenceTransformer("google/embeddinggemma-2", device=dev, model_kwargs={"torch_dtype": dtype},
                            config_kwargs={"audio_config": None})
    gdir = GEN / f"blend_{float(a.blend):.2f}{a.labels}"
    tag = f"eg2_interleaved_blend{float(a.blend):.2f}{a.labels}{'_limit' if a.limit else ''}"
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {}
    for split in ("train", "val", "test"):
        part = OUT / f"{tag}_{split}.npz"
        if part.exists():
            parts[split] = dict(np.load(part, allow_pickle=True))
            continue
        recs = [json.loads(l) for l in open(gdir / f"{split}.jsonl", encoding="utf-8")]
        if a.limit:
            recs = recs[:a.limit]
        items = items_for(split, recs)
        t0, embs = time.time(), []
        for j in range(0, len(items), 16):
            batch = items[j:j + 16]
            inputs = [{"text": TEMPLATE.format(t),
                       "image": [Image.open(os.path.normpath(ROOT / "notebooks" / recs[i]["image_path"])).convert("RGB")]}
                      for i, _, t in batch]
            embs.append(m.encode(inputs, normalize_embeddings=True, convert_to_numpy=True))
            if j % 1600 == 0:
                print(f"  {split}: {j}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        parts[split] = {"emb": np.concatenate(embs).astype(np.float16), "img": np.array([i for i, _, _ in items]),
                        "kind": np.array([k for _, k, _ in items])}
        np.savez(part, **parts[split])
        print(f"{split}: {len(items)} embeddings in {time.time() - t0:.0f}s", flush=True)
    print("done:", {s: len(p["img"]) for s, p in parts.items()})


if __name__ == "__main__":
    main()
