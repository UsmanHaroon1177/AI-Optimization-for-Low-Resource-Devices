"""Embed every unique symptom description once with EmbeddingGemma 2's text encoder (classification prompt).

Reads data/symptom_text/generated/blend_*<labels>/{train,val,test}.jsonl (variants and fit_variants) and writes
models/fusion_text/eg2_text<labels>.npz with `texts` (unique strings) and `emb` (L2-normalised, float16).
The vocabulary-pruned English+Urdu model gives bit-identical embeddings on this text (prune_eg2_vocab.py), so the
full model is used here.
    python notebooks/embed_texts.py --labels _v2 [--limit 200]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "symptom_text" / "generated"
OUT = ROOT / "models" / "fusion_text"
PROMPT = "task: classification | query: "


def collect(labels):
    texts = set()
    for d in sorted(GEN.glob(f"blend_*{labels}")):
        if labels == "" and d.name.count("_") > 1:
            continue
        for split in ("train", "val", "test"):
            for line in open(d / f"{split}.jsonl", encoding="utf-8"):
                rec = json.loads(line)
                for v in rec["variants"] + rec.get("fit_variants", []):
                    texts.add(v["text"])
    return sorted(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="_v2")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    texts = collect(a.labels)
    if a.limit:
        texts = texts[:a.limit]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float32  # never fp16
    m = SentenceTransformer("google/embeddinggemma-2", device=dev, model_kwargs={"torch_dtype": dtype},
                            config_kwargs={"vision_config": None, "audio_config": None})
    t0 = time.time()
    emb = m.encode([PROMPT + t for t in texts], batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"eg2_text{a.labels}{'_limit' if a.limit else ''}.npz"
    np.savez(out, texts=np.array(texts, dtype=object), emb=emb.astype(np.float16))
    print(f"{len(texts)} unique texts embedded in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
