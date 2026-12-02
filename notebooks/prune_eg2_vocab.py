"""Option 1 of the "English + Urdu EmbeddingGemma 2" idea: shrink the text model to the vocabulary our users need.

EmbeddingGemma 2's text side is 271M parameters, and 134M of them are the token-embedding table (262,144 tokens x 512).
Most of those tokens serve other languages. This script keeps only the tokens that English, Urdu and Roman Urdu use,
builds a genuinely smaller BPE tokenizer + embedding table (a normal model folder, no runtime tricks), and measures
what changed on text that was NOT used to choose the vocabulary.

Kept tokens = special/added tokens + byte-fallback tokens + every token containing Urdu/Arabic script + tokens seen at
least --min-count times when tokenizing the selection corpora (wikitext-103 train shard 0; first 100 MB of
Roman-Urdu-Parl's urdu.txt and roman-urdu.txt, with every test/validation sentence removed) + tokens in our own
symptom text and prompts; then closed under BPE merges (a kept token's merge parents are kept, so BPE still reaches it).
Tokens outside the set are still encodable: BPE stops at smaller pieces, or falls back to bytes.

Held-out checks: wikitext-103 test, Roman-Urdu-Parl test (Urdu + Roman), all our symptom sentences.
  - same_tokens: share of texts whose token sequence is unchanged (then the embedding is bit-identical)
  - cosine: original vs pruned embedding (1.0 = identical)
  - the Urdu symptom bake-off re-run with the pruned model

    python notebooks/prune_eg2_vocab.py --min-count 1 5 20     # report per threshold
    python notebooks/prune_eg2_vocab.py --min-count 5 --save   # also write models/embeddinggemma-2-en-ur-text/
"""
import argparse
import copy
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CORP = ROOT / "data" / "raw" / "corpora"
SYM = ROOT / "data" / "symptom_text"
OUT = ROOT / "models" / "embeddinggemma-2-en-ur-text"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
URDU_RE = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
PROMPTS = ["task: classification | query: ", "task: search result | query: ", "title: none | text: ",
           "task: sentence similarity | query: ", "task: clustering | query: "]


def read_lines(path, limit):
    out = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(line)
            if len(out) >= limit:
                break
    return out


def corpora(n_lines):
    held = pd.concat([pd.read_csv(CORP / "rup_test.csv"), pd.read_csv(CORP / "rup_val.csv")])
    held_ur, held_ro = set(held["Urdu text"].astype(str)), set(held["Roman-Urdu text"].astype(str))
    sel_ur = [x for x in read_lines(CORP / "rup_urdu_head.txt", n_lines) if x not in held_ur]
    sel_ro = [x for x in read_lines(CORP / "rup_roman_head.txt", n_lines) if x not in held_ro]
    wiki = pd.read_parquet(CORP / "wiki_train0.parquet")["text"]
    sel_en = [x.strip() for x in wiki if len(x.strip()) > 20][:n_lines]
    test = pd.read_csv(CORP / "rup_test.csv").sample(2000, random_state=0)
    wtest = [x.strip() for x in pd.read_parquet(CORP / "wiki_test.parquet")["text"] if len(x.strip()) > 20]
    ours = []
    for line in open(SYM / "phrases.tsv", encoding="utf-8").read().splitlines()[1:]:
        ours.append(line.split("\t")[-1])
    for line in open(SYM / "urdu_symptoms_v0.tsv", encoding="utf-8").read().splitlines()[1:]:
        ours.append(line.split("\t")[-1])
    gen = []
    for line in open(SYM / "generated" / "blend_0.00" / "test.jsonl", encoding="utf-8"):
        gen += [v["text"] for v in json.loads(line)["variants"]]
    held_out = {"english (wikitext test)": wtest[:2000],
                "urdu (Roman-Urdu-Parl test)": test["Urdu text"].astype(str).tolist(),
                "roman urdu (Roman-Urdu-Parl test)": test["Roman-Urdu text"].astype(str).tolist(),
                "our symptom text (generated test)": sorted(set(gen))[:3000]}
    return sel_en, sel_ur, sel_ro, ours, held_out


def count_tokens(tok, texts, bs=2000):
    c = Counter()
    for i in range(0, len(texts), bs):
        for ids in tok(texts[i:i + bs], add_special_tokens=False)["input_ids"]:
            c.update(ids)
    return c


def build_kept(tok, tj, counts, min_count, must_texts):
    vocab = tj["model"]["vocab"]
    id2tok = {i: t for t, i in vocab.items()}
    keep = set()
    for t, i in vocab.items():
        if t.startswith("<0x") and t.endswith(">"):       # byte fallback
            keep.add(t)
        elif re.fullmatch(r"<[^<>]+>|\[[^\[\]]+\]", t):    # <pad>, <eos>, <unused..>, [multimodal] ...
            keep.add(t)
        elif URDU_RE.search(t):
            keep.add(t)
        elif len(t) == 1 or t == "▁":                # single characters / the space marker
            keep.add(t)
    for a in tj.get("added_tokens", []):
        keep.add(a["content"])
    for i, n in counts.items():
        if n >= min_count and i in id2tok:
            keep.add(id2tok[i])
    for ids in tok(must_texts, add_special_tokens=False)["input_ids"]:
        keep.update(id2tok[i] for i in ids if i in id2tok)
    merges = [m.split(" ", 1) if isinstance(m, str) else m for m in tj["model"]["merges"]]
    changed = True
    while changed:  # merge closure: BPE can only produce a kept token if its parents exist
        changed = False
        for a, b in merges:
            if a + b in keep and (a not in keep or b not in keep):
                keep.update((a, b))
                changed = True
    return keep, merges


def prune_tokenizer_json(tj, keep, merges):
    vocab = tj["model"]["vocab"]
    old_ids = sorted(vocab[t] for t in keep if t in vocab)
    new_id = {o: n for n, o in enumerate(old_ids)}
    id2tok = {i: t for t, i in vocab.items()}
    nj = copy.deepcopy(tj)
    nj["model"]["vocab"] = {id2tok[o]: new_id[o] for o in old_ids}
    kept_merges = [(a, b) for a, b in merges if a in keep and b in keep and a + b in keep]
    nj["model"]["merges"] = [[a, b] for a, b in kept_merges] if not isinstance(tj["model"]["merges"][0], str) \
        else [f"{a} {b}" for a, b in kept_merges]
    for a in nj.get("added_tokens", []):
        a["id"] = new_id[a["id"]]
    for p in ("post_processor",):  # remap ids referenced by the post-processor (e.g. <bos>)
        if nj.get(p):
            def remap(o):
                if isinstance(o, dict):
                    return {k: ([new_id[x] for x in v] if k == "ids" else remap(v)) for k, v in o.items()}
                if isinstance(o, list):
                    return [remap(x) for x in o]
                return o
            nj[p] = remap(nj[p])
    return nj, old_ids


def embedder(model_dir=None, old_ids=None):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("google/embeddinggemma-2", device=DEV, model_kwargs={"torch_dtype": torch.float32},
                            config_kwargs={"vision_config": None, "audio_config": None})
    if old_ids is not None:
        emb = m[0].auto_model.model.language_model.embed_tokens if hasattr(m[0].auto_model, "model") else None
        if emb is None:
            emb = [mod for n, mod in m.named_modules() if n.endswith("embed_tokens")][0]
        with torch.no_grad():
            emb.weight = torch.nn.Parameter(emb.weight[torch.tensor(old_ids)].clone())
        emb.num_embeddings = len(old_ids)
    return m


def encode(m, tok, texts, bs=64):
    """Our own tokenize -> SentenceTransformer forward, so original and pruned models go through the same path."""
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
            feats = m({"input_ids": enc["input_ids"].to(DEV), "attention_mask": enc["attention_mask"].to(DEV)})
            e = feats["sentence_embedding"]
            out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--lines", type=int, default=300_000, help="lines per selection corpus")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tok = AutoTokenizer.from_pretrained("google/embeddinggemma-2")
    tj = json.load(open(hf_hub_download("google/embeddinggemma-2", "tokenizer.json"), encoding="utf-8"))
    sel_en, sel_ur, sel_ro, ours, held = corpora(a.lines)
    print(f"selection corpora: en {len(sel_en)}, ur {len(sel_ur)}, roman {len(sel_ro)} lines; held-out "
          + ", ".join(f"{k} {len(v)}" for k, v in held.items()), flush=True)
    counts = count_tokens(tok, sel_en) + count_tokens(tok, sel_ur) + count_tokens(tok, sel_ro)
    must = ours + PROMPTS

    base = embedder()
    # sanity: our manual path must reproduce SentenceTransformer.encode exactly
    probe = [PROMPTS[0] + x for x in ours[:16]]
    d = np.abs(encode(base, tok, probe) - base.encode(probe, normalize_embeddings=True)).max()
    print(f"manual encode vs SentenceTransformer.encode: max abs diff {d:.2e}", flush=True)
    ref = {k: encode(base, tok, [PROMPTS[0] + x for x in v]) for k, v in held.items()}
    n_total = sum(p.numel() for p in base.parameters())

    results = []
    for mc in a.min_count:
        keep, merges = build_kept(tok, tj, counts, mc, must)
        nj, old_ids = prune_tokenizer_json(tj, keep, merges)
        ptok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(nj)),
                                       bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
        ptok.padding_side = tok.padding_side
        pm = embedder(old_ids=old_ids)
        n_params = sum(p.numel() for p in pm.parameters())
        row = {"min_count": mc, "vocab": len(old_ids), "params_M": round(n_params / 1e6, 1),
               "saved_M": round((n_total - n_params) / 1e6, 1)}
        for k, v in held.items():
            texts = [PROMPTS[0] + x for x in v]
            same = np.mean([tok(t)["input_ids"] == [old_ids[i] for i in ptok(t)["input_ids"]] for t in texts])
            cos = np.sum(ref[k] * encode(pm, ptok, texts), axis=1)
            row[k] = {"same_tokens_%": round(100 * same, 2), "cos_mean": round(float(cos.mean()), 5),
                      "cos_min": round(float(cos.min()), 4)}
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if a.save and mc == a.min_count[-1]:
            OUT.mkdir(parents=True, exist_ok=True)
            pm.save(str(OUT))
            json.dump(nj, open(OUT / "tokenizer.json", "w", encoding="utf-8"), ensure_ascii=False)
            json.dump({"source": "google/embeddinggemma-2", "min_count": mc, "kept_old_ids": old_ids},
                      open(OUT / "vocab_prune.json", "w"))
            print(f"saved pruned model to {OUT}")
    (ROOT / "models" / "text_bakeoff").mkdir(parents=True, exist_ok=True)
    json.dump(results, open(ROOT / "models" / "text_bakeoff" / "vocab_prune.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
