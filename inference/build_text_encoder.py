"""Build the English + Urdu EmbeddingGemma 2 text encoder used for symptom text (no PyTorch needed).

Downloads Google's official 8-bit ONNX text model (onnx-community/embeddinggemma-2-ONNX, Apache 2.0) and keeps only
the vocabulary rows English, Urdu and Roman Urdu use (models/text/eg2_en_ur_kept_ids.npy, chosen by
notebooks/prune_eg2_vocab.py: 146,119 of 262,144 tokens). The table is block-quantized per row
(GatherBlockQuantized), so slicing rows of the weights, scales and zero points keeps Google's quantization unchanged.
The tokenizer is pruned to the same tokens (BPE merges kept only when both parts and the result are kept; anything
else still encodes, in smaller pieces or bytes).

Measured (prune_eg2_vocab.py): Urdu and our symptom text tokenize identically, so their embeddings are unchanged;
English and Roman Urdu: cosine 0.9999 on average. Text parameters 271M -> 212M.

    python build_text_encoder.py            # -> models/text/embeddinggemma-2-en-ur/
    python build_text_encoder.py --out ../client/public/models/symptom-text-v1 --head models/text/symptom_head_v1.json
                                            # the phone's copy (served by the PWA), with the text model as head.json
"""
import argparse
import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = "onnx-community/embeddinggemma-2-ONNX"
KEPT = HERE / "models" / "text" / "eg2_en_ur_kept_ids.npy"
OUT = HERE / "models" / "text" / "embeddinggemma-2-en-ur"
PROMPT = "task: classification | query: "


def prune_tokenizer(tj, kept_ids):
    vocab = tj["model"]["vocab"]
    id2tok = {i: t for t, i in vocab.items()}
    keep = {id2tok[i] for i in kept_ids}
    new_id = {int(o): n for n, o in enumerate(kept_ids)}
    nj = copy.deepcopy(tj)
    nj["model"]["vocab"] = {id2tok[int(o)]: n for n, o in enumerate(kept_ids)}
    merges = [m.split(" ", 1) if isinstance(m, str) else m for m in tj["model"]["merges"]]
    kept = [(a, b) for a, b in merges if a in keep and b in keep and a + b in keep]
    nj["model"]["merges"] = [f"{a} {b}" for a, b in kept] if isinstance(tj["model"]["merges"][0], str) \
        else [[a, b] for a, b in kept]
    for t in nj.get("added_tokens", []):
        t["id"] = new_id[t["id"]]

    def remap(o):
        if isinstance(o, dict):
            return {k: ([new_id[x] for x in v] if k == "ids" else remap(v)) for k, v in o.items()}
        if isinstance(o, list):
            return [remap(x) for x in o]
        return o

    if nj.get("post_processor"):
        nj["post_processor"] = remap(nj["post_processor"])
    return nj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--revision", default="main")
    ap.add_argument("--head", help="also copy this symptom-text model JSON into the folder as head.json (PWA)")
    a = ap.parse_args()
    import onnx
    from huggingface_hub import HfApi, hf_hub_download
    from onnx import numpy_helper

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rev = HfApi().model_info(REPO, revision=a.revision).sha
    dl = out / "_download"  # real files: the HF cache uses symlinks, which onnx refuses for external data
    files = {f: hf_hub_download(REPO, f, revision=rev, local_dir=str(dl)) for f in
             ["onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data", "tokenizer.json", "config.json"]}
    kept = np.load(KEPT).astype(np.int64)

    m = onnx.load(files["onnx/model_quantized.onnx"], load_external_data=True)
    n_vocab = None
    for t in m.graph.initializer:
        if t.dims and t.dims[0] == 262144:
            arr = numpy_helper.to_array(t)
            t.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(arr[kept]), t.name))
            n_vocab = len(kept)
    if n_vocab is None:
        raise SystemExit("no vocabulary-sized initializer found; the upstream model layout changed")
    onnx.save(m, str(out / "model_quantized.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
              location="model_quantized.onnx_data", size_threshold=1024)

    tj = json.load(open(files["tokenizer.json"], encoding="utf-8"))
    json.dump(prune_tokenizer(tj, kept.tolist()), open(out / "tokenizer.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    shutil.copy(files["config.json"], out / "config.json")
    json.dump({"source": REPO, "revision": rev, "vocab_kept": n_vocab, "vocab_original": 262144,
               "prompt": PROMPT, "dim": 768, "note": "8-bit, English+Urdu vocabulary; see build_text_encoder.py"},
              open(out / "meta.json", "w", encoding="utf-8"), indent=1)
    shutil.rmtree(dl, ignore_errors=True)
    if a.head:
        shutil.copy(a.head, out / "head.json")
    # onnx writes the external-data file owner-only (0600); the service may run as another user (the Docker image
    # does), so make every file readable
    for f in os.listdir(out):
        os.chmod(out / f, 0o644)
    size = sum(os.path.getsize(out / f) for f in os.listdir(out)) / 2**20
    print(f"built {out} ({n_vocab} tokens, {size:.0f} MB, upstream revision {rev[:10]})")


if __name__ == "__main__":
    main()
