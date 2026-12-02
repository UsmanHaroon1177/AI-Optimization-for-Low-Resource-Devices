"""Step 1 of the Gemma text-fusion plan: which text encoder understands Urdu symptom descriptions best, per MB?

Each encoder embeds data/symptom_text/urdu_symptoms_v0.tsv (fit / test / roman sets). The test sentences describe the
same conditions in DIFFERENT words from the fit sentences (e.g. کھجلی instead of خارش), so a score here measures meaning,
not keyword overlap. Two read-outs, both on frozen embeddings:
  - logreg:   logistic regression fitted on the fit set (C picked by cross-validation on the fit set only)
  - centroid: cosine to each condition's mean fit embedding (no training at all)
plus CPU encode latency (batch 1, median) and process RSS after loading.

Run one encoder per process so RSS is clean:
    python notebooks/bakeoff_text_encoders.py --encoder eg2
    python notebooks/bakeoff_text_encoders.py --summary
Results: models/text_bakeoff/<encoder>.json (+ translations for clip_nllb). CPU only by default (--device cuda to speed up).
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "symptom_text" / "urdu_symptoms_v0.tsv"
OUT = ROOT / "models" / "text_bakeoff"
CLASSES = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]

# name -> (hf id, kind, note). kind decides how text becomes one vector.
ENCODERS = {
    "eg2": ("google/embeddinggemma-2", "st_eg2", "EmbeddingGemma 2, text encoder only (270M), Classification prompt"),
    "eg1": ("google/embeddinggemma-300m", "st_eg1", "EmbeddingGemma 1 (300M), classification prompt [gated]"),
    "e5small": ("intfloat/multilingual-e5-small", "st_e5", "multilingual-e5-small (118M), non-Gemma reference"),
    "gemma3_1b": ("google/gemma-3-1b-it", "llm_mean", "Gemma 3 1B, mean-pooled last hidden state [gated]"),
    "gemma2_2b": ("google/gemma-2-2b-it", "llm_mean", "Gemma 2 2B, mean-pooled last hidden state [gated]"),
    "gemma4_e2b": ("google/gemma-4-E2B-it", "llm_mean", "Gemma 4 E2B, mean-pooled last hidden state (10 GB download)"),
    "clip_nllb": ("facebook/nllb-200-distilled-600M", "clip_nllb",
                  "Branch B baseline: NLLB-600M Urdu->English, then CLIP ViT-B/32 text tower"),
}


def load_rows():
    rows = []
    with open(DATA, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if line.strip():
                rows.append(dict(zip(header, line.rstrip("\n").split("\t"))))
    return rows


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def build_encoder(name, device):
    """Returns (encode(list[str]) -> np.ndarray, n_params, extra_info)."""
    hf_id, kind, _ = ENCODERS[name]
    import torch

    if kind.startswith("st_"):
        from sentence_transformers import SentenceTransformer

        kw = {}
        if kind == "st_eg2":  # load the text tower only (see the model card, "Selective Encoder Loading")
            kw["config_kwargs"] = {"vision_config": None, "audio_config": None}
        model = SentenceTransformer(hf_id, device=device, model_kwargs={"torch_dtype": torch.float32}, **kw)
        n_params = sum(p.numel() for p in model.parameters())
        if kind == "st_e5":
            enc = lambda xs: model.encode([f"query: {x}" for x in xs], normalize_embeddings=True)
        else:  # both EmbeddingGemmas: symmetric classification prompt, "task: classification | query: {content}"
            prompt = "Classification" if "Classification" in (model.prompts or {}) else None
            if prompt is None:
                enc = lambda xs: model.encode([f"task: classification | query: {x}" for x in xs],
                                              normalize_embeddings=True)
            else:
                enc = lambda xs: model.encode(xs, prompt_name=prompt, normalize_embeddings=True)
        return enc, n_params, {}

    if kind == "llm_mean":
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id, torch_dtype=torch.float32).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())

        @torch.no_grad()
        def enc(xs):
            out = []
            for x in xs:
                t = tok(x, return_tensors="pt").to(device)
                h = model(**t, output_hidden_states=True).hidden_states[-1][0]  # (tokens, dim)
                v = h[1:].mean(0) if h.shape[0] > 1 else h[0]  # skip BOS
                out.append(torch.nn.functional.normalize(v, dim=0).float().cpu().numpy())
            return np.stack(out)

        return enc, n_params, {}

    if kind == "clip_nllb":
        import open_clip
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        mt_tok = AutoTokenizer.from_pretrained(hf_id, src_lang="urd_Arab")
        mt = AutoModelForSeq2SeqLM.from_pretrained(hf_id).to(device).eval()
        clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        clip_model = clip_model.to(device).eval()
        clip_tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
        text_params = sum(p.numel() for n, p in clip_model.named_parameters() if not n.startswith("visual"))
        n_params = sum(p.numel() for p in mt.parameters()) + text_params
        eng = mt_tok.convert_tokens_to_ids("eng_Latn")
        translations = {}

        @torch.no_grad()
        def enc(xs):
            en = []
            for x in xs:
                if any("؀" <= ch <= "ۿ" for ch in x):  # Urdu script -> translate
                    t = mt_tok(x, return_tensors="pt").to(device)
                    y = mt.generate(**t, forced_bos_token_id=eng, max_new_tokens=96, num_beams=4)
                    en.append(mt_tok.batch_decode(y, skip_special_tokens=True)[0])
                else:  # Roman Urdu: NLLB has no Latin-script Urdu, so it goes to CLIP as is (what B did without M2M100)
                    en.append(x)
                translations[x] = en[-1]
            e = clip_model.encode_text(clip_tok(en).to(device)).float()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

        return enc, n_params, {"translations": translations}

    raise ValueError(kind)


def evaluate(emb, rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    y = np.array([CLASSES.index(r["condition"]) for r in rows])
    sets = np.array([r["set"] for r in rows])
    fit, test, roman = sets == "fit", sets == "test", sets == "roman"

    grid = GridSearchCV(LogisticRegression(max_iter=5000), {"C": [0.1, 0.3, 1, 3, 10, 30, 100]},
                        cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="accuracy")
    grid.fit(emb[fit], y[fit])
    clf = grid.best_estimator_

    centroids = np.stack([emb[fit & (y == k)].mean(0) for k in range(len(CLASSES))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    def scores(mask):
        p_lr = clf.predict(emb[mask])
        p_c = (emb[mask] @ centroids.T).argmax(1)
        yt = y[mask]
        rng = np.random.default_rng(0)
        boot = [np.mean(p_lr[i] == yt[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(2000))]
        return {
            "n": int(mask.sum()),
            "logreg_acc": round(100 * float(np.mean(p_lr == yt)), 1),
            "logreg_acc_ci95": [round(100 * float(np.percentile(boot, q)), 1) for q in (2.5, 97.5)],
            "logreg_macro_f1": round(100 * f1_score(yt, p_lr, average="macro"), 1),
            "centroid_acc": round(100 * float(np.mean(p_c == yt)), 1),
            "errors_logreg": [f"{rows[i]['id']}:{CLASSES[yt[j]]}->{CLASSES[p_lr[j]]}"
                              for j, i in enumerate(np.where(mask)[0]) if p_lr[j] != yt[j]],
        }

    return {"best_C": grid.best_params_["C"], "test": scores(test), "roman": scores(roman)}


def run(name, device):
    rows = load_rows()
    import torch, transformers, sentence_transformers  # noqa: F401  (library import cost is common to all; exclude it)
    if device == "cuda":
        torch.zeros(1, device="cuda")
    rss0 = rss_mb()
    t0 = time.perf_counter()
    enc, n_params, extra = build_encoder(name, device)
    load_s = time.perf_counter() - t0
    texts = [r["text"] for r in rows]
    emb = np.asarray(enc(texts), dtype=np.float32)
    rss_loaded = rss_mb()
    lat = []
    for x in [r["text"] for r in rows if r["set"] == "test"][:20]:
        t = time.perf_counter()
        enc([x])
        lat.append(1000 * (time.perf_counter() - t))
    res = {
        "encoder": name, "hf_id": ENCODERS[name][0], "note": ENCODERS[name][2], "device": device,
        "params_M": round(n_params / 1e6, 1), "dim": int(emb.shape[1]),
        "rss_after_load_MB": round(rss_loaded), "rss_delta_MB": round(rss_loaded - rss0),
        "load_s": round(load_s, 1), "encode_ms_median": round(statistics.median(lat), 1),
        **evaluate(emb, rows),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if extra.get("translations"):
        (OUT / f"{name}_translations.json").write_text(
            json.dumps(extra["translations"], ensure_ascii=False, indent=2), encoding="utf-8")
    t, r = res["test"], res["roman"]
    print(f"{name}: {res['params_M']}M params, RSS +{res['rss_delta_MB']} MB, {res['encode_ms_median']} ms/sentence | "
          f"test logreg {t['logreg_acc']}% {t['logreg_acc_ci95']} centroid {t['centroid_acc']}% | "
          f"roman logreg {r['logreg_acc']}% centroid {r['centroid_acc']}%")


def summary():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json")) if "_translations" not in p.name]
    rows.sort(key=lambda r: r["params_M"])
    print("| Encoder | Params | RAM after load | ms / sentence (CPU) | Urdu test, logreg [95% CI] | Urdu test, centroid "
          "| Roman Urdu, logreg | Roman Urdu, centroid |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        t, ro = r["test"], r["roman"]
        print(f"| {r['encoder']} | {r['params_M']}M | {r['rss_delta_MB']} MB | {r['encode_ms_median']} | "
              f"{t['logreg_acc']} [{t['logreg_acc_ci95'][0]}-{t['logreg_acc_ci95'][1]}] | {t['centroid_acc']} | "
              f"{ro['logreg_acc']} | {ro['centroid_acc']} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=list(ENCODERS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    summary() if a.summary else run(a.encoder, a.device)
