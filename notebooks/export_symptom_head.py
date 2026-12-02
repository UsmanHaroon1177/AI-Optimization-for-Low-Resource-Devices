"""Export the symptom-text model the server combines with the skin model (late fusion, design D4 in
documentation/TEXT_FUSION.md) and check it through the production text encoder.

    fused log p = log_softmax(image logits) + lambda * (log p_text(symptom text) - log prior)

p_text is a logistic regression on EmbeddingGemma 2 embeddings of the TRAIN split's generated descriptions
(blend 0.5, labels v2); C and lambda are the values train_fusion.py chose on validation (C 1.0, lambda 1.0).
Without text the image prediction is unchanged.

Checks: (1) the exported weights reproduce train_fusion.py's D4 test numbers on the cached embeddings; (2) the
production ONNX encoder (inference/text_encoder.py) gives the same answers on the handwritten Urdu sentences, and how
it does on their English translations (english_handwritten_v0.tsv; nothing was fitted on English).

    python notebooks/export_symptom_head.py     # -> inference/models/text/symptom_head_v1.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_fusion import CLASSES, load_split, recs, text_lookup  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
OUT = ROOT / "inference" / "models" / "text" / "symptom_head_v1.json"
ENCODER = ROOT / "inference" / "models" / "text" / "embeddinggemma-2-en-ur"
CACHE = ROOT / "models" / "fusion_cache_v2_selected"
BLEND, LABELS, C, LAM = "0.50", "_v2", 1.0, 1.0


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def main():
    T = text_lookup(LABELS)
    tr = recs(BLEND, LABELS, "train")
    X = np.stack([T[v["text"]] for r in tr for v in r["variants"]])
    y = np.array([r["label"] for r in tr for _ in r["variants"]])
    prior = np.log(np.bincount(y, minlength=7) / len(y))
    clf = LogisticRegression(max_iter=5000, C=C).fit(X, y)
    W, b = clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32)

    def text_lp(E):
        return log_softmax(E @ W.T + b)

    test = load_split(CACHE, "test")
    lp_img = log_softmax(test["student_logits"][:, :7])
    yt = test["labels"]
    te = recs(BLEND, LABELS, "test")
    report = {"image_only": round(100 * float(np.mean(lp_img.argmax(1) == yt)), 2)}
    for kind in ("matched", "vague", "handwritten", "mismatched"):
        E = np.stack([T[next(v["text"] for v in r["variants"] if v["kind"] == kind)] for r in te])
        report[kind] = round(100 * float(np.mean((lp_img + LAM * (text_lp(E) - prior)).argmax(1) == yt)), 2)
    print("cached embeddings (should equal train_fusion D4 at blend 0.50):", report)

    # production encoder: same handwritten draws as the test records, then their English translations
    from text_encoder import TextEncoder
    enc = TextEncoder(str(ENCODER))
    hand = [next(v["text"] for v in r["variants"] if v["kind"] == "handwritten") for r in te]
    uniq = sorted(set(hand))
    emb = {t: e for t, e in zip(uniq, enc.encode(uniq))}
    lo = lp_img + LAM * (text_lp(np.stack([emb[t] for t in hand])) - prior)
    report["handwritten_onnx"] = round(100 * float(np.mean(lo.argmax(1) == yt)), 2)

    import csv
    ur = {row["id"]: row for row in csv.DictReader(open(ROOT / "data/symptom_text/urdu_symptoms_v0.tsv",
                                                         encoding="utf-8"), delimiter="\t")}
    en = {row["id"]: row for row in csv.DictReader(open(ROOT / "data/symptom_text/english_handwritten_v0.tsv",
                                                         encoding="utf-8"), delimiter="\t")}
    ur2en = {ur[i]["text"]: en[i]["text"] for i in en}
    en_hand = [ur2en[t] for t in hand]
    en_uniq = sorted(set(en_hand))
    en_emb = {t: e for t, e in zip(en_uniq, enc.encode(en_uniq))}
    lo = lp_img + LAM * (text_lp(np.stack([en_emb[t] for t in en_hand])) - prior)
    report["english_handwritten_onnx"] = round(100 * float(np.mean(lo.argmax(1) == yt)), 2)
    for name, E, texts in [("urdu", emb, uniq), ("english", en_emb, en_uniq)]:
        lab = {t: CLASSES.index((ur if name == "urdu" else en)[i]["condition"])
               for i in en for t in [ur[i]["text"] if name == "urdu" else en[i]["text"]]}
        acc = np.mean([text_lp(E[t][None]).argmax() == lab[t] for t in texts])
        report[f"text_only_{name}_56"] = round(100 * float(acc), 1)
    print("production encoder:", report)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"version": "symptom-head-v1", "classes": CLASSES, "lambda": LAM, "C": C,
               "weight": W.round(6).tolist(), "bias": b.round(6).tolist(), "log_prior": prior.round(6).tolist(),
               "encoder": "embeddinggemma-2-en-ur (inference/build_text_encoder.py)",
               "trained_on": f"generated descriptions, train split, blend {BLEND}, labels {LABELS}",
               "test_report": report}, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
