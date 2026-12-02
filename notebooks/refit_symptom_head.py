"""Refit the symptom-text model on descriptions that also name conditions (generator "name" facets) and compare it
with the shipped one, by the rule in .bench/pipeline/PREREG_NAMES.md (written before this ran).

Selection is the same as train_fusion.run_late (C and lambda on VALIDATION only). Both heads are then scored on the
same 2,114 test images with: the new generator's held-out matched / vague / mismatched text, the old handwritten set
(urdu_symptoms_v0.tsv; also used in validation, so not clean), and the new clean handwritten set
(handwritten_v1.tsv, 84 sentences in Urdu, Roman Urdu and English, never used for choosing). The handwritten sets go
through the production ONNX encoder.

    python notebooks/refit_symptom_head.py      # -> models/fusion_results/names_refit.json (+ symptom_head_v2.json if it passes)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_fusion import CLASSES, load_split, recs, text_lookup  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
TEXT = ROOT / "inference" / "models" / "text"
CACHE = ROOT / "models" / "fusion_cache_v2_selected"
BLEND, LABELS = "0.50", "_v2_names"


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class Head:
    def __init__(self, W, b, prior, lam):
        self.W, self.b, self.prior, self.lam = (np.asarray(W, np.float64), np.asarray(b, np.float64),
                                                np.asarray(prior, np.float64), float(lam))

    def fused(self, lp_img, E):
        return lp_img + self.lam * (log_softmax(E @ self.W.T + self.b) - self.prior)


def acc(lo, y):
    return round(100 * float(np.mean(lo.argmax(1) == y)), 2)


def main():
    T = text_lookup(LABELS)
    tr = recs(BLEND, LABELS, "train")
    X = np.stack([T[v["text"]] for r in tr for v in r["variants"]])
    y = np.array([r["label"] for r in tr for _ in r["variants"]])
    prior = np.log(np.bincount(y, minlength=7) / len(y))

    val, test = load_split(CACHE, "val"), load_split(CACHE, "test")
    vr, te = recs(BLEND, LABELS, "val"), recs(BLEND, LABELS, "test")
    lp_val, lp_test = log_softmax(val["student_logits"][:, :7]), log_softmax(test["student_logits"][:, :7])

    def kind_emb(rs, kind):
        return np.stack([T[next(v["text"] for v in r["variants"] if v["kind"] == kind)] for r in rs])

    vk = {k: kind_emb(vr, k) for k in ("matched", "handwritten", "vague")}
    best = None
    for C in (0.01, 0.1, 1.0):
        clf = LogisticRegression(max_iter=5000, C=C).fit(X, y)
        for lam in np.linspace(0, 2, 21):
            h = Head(clf.coef_, clf.intercept_, prior, lam)
            score = np.mean([np.mean(h.fused(lp_val, vk[k]).argmax(1) == val["labels"]) for k in vk])
            if best is None or score > best[0]:
                best = (score, C, round(float(lam), 2), h)
    val_score, C, lam, new = best
    print(f"selected on val: C {C}, lambda {lam}, val score {100 * val_score:.2f}")

    old_d = json.load(open(TEXT / "symptom_head_v1.json", encoding="utf-8"))
    old = Head(old_d["weight"], old_d["bias"], old_d["log_prior"], old_d["lambda"])

    yt = test["labels"]
    rep = {"image_only": acc(lp_test, yt), "selected": {"C": C, "lambda": lam, "val_score": round(100 * val_score, 2)}}
    for kind in ("matched", "vague", "mismatched", "handwritten"):
        E = kind_emb(te, kind)
        rep[kind if kind != "handwritten" else "handwritten_v0"] = {"old": acc(old.fused(lp_test, E), yt),
                                                                    "new": acc(new.fused(lp_test, E), yt)}

    from text_encoder import TextEncoder
    enc = TextEncoder(str(TEXT / "embeddinggemma-2-en-ur"))
    hv1 = list(csv.DictReader(open(ROOT / "data/symptom_text/handwritten_v1.tsv", encoding="utf-8"), delimiter="\t"))
    emb = dict(zip([r["text"] for r in hv1], enc.encode([r["text"] for r in hv1])))
    for script in ("all", "ur", "roman", "en"):
        pool = {c: [r["text"] for r in hv1 if r["condition"] == c and script in ("all", r["script"])] for c in CLASSES}
        rng = np.random.default_rng(0)
        E = np.stack([emb[pool[CLASSES[k]][rng.integers(len(pool[CLASSES[k]]))]] for k in yt])
        rep[f"handwritten_v1_{script}"] = {"old": acc(old.fused(lp_test, E), yt), "new": acc(new.fused(lp_test, E), yt)}
    # the sentences alone (undecided photo): how often the text model names the right condition
    for name, h in (("old", old), ("new", new)):
        E = np.stack([emb[r["text"]] for r in hv1])
        lab = np.array([CLASSES.index(r["condition"]) for r in hv1])
        rep.setdefault("text_alone_v1_84", {})[name] = acc(E @ h.W.T + h.b, lab)

    r = rep
    checks = {
        "1 handwritten v1: new > old": r["handwritten_v1_all"]["new"] > r["handwritten_v1_all"]["old"],
        "2 vague: new >= old - 0.5": r["vague"]["new"] >= r["vague"]["old"] - 0.5,
        "3 matched: new >= old - 0.5": r["matched"]["new"] >= r["matched"]["old"] - 0.5,
        "4 mismatched: new >= old - 1.0": r["mismatched"]["new"] >= r["mismatched"]["old"] - 1.0,
    }
    rep["checks"], rep["passes"] = checks, all(checks.values())
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    out = ROOT / "models" / "fusion_results" / "names_refit.json"
    json.dump(rep, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if rep["passes"]:
        path = TEXT / "symptom_head_v2.json"
        json.dump({"version": "symptom-head-v2", "classes": CLASSES, "lambda": lam, "C": C,
                   "weight": new.W.round(6).tolist(), "bias": new.b.round(6).tolist(),
                   "log_prior": prior.round(6).tolist(),
                   "encoder": "embeddinggemma-2-en-ur (inference/build_text_encoder.py)",
                   "trained_on": f"generated descriptions with condition names, train split, blend {BLEND}, labels _v2",
                   "test_report": rep}, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"passes: wrote {path}")
    else:
        print("does not pass: symptom_head_v1 stays")


if __name__ == "__main__":
    main()
