"""Text-fusion comparison (designs D0-D3), as pre-registered in .bench/pipeline/PREREGISTRATION.md.

D0  image only: the student's own logits.
D1  residual head on [student 512-d feature, EG2 text embedding]: logits = student logits + has_text * MLP(x).
    The last layer starts at zero and empty text adds nothing, so with no text D1 is exactly D0.
D2  as D1 with the EG2 image embedding added to x.
D4  late fusion (amendment 2): log p_student + lambda * (log p_text - log prior), text model on the train split.
D3  Gemini's design: MLP 768-256-7 on ONE EG2 embedding of image + text (embed_interleaved.py), "none provided"
    when there is no text.
TEXT  (for interpretation only) the same MLP on the EG2 text embedding alone.

D1/D2/TEXT are fitted on the VALIDATION images (the student never trained on them) with their train-pool descriptions
(fit_variants), 30 % of draws with no text; settings by 5-fold CV inside val, scored on the held-fold images' held-out-wording text. D3 is fitted on the train split
(its encoder never saw these images), early-stopped on val. 3 seeds. All scored on test with held-out wording.

    python notebooks/train_fusion.py --cache models/fusion_cache_v2_selected --labels _v2
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "symptom_text" / "generated"
TXT = ROOT / "models" / "fusion_text"
CLASSES = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]
KINDS = ["empty", "vague", "matched", "handwritten", "mismatched"]
BLENDS = ["0.00", "0.30", "0.50", "0.70"]
PRIMARY = "0.50"
SEEDS = [0, 1, 2]
P_EMPTY = 0.3
GRID = {"hidden": [64, 256], "wd": [1e-3, 1e-1], "epochs": [10, 30, 60]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Residual(nn.Module):
    def __init__(self, d_in, hidden, residual=True):
        super().__init__()
        self.residual = residual
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.Hardswish(), nn.Dropout(0.3), nn.Linear(hidden, 7))
        if residual:
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, base, has_text):
        h = self.mlp(x)
        return base + has_text[:, None] * h if self.residual else h


def metrics(logits, y):
    p = logits.argmax(1)
    top3 = np.mean([yy in row for yy, row in zip(y, np.argsort(-logits, 1)[:, :3])])
    return {"acc": round(100 * float(np.mean(p == y)), 2), "macro_f1": round(100 * f1_score(y, p, average="macro"), 2),
            "top3": round(100 * float(top3), 2),
            "recall": {c: round(100 * r, 1) for c, r in zip(CLASSES, recall_score(y, p, average=None, labels=range(7),
                                                                                  zero_division=0))}}


def load_split(cache, split):
    z = np.load(cache / f"{split}_image.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def text_lookup(labels):
    z = np.load(TXT / f"eg2_text{labels}.npz", allow_pickle=True)
    return dict(zip(z["texts"], z["emb"].astype(np.float32)))


def recs(blend, labels, split):
    return [json.loads(l) for l in open(GEN / f"blend_{blend}{labels}" / f"{split}.jsonl", encoding="utf-8")]


def feats(design, d, idx, temb):
    parts = [d["student_feat_std"][idx], temb]
    if design == "D2":
        parts.append(d["eg2_image"][idx])
    if design == "TEXT":
        parts = [temb]
    return np.concatenate(parts, 1).astype(np.float32)


def fit_head(design, d, fit_texts, cfg, seed, T):
    """d: image arrays for the fitting images; fit_texts: per image list of fit_variants texts."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = len(d["labels"])
    d_in = feats(design, d, np.arange(1), np.zeros((1, 768), np.float32)).shape[1]
    model = Residual(d_in, cfg["hidden"], residual=design != "TEXT").to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    base_all = torch.tensor(d["student_logits"][:, :7], dtype=torch.float32, device=DEV)
    y_all = torch.tensor(d["labels"], device=DEV)
    for _ in range(cfg["epochs"]):
        pick = [rng.integers(len(t)) for t in fit_texts]
        temb = np.stack([T[fit_texts[i][pick[i]]] for i in range(n)])
        has = (rng.random(n) >= P_EMPTY if design != "TEXT" else np.ones(n, bool)).astype(np.float32)
        x = torch.tensor(feats(design, d, np.arange(n), temb), device=DEV)
        hs = torch.tensor(has, device=DEV)
        model.train()
        for b in torch.randperm(n, device=DEV).split(128):
            loss = F.cross_entropy(model(x[b], base_all[b], hs[b]), y_all[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, design, d, temb, has):
    x = torch.tensor(feats(design, d, np.arange(len(d["labels"])), temb), device=DEV)
    base = torch.tensor(d["student_logits"][:, :7], dtype=torch.float32, device=DEV)
    return model(x, base, torch.tensor(has.astype(np.float32), device=DEV)).cpu().numpy()


def subset(d, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(d["labels"]) else v) for k, v in d.items()}


def choose_cfg(design, val, val_fit, val_recs, T):
    """5-fold CV inside val. Held-fold images are scored with their HELD-OUT-wording descriptions (matched and
    handwritten), not train-pool ones: scoring on train-pool wording rewards memorising phrasings (found 2026-12-02:
    the freer the fit, the worse on new wording)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    best, best_score = None, -1
    for h, wd, ep in itertools.product(GRID["hidden"], GRID["wd"], GRID["epochs"]):
        cfg = {"hidden": h, "wd": wd, "epochs": ep}
        accs = []
        for tr, te in skf.split(np.zeros(len(val["labels"])), val["labels"]):
            m = fit_head(design, subset(val, tr), [val_fit[i] for i in tr], cfg, 0, T)
            dte = subset(val, te)
            for kind in ("matched", "handwritten"):
                temb = np.stack([T[next(v["text"] for v in val_recs[i]["variants"] if v["kind"] == kind)] for i in te])
                lo = predict(m, design, dte, temb, np.ones(len(te), bool))
                accs.append(np.mean(lo.argmax(1) == dte["labels"]))
        score = float(np.mean(accs))
        if score > best_score:
            best, best_score = cfg, score
    return best, round(100 * best_score, 2)


def eval_kinds(model, design, test, test_recs, T):
    out = {}
    for kind in KINDS:
        if kind == "empty":
            temb, has = np.zeros((len(test_recs), 768), np.float32), np.zeros(len(test_recs), bool)
            if design == "TEXT":
                continue
        else:
            texts = [next(v["text"] for v in r["variants"] if v["kind"] == kind) for r in test_recs]
            temb, has = np.stack([T[t] for t in texts]), np.ones(len(texts), bool)
        out[kind] = metrics(predict(model, design, test, temb, has), test["labels"])
    return out


def run_d3(blend, labels, seeds):
    tag = f"eg2_interleaved_blend{float(blend):.2f}{labels}"
    sp = {s: dict(np.load(TXT / f"{tag}_{s}.npz", allow_pickle=True)) for s in ("train", "val", "test")}
    lab = {s: np.array([r["label"] for r in recs(blend, labels, s)]) for s in sp}
    res = []
    for seed in seeds:
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(768, 256), nn.Hardswish(), nn.Dropout(0.3), nn.Linear(256, 7)).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        X = torch.tensor(sp["train"]["emb"].astype(np.float32), device=DEV)
        Y = torch.tensor(lab["train"][sp["train"]["img"]], device=DEV)
        Xv = torch.tensor(sp["val"]["emb"].astype(np.float32), device=DEV)
        Yv = torch.tensor(lab["val"][sp["val"]["img"]], device=DEV)
        best, bad, state = 1e9, 0, None
        for _ in range(200):
            m.train()
            for b in torch.randperm(len(X), device=DEV).split(256):
                loss = F.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = F.cross_entropy(m(Xv), Yv).item()
            if vl < best - 1e-4:
                best, bad, state = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
        m.load_state_dict(state); m.eval()
        out = {}
        with torch.no_grad():
            for kind in KINDS:
                sel = sp["test"]["kind"] == kind
                lo = m(torch.tensor(sp["test"]["emb"][sel].astype(np.float32), device=DEV)).cpu().numpy()
                out[kind] = metrics(lo, lab["test"][sp["test"]["img"][sel]])
        if seed == seeds[0]:
            sel = sp["test"]["kind"] == "matched"
            with torch.no_grad():
                pm = m(torch.tensor(sp["test"]["emb"][sel].astype(np.float32), device=DEV)).argmax(1).cpu().numpy()
            order = np.argsort(sp["test"]["img"][sel])
            p_matched = pm[order]
        res.append(out)
    return res, p_matched


def predict_kinds(model, design, d, recs_, T):
    """Per kind, the predicted classes (for the paired bootstrap)."""
    out = {}
    for kind in ("matched", "handwritten"):
        texts = [next(v["text"] for v in r["variants"] if v["kind"] == kind) for r in recs_]
        out[kind] = predict(model, design, d, np.stack([T[t] for t in texts]), np.ones(len(texts), bool)).argmax(1)
    return out


def boot_gain(pred, pred0, y, n=2000, seed=0):
    """95 % paired-bootstrap CI of accuracy(pred) - accuracy(pred0) over test images."""
    rng = np.random.default_rng(seed)
    a, b = (pred == y).astype(float), (pred0 == y).astype(float)
    g = [np.mean(a[i] - b[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [round(100 * float(np.percentile(g, q)), 2) for q in (2.5, 97.5)]


def run_late(blend, labels, val, test, T):
    """D4 late fusion: log p_student + lambda * (log p_text - log prior); text model trained on the TRAIN split."""
    from sklearn.linear_model import LogisticRegression

    tr = recs(blend, labels, "train")
    X = np.stack([T[v["text"]] for r in tr for v in r["variants"]])
    y = np.array([r["label"] for r in tr for _ in r["variants"]])
    prior = np.log(np.bincount(y, minlength=7) / len(y))
    vr, te = recs(blend, labels, "val"), recs(blend, labels, "test")

    def text_lp(clf, rs, kind):
        return clf.predict_log_proba(np.stack([T[next(v["text"] for v in r["variants"] if v["kind"] == kind)] for r in rs]))

    def log_softmax(z):
        z = z - z.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))

    lp_val = log_softmax(val["student_logits"][:, :7])
    best = None
    for C in (0.01, 0.1, 1.0):
        clf = LogisticRegression(max_iter=5000, C=C).fit(X, y)
        tv = {k: text_lp(clf, vr, k) - prior for k in ("matched", "handwritten", "vague")}
        for lam in np.linspace(0, 2, 21):
            score = np.mean([np.mean((lp_val + lam * tv[k]).argmax(1) == val["labels"]) for k in tv])
            if best is None or score > best[0]:
                best = (score, C, float(lam), clf)
    score, C, lam, clf = best
    lp_test = log_softmax(test["student_logits"][:, :7])
    out, preds = {}, {}
    for kind in KINDS:
        if kind == "empty":
            lo = lp_test
        else:
            lo = lp_test + lam * (text_lp(clf, te, kind) - prior)
        out[kind] = metrics(lo, test["labels"])
        preds[kind] = lo.argmax(1)
    return {"C": C, "lambda": round(lam, 2), "val_score": round(100 * score, 2)}, out, preds


def mean_sd(runs, kind, key="acc"):
    v = [r[kind][key] for r in runs if kind in r]
    return (round(float(np.mean(v)), 2), round(float(np.std(v)), 2)) if v else (None, None)


def verdict(d0, runs, design, ci=None):
    """Pre-registered ship criterion at the primary text level (amendment 2: CI of the matched gain must exclude 0)."""
    e, _ = mean_sd(runs, "empty"); m, msd = mean_sd(runs, "matched"); v, _ = mean_sd(runs, "vague")
    h, _ = mean_sd(runs, "handwritten"); mm, _ = mean_sd(runs, "mismatched")
    gain = m - d0
    checks = {
        "1 empty == D0" + (" (within 0.5)" if design == "D3" else ""): abs(e - d0) <= (0.5 if design == "D3" else 0.01),
        "2 matched >= D0 + 2.0, sd < gain/2, bootstrap CI excludes 0": gain >= 2.0 and msd < gain / 2
                                                                       and ci is not None and ci[0] > 0,
        "3 vague within +-1.0 of D0": abs(v - d0) <= 1.0,
        "4 handwritten above D0": h > d0,
        "5 mismatched not > 15 below D0": mm >= d0 - 15,
    }
    return {"passes": all(checks.values()), "checks": checks, "matched_gain": round(gain, 2), "matched_gain_ci95": ci}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="dir with {train,val,test}_image.npz for the chosen student")
    ap.add_argument("--labels", default="_v2")
    ap.add_argument("--out", default="")
    ap.add_argument("--quick", action="store_true", help="smoke test: one blend, one seed, tiny grid")
    a = ap.parse_args()
    global GRID, SEEDS, BLENDS
    if a.quick:
        GRID, SEEDS, BLENDS = {"hidden": [128], "wd": [1e-4], "epochs": [5]}, [0], [PRIMARY]
    cache = ROOT / a.cache
    out_dir = ROOT / (a.out or f"models/fusion_results/{cache.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    T = text_lookup(a.labels)
    val, test = load_split(cache, "val"), load_split(cache, "test")
    mu, sd = val["student_feat"].mean(0), val["student_feat"].std(0) + 1e-6
    for d in (val, test):
        d["student_feat_std"] = (d["student_feat"] - mu) / sd
    d0 = metrics(test["student_logits"][:, :7], test["labels"])
    d0_pred = test["student_logits"][:, :7].argmax(1)
    results = {"cache": str(cache), "labels": a.labels, "D0": d0, "blends": {}}
    print(f"D0 image only: test acc {d0['acc']}  macro-F1 {d0['macro_f1']}", flush=True)
    for blend in BLENDS:
        vr, tr_ = recs(blend, a.labels, "val"), recs(blend, a.labels, "test")
        assert [r["image_path"] for r in vr] == list(val["paths"]) and [r["image_path"] for r in tr_] == list(test["paths"])
        val_fit = [[v["text"] for v in r["fit_variants"]] for r in vr]
        results["blends"][blend] = {}
        for design in ("TEXT", "D1", "D2"):
            cfg, cv = choose_cfg(design, val, val_fit, vr, T)
            models_ = [fit_head(design, val, val_fit, cfg, s, T) for s in SEEDS]
            runs = [eval_kinds(m_, design, test, tr_, T) for m_ in models_]
            entry = {"cfg": cfg, "cv_acc": cv, "runs": runs,
                     "summary": {k: mean_sd(runs, k) for k in KINDS}}
            if design != "TEXT":
                pk = predict_kinds(models_[0], design, test, tr_, T)
                ci = boot_gain(pk["matched"], d0_pred, test["labels"])
                entry["handwritten_gain_ci95"] = boot_gain(pk["handwritten"], d0_pred, test["labels"])
                entry["verdict"] = verdict(d0["acc"], runs, design, ci)
            results["blends"][blend][design] = entry
            print(f"blend {blend} {design}: cfg {cfg} cv {cv} | " +
                  " ".join(f"{k} {entry['summary'][k][0]}" for k in KINDS if entry["summary"][k][0] is not None), flush=True)
        info, out, preds = run_late(blend, a.labels, val, test, T)
        ci = boot_gain(preds["matched"], d0_pred, test["labels"])
        results["blends"][blend]["D4"] = {"cfg": info, "runs": [out] * len(SEEDS), "deterministic": True,
                                          "summary": {k: mean_sd([out], k) for k in KINDS},
                                          "handwritten_gain_ci95": boot_gain(preds["handwritten"], d0_pred, test["labels"]),
                                          "verdict": verdict(d0["acc"], [out], "D4", ci)}
        print(f"blend {blend} D4: {info} | " + " ".join(f"{k} {out[k]['acc']}" for k in KINDS) + f" | matched gain CI {ci}",
              flush=True)
        if blend == PRIMARY and (TXT / f"eg2_interleaved_blend{float(blend):.2f}{a.labels}_test.npz").exists():
            runs, p3 = run_d3(blend, a.labels, SEEDS)
            ci = boot_gain(p3, d0_pred, test["labels"])
            results["blends"][blend]["D3"] = {"runs": runs, "summary": {k: mean_sd(runs, k) for k in KINDS},
                                              "verdict": verdict(d0["acc"], runs, "D3", ci)}
            print(f"blend {blend} D3: " + " ".join(f"{k} {mean_sd(runs, k)[0]}" for k in KINDS), flush=True)
        json.dump(results, open(out_dir / "results.json", "w", encoding="utf-8"), indent=1)

    prim = results["blends"].get(PRIMARY, {})
    passing = [(dz, prim[dz]["summary"]["matched"][0]) for dz in ("D1", "D4", "D2", "D3")
               if dz in prim and prim[dz]["verdict"]["passes"]]
    winner = None
    if passing:
        top = max(m for _, m in passing)
        winner = next(dz for dz, m in passing if m >= top - 0.5)  # cheapest within 0.5 pt (D1 < D4 < D2 < D3)
    results["winner"] = winner
    json.dump(results, open(out_dir / "results.json", "w", encoding="utf-8"), indent=1)
    write_md(results, out_dir / "RESULTS.md")
    print(f"winner at primary level {PRIMARY}: {winner}")


def write_md(r, path):
    L = ["# Text-fusion results", "", f"Student features: `{r['cache']}` | labels `{r['labels']}` | "
         f"D0 (image only) test accuracy **{r['D0']['acc']} %**, macro-F1 {r['D0']['macro_f1']}", "",
         "Test accuracy, 3-seed mean (sd). Text conditions: empty, vague, matched (held-out wording), handwritten "
         "(sentences not from the generator), mismatched (another condition's description).", ""]
    for blend, ds in r["blends"].items():
        L += [f"## Text level (blend) {blend}" + (" - primary" if blend == PRIMARY else ""), "",
              "| Design | " + " | ".join(KINDS) + " | ship criterion |", "|---|" + "---|" * (len(KINDS) + 1)]
        for dz, e in ds.items():
            cells = [f"{e['summary'][k][0]} ({e['summary'][k][1]})" if e["summary"][k][0] is not None else "-"
                     for k in KINDS]
            v = e.get("verdict")
            ci = f" CI {v['matched_gain_ci95']}" if v and v.get("matched_gain_ci95") else ""
            L.append(f"| {dz} | " + " | ".join(cells) + f" | {'PASS' if v and v['passes'] else ('fail' if v else 'n/a')}{ci} |")
        L.append("")
    L += [f"**Winner at the primary level:** {r.get('winner') or 'none - nothing ships to /predict'}", ""]
    if PRIMARY in r["blends"]:
        for dz, e in r["blends"][PRIMARY].items():
            if "verdict" in e:
                L.append(f"- {dz}: " + "; ".join(f"{k}: {'yes' if ok else 'NO'}" for k, ok in e["verdict"]["checks"].items()))
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
