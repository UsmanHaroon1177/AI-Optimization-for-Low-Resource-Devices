"""Apply the pre-registered student-selection rule (.bench/pipeline/PREREGISTRATION.md, section 1).

Reads models/dualkd_v2{A,B,C}_s{0,1,2}_results.json. Arm choice uses mean VALIDATION accuracy only:
  B if mean val(B) >= mean val(A) + 0.5; else C if mean val(C) >= mean val(A) - 0.3; else A.
Seed: best validation accuracy within the chosen arm. The new student is adopted only if that seed's val accuracy
beats the shipped student's on the same val set. Writes .bench/pipeline/student_choice.json and STUDENT_RESULTS.md.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / ".bench" / "pipeline"
ARMS = {"A": "B3 + CLIP (today's recipe)", "B": "B3 + CLIP + EmbeddingGemma 2", "C": "B3 + EmbeddingGemma 2 (no CLIP)"}
CLASSES = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]


def load(arm):
    out = []
    for s in (0, 1, 2):
        p = ROOT / "models" / f"dualkd_v2{arm}_s{s}_results.json"
        if p.exists():
            r = json.load(open(p, encoding="utf-8"))
            r["_ckpt"] = f"models/student_large_clip_dualkd_v2{arm}_s{s}.pth"
            out.append(r)
    return out


def ms(v):
    return round(float(np.mean(v)), 2), round(float(np.std(v)), 2)


def main():
    runs = {a: load(a) for a in ARMS}
    missing = {a: 3 - len(r) for a, r in runs.items() if len(r) < 3}
    stats = {}
    for a, rs in runs.items():
        if not rs:
            continue
        stats[a] = {"n": len(rs), "val_acc": ms([r["val"]["accuracy"] for r in rs]),
                    "test_acc": ms([r["test"]["accuracy"] for r in rs]),
                    "test_top3": ms([r["test"]["top3_accuracy"] for r in rs]),
                    "test_macro_f1": ms([r["test"]["macro_f1"] for r in rs]),
                    "test_recall": {c: ms([100 * r["test"]["per_class"][c]["recall"] for r in rs])[0] for c in CLASSES}}
    va = {a: s["val_acc"][0] for a, s in stats.items()}
    if "A" not in va:
        raise SystemExit("arm A has no finished runs")
    if va.get("B", -1) >= va["A"] + 0.5:
        arm, why = "B", f"mean val B {va['B']} >= A {va['A']} + 0.5"
    elif va.get("C", -1) >= va["A"] - 0.3:
        arm, why = "C", f"mean val C {va['C']} >= A {va['A']} - 0.3 (CLIP dropped at no measured cost)"
    else:
        arm, why = "A", f"neither B (+0.5) nor C (-0.3) rule met: A {va['A']}, B {va.get('B')}, C {va.get('C')}"
    best = max(runs[arm], key=lambda r: r["val"]["accuracy"])
    z = np.load(ROOT / "models" / "fusion_cache_v2_shipped" / "val_image.npz", allow_pickle=True)
    shipped_val = round(100 * float(np.mean(z["student_logits"][:, :7].argmax(1) == z["labels"])), 2)
    adopted = best["val"]["accuracy"] > shipped_val
    choice = {"arm": arm, "arm_rule": why, "run": best["run"], "seed": best["seed"], "ckpt": best["_ckpt"],
              "val_acc": best["val"]["accuracy"], "test_acc": best["test"]["accuracy"],
              "shipped_val_acc_v2": shipped_val, "adopted": adopted, "missing_runs": missing, "arms": stats}
    PIPE.mkdir(parents=True, exist_ok=True)
    json.dump(choice, open(PIPE / "student_choice.json", "w", encoding="utf-8"), indent=1)
    L = ["# Student retrain on corrected labels (v2)", "",
         "3 seeds per arm, 320 px, test v2 (2,114 images). Shipped student on test v2: 74.08 %.", "",
         "| Arm | Teachers | Val acc | Test acc | Top-3 | Macro-F1 | Seb Derm recall | Psoriasis recall |",
         "|---|---|---|---|---|---|---|---|"]
    for a, s in stats.items():
        L.append(f"| {a} | {ARMS[a]} | {s['val_acc'][0]} +- {s['val_acc'][1]} | {s['test_acc'][0]} +- {s['test_acc'][1]} | "
                 f"{s['test_top3'][0]} | {s['test_macro_f1'][0]} | {s['test_recall']['Seborrheic Dermatitis']} | "
                 f"{s['test_recall']['Psoriasis']} |")
    L += ["", f"**Chosen arm:** {arm} ({why}). **Seed:** {best['seed']} (val {best['val']['accuracy']} %, test "
              f"{best['test']['accuracy']} %).",
          f"**Adopted over the shipped student:** {'yes' if adopted else 'no'} (shipped val accuracy on v2: {shipped_val} %)."]
    if missing:
        L.append(f"Missing runs (failed or unfinished): {missing}")
    (PIPE / "STUDENT_RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
