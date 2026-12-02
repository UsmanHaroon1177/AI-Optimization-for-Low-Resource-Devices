"""Simulated patients answer the symptom step's tap-to-add questions (client/src/components/screening): each question is
answered with the textbook facet profile of the image's true condition (facet_probs.csv, blend 0), in the app's English
or Urdu sentences, and the result is scored with the shipped text model on the 2,114 test images.
An optimistic estimate: real patients answer less consistently than the textbook profile.

    python notebooks/eval_symptom_chips.py
"""
import csv, json, sys
import numpy as np
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + "/inference"); sys.path.insert(0, ROOT + "/notebooks")
from text_encoder import TextEncoder
from train_fusion import load_split
from pathlib import Path
C = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]
P = {r["facet"]: np.array([float(r[c]) for c in C]) for r in csv.DictReader(open(ROOT + "/data/symptom_text/facet_probs.csv", encoding="utf-8"))}
Q = {"where": {"face": "loc_face_cheeks", "scalp": "loc_scalp", "hands": "loc_hands", "feet": "loc_feet", "groin": "loc_groin_waist", "elbowsKnees": "loc_elbows_knees", "body": "loc_chest_back"},
     "itch": {"itchLot": "itch_severe", "itchLittle": "itch_mild", "itchNo": "no_itch"},
     "look": {"red": "redness", "white": "white_patches", "dark": "dark_patches", "scaly": "scales_silver", "ring": "ring_shape", "blisters": "blisters_oozing"},
     "since": {"days": "recent_onset", "months": "long_term_flares", "childhood": "childhood_onset"},
     "trigger": {"newProduct": "contact_trigger", "sun": "sun_worse", "heatSweat": "sweat_heat_worse", "winter": "winter_worse"},
     "others": {"homeToo": "household_spread", "family": "family_history"}}
head = json.load(open(ROOT + "/inference/models/text/symptom_head_v1.json", encoding="utf-8"))
W, b, prior, lam = np.array(head["weight"]), np.array(head["bias"]), np.array(head["log_prior"]), head["lambda"]
def ls(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
test = load_split(Path(ROOT + "/models/fusion_cache_v2_selected"), "test"); y = test["labels"]; lp = ls(test["student_logits"][:, :7])
enc = TextEncoder(ROOT + "/inference/models/text/embeddinggemma-2-en-ur")
print("photo only", round(100 * np.mean(lp.argmax(1) == y), 2))
for lang in ("en", "ur"):
    S = json.load(open(ROOT + f"/client/src/i18n/{lang}.json", encoding="utf-8"))["symptomPrompts"]["s"]
    rng = np.random.default_rng(0)
    texts = []
    for k in y:
        parts = []
        for q, opts in Q.items():
            p = np.array([P[f][k] for f in opts.values()])
            if rng.random() < min(1.0, p.sum()):
                parts.append(S[list(opts)[rng.choice(len(p), p=p / p.sum())]])
        texts.append(" ".join(parts))
    uniq = sorted(set(t for t in texts if t)); emb = dict(zip(uniq, enc.encode(uniq)))
    E = np.stack([emb.get(t, np.zeros(768)) for t in texts]); has = np.array([bool(t) for t in texts])
    lo = lp + lam * (ls(E @ W.T + b) - prior) * has[:, None]
    print(f"{lang}: chips {round(100*np.mean(lo.argmax(1)==y),2)} | answered {has.mean():.0%} | mean answers {np.mean([t.count('.')+t.count('۔') for t in texts]):.1f}")
    print("   per class", {C[k][:8]: round(100*float(np.mean(lo.argmax(1)[y==k]==k)),1) for k in range(7)})
    print("   e.g.", [t for t in texts[:2]])
