"""Synthetic patient symptom descriptions for training and evaluating the EmbeddingGemma 2 text-fusion head.

There is no real dataset of (skin photo, what the patient said, diagnosis), so text is generated per image from its
label. The design avoids the two flaws that made branch B's 95% meaningless (3 fixed sentences per class, and a test
sentence that also appeared in training):

* Overlap, not templates. A description is built from 1-3 symptom "facets" (itching, scaling, ring shape, triggers,
  history, ...) plus an optional body location, each drawn with probability P(facet | condition) from facet_probs.csv.
  Itching occurs for Eczema, Tinea, Contact Dermatitis and some Psoriasis, so the text narrows the diagnosis without
  giving it away; the image still has to do work.
* Disjoint wording. phrases.tsv has a "train" and a "heldout" pool per facet with different vocabulary (e.g. خارش vs
  کھجلی). Train texts use only the train pool; val and test only the heldout pool, so the fusion head is scored on
  phrasings it never saw.
* No-information inputs. A share of descriptions is VAGUE ("ڈاکٹر صاحب یہ دیکھ لیں۔"); "empty" text is applied by the
  trainer (text dropout), and the head must then reproduce the image-only result.
* Script mix. Voice notes arrive as Urdu script (Whisper); typed notes may be Roman Urdu: ROMAN_P of descriptions.

Output: data/symptom_text/generated/blend_<b>/<split>.jsonl, one line per image (--blend b, see Generator):
  {"image_path", "label", "variants": [{"kind", "script", "text", "facets"}]}
  train: N_TRAIN variants (kind "matched" or "vague"), resampled per epoch by the trainer.
  val/test: fixed set of evaluation kinds -
    matched      heldout-pool description of the image's own label
    vague        no clinical information
    mismatched   heldout-pool description of a DIFFERENT, randomly chosen condition (the text must be able to hurt)
    handwritten  a hand-written sentence of the same condition from urdu_symptoms_v0.tsv ("test" rows), i.e. text that
                 was not produced by this generator at all
Deterministic: seeded per split.

Known limits (say so in the report): the probabilities are from textbook descriptions, not measured; a mislabelled
image gets text of the wrong condition (so the label review should come first); no ASR noise is simulated yet.

    python data/symptom_text/generate_texts.py            # all splits
    python data/symptom_text/generate_texts.py --show 5   # print samples
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ROOT / ".bench" / "labels"
OUT = HERE / "generated"
CLASSES = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]

N_TRAIN = 8          # descriptions per training image (the trainer picks one per epoch)
VAGUE_P = 0.15       # share of training descriptions with no clinical information
ROMAN_P = 0.15       # share written in Roman Urdu
K_FACETS = {1: 0.30, 2: 0.45, 3: 0.25}  # number of symptom facets per description
LOCATION_P = 0.60    # chance a description also says where it is
# Facets that contradict each other ("no itching" + "itching at night"); a pick removes its partners from the pool.
CONFLICTS = {"no_itch": {"itch_night", "burning", "bleeding"}, "itch_night": {"no_itch"},
             "burning": {"no_itch"}, "bleeding": {"no_itch"}}


def load_probs():
    with open(HERE / "facet_probs.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["facet"]: {"group": r["group"], "kind": r["kind"], "p": [float(r[c]) for c in CLASSES]} for r in rows}


def load_phrases():
    bank = defaultdict(list)  # (facet, pool, script) -> [text]
    with open(HERE / "phrases.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            if line.strip():
                facet, pool, script, text = line.rstrip("\n").split("\t")
                bank[(facet, pool, script)].append(text)
    return bank


def load_handwritten():
    by_class = defaultdict(list)
    with open(HERE / "urdu_symptoms_v0.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            if line.strip():
                _, s, cond, text = line.rstrip("\n").split("\t")
                if s == "test":
                    by_class[cond].append(text)
    return by_class


def weighted_pick(rng, items, weights):
    total = sum(weights)
    x, acc = rng.random() * total, 0.0
    for it, w in zip(items, weights):
        acc += w
        if x <= acc:
            return it
    return items[-1]


class Generator:
    def __init__(self, blend=0.0):
        self.probs, self.bank = load_probs(), load_phrases()
        # Informativeness dial: blend each condition's facet profile toward the average profile. 0 = textbook
        # patients (as written in facet_probs.csv); 1 = descriptions carry no information about the condition.
        for d in self.probs.values():
            mean = sum(d["p"]) / len(d["p"])
            d["p"] = [(1 - blend) * x + blend * mean for x in d["p"]]
        missing = [(f, pool, s) for f in self.probs for pool in ("train", "heldout") for s in ("ur", "roman")
                   if not self.bank.get((f, pool, s))]
        if missing:
            raise SystemExit(f"phrases.tsv has no phrasing for: {missing[:10]}")

    def facets_for(self, rng, cls):
        c = CLASSES.index(cls)
        symptoms = [(f, d) for f, d in self.probs.items() if d["kind"] != "location" and d["p"][c] > 0]
        k = weighted_pick(rng, list(K_FACETS), list(K_FACETS.values()))
        chosen, used_groups = [], set()
        while len(chosen) < k:
            blocked = set().union(*(CONFLICTS.get(x, set()) for x in chosen)) if chosen else set()
            cands = [(f, d) for f, d in symptoms if f not in chosen and f not in blocked
                     and not (d["group"] and d["group"] in used_groups)]
            if not cands:
                break
            f = weighted_pick(rng, [f for f, _ in cands], [d["p"][c] for _, d in cands])
            chosen.append(f)
            if self.probs[f]["group"]:
                used_groups.add(self.probs[f]["group"])
        if rng.random() < LOCATION_P:
            locs = [(f, d["p"][c]) for f, d in self.probs.items() if d["kind"] == "location" and d["p"][c] > 0]
            if locs:
                loc = weighted_pick(rng, [f for f, _ in locs], [w for _, w in locs])
                chosen.insert(0 if rng.random() < 0.5 else len(chosen), loc)
        return chosen

    def render(self, rng, facets, pool, script):
        parts = [rng.choice(self.bank[(f, pool, script)]) for f in facets]
        return (" ".join(parts) if script == "ur" else ", ".join(parts)).strip()

    def describe(self, rng, cls, pool, kind):
        script = "roman" if rng.random() < ROMAN_P else "ur"
        if kind == "vague":
            return {"kind": "vague", "script": script, "text": self.render(rng, ["VAGUE"], pool, script), "facets": []}
        facets = self.facets_for(rng, cls)
        return {"kind": kind, "script": script, "text": self.render(rng, facets, pool, script), "facets": facets}


def split_rows(split, suffix=""):
    with open(LABELS / f"{split}_clean{suffix}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0, help="print N sample descriptions per class and exit")
    ap.add_argument("--blend", type=float, default=0.0, help="informativeness dial, 0 (textbook) .. 1 (none)")
    ap.add_argument("--labels", default="", help="label-file suffix, e.g. _v2 for .bench/labels/*_clean_v2.csv")
    ap.add_argument("--tag", default="", help="appended to the output folder, e.g. _names -> blend_0.50_v2_names")
    a = ap.parse_args()
    gen, hand = Generator(a.blend), load_handwritten()
    out = OUT / f"blend_{a.blend:.2f}{a.labels}{a.tag}"

    if a.show:
        rng = random.Random(0)
        for cls in CLASSES:
            print(f"== {cls}")
            for _ in range(a.show):
                d = gen.describe(rng, cls, "train", "matched")
                print(f"  [{','.join(d['facets'])}] {d['text']}")
        return

    out.mkdir(parents=True, exist_ok=True)
    for seed, split in enumerate(["train", "val", "test"]):
        rng = random.Random(1000 + seed)
        rows, stats = split_rows(split, a.labels), Counter()
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fo:
            for r in rows:
                cls = r["unified_label"]
                if split == "train":
                    variants = [gen.describe(rng, cls, "train", "vague" if rng.random() < VAGUE_P else "matched")
                                for _ in range(N_TRAIN)]
                else:
                    # train-pool descriptions too: the fusion head on the student's features is fitted on VAL images
                    fit = [gen.describe(rng, cls, "train", "vague" if rng.random() < VAGUE_P else "matched")
                           for _ in range(N_TRAIN)]
                    other = rng.choice([c for c in CLASSES if c != cls])
                    mism = gen.describe(rng, other, "heldout", "mismatched")
                    mism["mismatched_class"] = other
                    variants = [gen.describe(rng, cls, "heldout", "matched"),
                                gen.describe(rng, cls, "heldout", "vague"),
                                mism,
                                {"kind": "handwritten", "script": "ur", "text": rng.choice(hand[cls]), "facets": []}]
                for v in variants:
                    stats[(v["kind"], v["script"])] += 1
                rec = {"image_path": r["image_path"], "label": CLASSES.index(cls), "variants": variants}
                if split != "train":
                    rec["fit_variants"] = fit
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} images -> {sum(stats.values())} descriptions "
              + ", ".join(f"{k}/{s}={n}" for (k, s), n in sorted(stats.items())))


if __name__ == "__main__":
    main()
