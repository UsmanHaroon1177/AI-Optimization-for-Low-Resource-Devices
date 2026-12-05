# Symptom text + image, and EmbeddingGemma 2 as a teacher — 2026-12-02

Question: can the skin model use the patient's symptom description (typed or transcribed Urdu) as well as the photo,
the way CLIP's text side was meant to? Text encoder: **EmbeddingGemma 2** (Google, 271M text parameters, 768-d
embeddings, Urdu-capable), chosen in a bake-off against multilingual-e5-small and CLIP + NLLB translation.

Every decision rule below was written down **before** the results it decides on
([TEXT_FUSION_PREREGISTRATION.md](TEXT_FUSION_PREREGISTRATION.md), a copy of `.bench/pipeline/PREREGISTRATION.md`, with two dated amendments that disclose what had been seen when they were made).

## Outcome

| | Result | Ships? |
|---|---|---|
| Labels v2 (objective fixes only) | train 6,577 → 5,909, val 1,798 → 1,613, test 2,337 → 2,114 | yes (used for everything below) |
| Student retrained with EmbeddingGemma 2 as an extra teacher | val 70.99 → **73.16 %**, test 74.08 → **75.40 %** (same v2 labels) | **yes**: new model `skin-v6` |
| Symptom text fused with the image (4 designs) | no design met the pre-registered ship criterion | **yes, by product decision** (section 5): D4 late fusion on the server |

## 1. Labels v2

A review of the training data (`.bench/labels/review/`) proposed 1,910 label changes. Only objectively checkable ones
were applied automatically: filename terms that name a different condition, histology/microscopy slides, and duplicates.
Debatable terms (candidiasis, tinea versicolor, intertrigo, angular cheilitis, keratolysis exfoliativa, prurigo
nodularis, ichthyosis), visual-only proposals and unsure rows were left unchanged and are marked
`PENDING user` in `decisions.csv` / `filename_terms.csv` for a human decision.

## 2. Student retrain: which teachers

MobileNetV3-Large, 320 px, distilled from the EfficientNet-B3 teacher plus a second soft-label source; 3 seeds per arm.
The EmbeddingGemma 2 teacher is an out-of-fold linear probe on its image embeddings (zero-shot it was no better than
CLIP: 29.9 vs 27 %).

| Arm | Teachers (weights) | Val acc | Test acc | Macro-F1 | Seb Derm recall |
|---|---|---|---|---|---|
| A | B3 0.49 + CLIP 0.21 (October recipe) | 71.17 ± 0.97 | 73.20 ± 1.05 | 67.89 | 36.4 |
| **B** | B3 0.49 + CLIP 0.105 + EG2 0.105 | 71.98 ± 1.04 | **74.55 ± 1.20** | **69.89** | **46.1** |
| C | B3 0.49 + EG2 0.21 (no CLIP) | 72.66 ± 1.33 | 73.92 ± 1.68 | 68.24 | 38.2 |

Rule (validation only): B if its mean val beats A by ≥ 0.5 pt (it did, +0.81), else C if within 0.3 of A, else A.
Best-val seed of B: seed 2. It replaces the shipped student because its val accuracy is higher (73.16 vs 70.99).

Shipped vs new, same test images (v2 labels):

| Class (n) | Shipped | New |
|---|---|---|
| Vitiligo (121) | 90.9 | 90.1 |
| Melasma (17) | 82.4 | 82.4 |
| Psoriasis (317) | 71.0 | 70.0 |
| Eczema (795) | 77.6 | 80.1 |
| Tinea (649) | 76.0 | 78.6 |
| Contact Dermatitis (160) | 58.8 | **51.2** |
| Seborrheic Dermatitis (55) | 23.6 | **36.4** |
| **All (2,114)** | **74.08** | **75.40** |

Paired bootstrap of the test gain: +1.3 pt, 95 % CI [−0.3, +2.9]. It is a real but modest improvement: the arm and the
seed were chosen on validation, and on test the interval just includes zero. Contact Dermatitis recall drops; Seborrheic
Dermatitis, the weakest class, gains 13 points.

Teachers do not fix the photo-source gap: on SCIN's crowd-sourced phone photos the new student is right 46 % of the
time (shipped 44 %), against 77 % on the other sources.

The not-a-lesion output and the guards were refitted and re-swept for the new student (section 4).

## 3. Symptom text fusion

### Text
Real symptom descriptions paired with these photos do not exist, so descriptions were generated per image from a
table of 49 clinical facets with P(facet | condition) (`data/symptom_text/`), in Urdu and Roman Urdu, with vague
descriptions mixed in. Training and test use **disjoint wording pools**. An informativeness dial ("blend") mixes each
condition's facet probabilities toward the average: a perfect text-only reader would score 77.7 / 64.0 / 54.9 / 46.0 %
at blend 0 / 0.3 / 0.5 / 0.7. The primary level is 0.5 (a description that helps but is often ambiguous).

Test conditions: **empty** (no text), **matched** (a held-out description of the true condition), **vague**,
**handwritten** (56 sentences written separately, 8 per condition, not from the generator), **mismatched** (a
description of a different condition).

### Designs
- **D0** image only (control).
- **D1** residual head on the student's 512-d feature + the text embedding (adds to the student's logits only when text
  is present, so no text = D0 exactly). Fitted on validation images.
- **D2** D1 plus the EmbeddingGemma 2 image embedding.
- **D3** Gemini's proposal: one interleaved EmbeddingGemma 2 embedding of image + "Patient reported symptoms: …"
  → MLP.
- **D4** late fusion: log p_image + λ · (log p_text − log prior), with a separate text-only classifier.

Ship criterion at blend 0.5 (3-seed means): no text = D0; matched ≥ D0 + 2.0 pt with the bootstrap CI of the gain
excluding 0; vague within ±1 pt; handwritten above D0; mismatched not more than 15 pt below D0.

### Results, blend 0.5 (test, 2,114 images; D0 = 75.4 %)

| Design | No text | Vague | Matched | Handwritten | Mismatched | Verdict |
|---|---|---|---|---|---|---|
| text only | — | 35.4 | 41.0 | 60.8 | 34.6 | — |
| D1 | 75.4 | 76.0 | 76.0 | 76.1 | 75.9 | fail: matched gain CI [−0.1, 1.9] |
| D2 | 75.4 | 75.9 | 76.0 | 76.1 | 76.0 | fail: CI [−0.2, 1.9] |
| D4 | 75.4 | 73.6 | 75.4 | 79.9 | 72.9 | fail: matched +0, vague −1.8 |
| D3 (Gemini) | 64.1 | 59.4 | 63.3 | 78.0 | 58.5 | fail: 11 pt below D0 without text |

Blend 0, 0.3 and 0.7 give the same picture (`models/fusion_results/fusion_cache_v2_selected/RESULTS.md`).

### Why it did not work
1. **The text side cannot read new wording.** A classifier on EmbeddingGemma 2 text embeddings reaches 41 % on
   held-out generated wording where a perfect reader gets 55 %. Fitted more freely, it memorises the training
   phrasings and does worse on new ones. The image is already at 75 %, so a 41 % signal adds at most a point.
2. **D1/D2 ignore the text.** Their matched, vague and mismatched scores are all within 0.6 pt of each other: a head
   that cannot trust the text learns to leave the image prediction alone.
3. **D3 throws the trained student away.** One general-purpose embedding of the photo is a much weaker skin
   classifier (64 %) than the distilled MobileNet (75 %), and the text cannot make up 11 points.

### The one positive signal, and why it is not enough
D4 gains **+4.5 pt on the handwritten sentences** (79.9 vs 75.4), and at every blend level. Two caveats keep this from
being evidence:
- the same 56 handwritten sentences are used in validation, where D4's two settings (C, λ) were chosen;
- 56 sentences written by one author with the facet table in mind are textbook descriptions, not patient speech.

It does suggest the bottleneck is the text, not the fusion: clear, symptom-specific descriptions do help. The next
step would be **real patient information**. SCIN, already one of our image sources, comes with each patient's own
answers to a symptom questionnaire (texture, body parts, symptoms such as itching or bleeding, duration;
`scin_cases.csv`). These are checkboxes, not free text, but they are real and paired with the photos, and they cover
the phone-photo domain where the image model is weakest (46 %).

## 4. Shipping the new student
- **Not-a-lesion output** refitted on the frozen student (`notebooks/fit_not_lesion_head.py --label-suffix _v2`); the
  7 disease outputs are unchanged. It rejects 1.1 % of test lesions (Melasma 0/17, so faces among the negatives do not
  hurt it).
- **Guard thresholds** re-swept the same way as in October (each keeps 99 % of validation lesions):
  energy 2.25 → **2.31**, not-a-lesion 0.842 → **0.822** (`inference/quality.py`). Both models on the same images:

  | Full guards | Synthetic accepted | Real non-skin accepted | Held-out non-lesions accepted | Curated lesions rejected | Test lesions rejected | Accuracy on accepted |
  |---|---|---|---|---|---|---|
  | skin-v5 (previous) | 0/36 | 13/172 | 185/2104 | 0/56 | 114/2114 | 75.20 % |
  | **skin-v6 (new)** | 0/36 | **8/172** | **90/2104** | 1/56 | 124/2114 | **76.88 %** |

  The one curated lesion is an Eczema photo read as Psoriasis at 30.0 %, which the low-confidence rule turns away.
- **Export**: `client/public/models/skin-v6/` (new folder; `skin-v5` is untouched because `/models/*` is served as
  immutable). ONNX vs PyTorch: max logit difference 8.6e-6; ONNX test accuracy 75.40 %. The server runs the same file
  (`inference/models/student_dualkd_eg2_v2_s2_notlesion.onnx`), and `MODEL_VERSION` is
  `mobilenetv3-large-dualkd-eg2-v2-notlesion-v5`. Rolling back is `MODEL_PATH` + the two threshold environment variables.

## 5. Symptom text shipped anyway: product decision (2026-12-02)
The app asks patients to describe their symptoms, so the project owner decided that text they enter must count, even
though no design met the pre-registered criterion. **D4 (late fusion)** ships on the server, because it is the only
design that clearly uses the text (D1/D2 move less than 0.6 pt whatever the text says). Its settings are the ones
chosen on validation (C 1.0, λ 1.0); nothing was re-tuned on test.

What users get, measured on the 2,114 test images (`notebooks/export_symptom_head.py`; production ONNX encoder):

| Text with the photo | Accuracy |
|---|---|
| none (photo only) | 75.40 % (unchanged) |
| handwritten Urdu description | 79.75 % |
| the same descriptions in English (not trained on English) | 81.03 % |
| typical generated description (held-out wording) | 75.35 % |
| vague description ("a rash that itches") | 73.56 % |
| description of a different condition | 72.94 % |
| **new handwritten set, written afterwards and never used for choosing** (84 sentences; section 6) | **84.25 %** (Urdu 84.3, Roman Urdu 85.4, English 88.9) |

Known limits, stated plainly:
- **It can make a result worse.** Vague text costs 1.8 pt and a wrong description 2.5 pt on average.
- **The text model is a weak reader on its own**: with an undecided photo it names the right condition for 28.6 % of
  the 56 Urdu and 44.6 % of the 56 English handwritten sentences (chance 14 %). It works as a nudge on the photo.
- **It does not know condition names.** The generator describes symptoms and never uses lay names such as داد
  (ringworm). A live check: a Tinea photo with "جانگھوں میں کھجلی والا داد ہے" moved slightly *away* from Tinea.
  Adding self-named conditions to the generator is the obvious next step; it was not done here because one of the
  handwritten test sentences uses that word.
- The handwritten gains share the caveats of section 3 (one author; the same 56 sentences in validation and test).

Safeguards: the photo checks never see the text; with no text the response is exactly the photo-only one; the
response and the database keep the photo-only result beside the combined one, and the result screens show both
("Photo alone: Eczema (59%)"); `SYMPTOM_FUSION=0` turns it off without a rebuild. The phone does the same offline with
the same encoder and text model (one-time 250 MB download; token ids and embeddings identical to the server's, text
shift within 4e-6). Cost on the server: about 0.3 s per screening with text (4 CPU threads) and the 242 MB encoder in memory
(0.72 GB working set for the whole service).

## 6. Expanding the text vocabulary with condition names (2026-12-02)
The generator now also produces the name a patient gives their condition: lay and medical names (داد, چنبل, پھلبہری,
چھائیاں, ایگزیما, سکری, fungal infection, dandruff ...), two catch-alls spread over several conditions (الرجی, خارش کی
بیماری), and sometimes the wrong name; about 1 description in 5 names a condition. Rule and disclosure written before
refitting: [TEXT_FUSION_PREREG_NAMES.md](TEXT_FUSION_PREREG_NAMES.md). A new clean test set was written first:
`data/symptom_text/handwritten_v1.tsv`, 84 sentences (8 Urdu, 2 Roman Urdu, 2 English per condition), never used for
choosing anything.

| Test images (2,114; photo alone 75.40 %) | Shipped text model (v1) | Refit with names |
|---|---|---|
| new handwritten set, all | 84.25 % | 85.34 % |
| … Urdu / Roman Urdu / English | 84.3 / 85.4 / 88.9 | 84.8 / 86.4 / 88.3 |
| old handwritten set (also in validation) | 81.13 % | 82.17 % |
| generated description, held-out wording | 74.74 % | 75.69 % |
| vague description | 73.70 % | **73.08 %** |
| description of a different condition | 72.37 % | 72.42 % |

The refit is better with clear descriptions (+1.1 pt) but loses 0.62 pt on vague text, where the rule allowed 0.5,
so **it does not ship; the v1 text model stays** (`notebooks/refit_symptom_head.py`, `models/fusion_results/names_refit.json`).
Its validation-chosen setting leans harder on the text (λ 1.6 vs 1.0), which is what costs on vague text.

The fresh set also gives the cleanest measure of what the shipped text model does: a clear description takes the
photo's 75.4 % to 84.3 % (+8.9 pt), in all three scripts. Caveat: one author wrote both the generator's phrasings and
these sentences, so real patients will be less textbook-like.

## 7. Asking the right questions in the app (2026-12-02)
The most common real input is a short line such as "mujhe kharish ho rahi hai". The text model reads it sensibly
(Tinea 47 %, Eczema 30 %), but one common symptom barely separates the seven conditions: a short symptom typical of
the patient's own condition moves test accuracy only from 75.4 % to 75.8 %. The text helps when it says what the
photo cannot show: where, since when, what triggers it, who else has it.

So the symptom step now shows an example of a good description and asks six questions as tap-to-add answers (where,
itching, appearance, since when, triggers, others at home or in the family), in English or Urdu following the app's
language (`client/src/components/screening/SymptomPrompts.jsx`). Each tap adds a short sentence to the editable text.

Simulated patients answering those questions from the textbook profile of their condition
(`notebooks/eval_symptom_chips.py`; about 4 answers each), shipped text model, 2,114 test images:

| Symptom text | Accuracy |
|---|---|
| none | 75.4 % |
| one short symptom | 75.8 % |
| answers to the questions, Urdu | 85.3 % |
| answers to the questions, English | 80.9 % |

Contact Dermatitis goes from 51 % to about 75 %. This is an optimistic estimate: real patients answer less consistently
than a textbook profile, and the profile is the same table the text model was trained from.

## Reproduce
```
python data/symptom_text/generate_texts.py --blend 0.5 --labels _v2
.bench/pipeline/jobs_v2.txt                         # 9 student runs (train_dualkd.py --kd-weights ... --eg2-probs ...)
python notebooks/select_student.py
python notebooks/cache_fusion_features.py --student <ckpt> --labels _v2 --out-dir models/fusion_cache_v2_selected
python notebooks/embed_texts.py --labels _v2
python notebooks/embed_interleaved.py --blend 0.50 --labels _v2
python notebooks/train_fusion.py --cache models/fusion_cache_v2_selected --labels _v2
python inference/build_text_encoder.py && python notebooks/export_symptom_head.py   # the shipped text model
```
