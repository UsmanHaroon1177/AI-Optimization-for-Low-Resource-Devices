# Pre-registered decision rules (written 2026-12-02, before any v2 training run)

Data: `.bench/labels/{train,val,test}_clean_v2.csv` (auto-policy label corrections, see `.bench/labels/review/`).
Reference: shipped student on test v2 = 74.08 % (v1 labels: 74.67 %).

## 1. Student retrain (teachers)
Arms, 3 seeds each (0, 1, 2), 320 px, `notebooks/train_dualkd.py`, B3 teacher `models/teacher_b3_split0926.pth`,
hard-label weight 0.30 in every arm:

| Arm | B3 | CLIP | EmbeddingGemma 2 (out-of-fold probe) |
|---|---|---|---|
| A (today's recipe) | 0.49 | 0.21 | 0 |
| B (add EG2) | 0.49 | 0.105 | 0.105 |
| C (EG2 instead of CLIP) | 0.49 | 0 | 0.21 |

- Arm choice uses **mean validation accuracy only** (test is never used to choose).
  - B wins if its mean val accuracy beats A's by >= 0.5 pt.
  - Else C wins if its mean val accuracy is >= A's - 0.3 pt (drops CLIP, the user's original aim, at no measured cost).
  - Else A.
- Seed within the chosen arm: best validation accuracy.
- The new student replaces the shipped one only if its validation accuracy on val v2 beats the shipped student's.
- Reported for every arm: 3-seed mean +- sd on test v2 (accuracy, top-3, macro-F1, per-class recall).

## 2. Text fusion
Text: `data/symptom_text/generate_texts.py`, informativeness dial blend in {0.0, 0.3, 0.5, 0.7}
(ideal text-only reader: 77.7 / 64.0 / 54.9 / 46.0 %). Primary level: **0.5**.

Designs:
- D0 image-only: the student's own output (control).
- D1 student 512-d feature + EG2 text embedding -> residual fusion head (adds to the student's logits only when text
  is present, so empty text reproduces D0 exactly).
- D2 as D1 plus EG2 image embedding.
- D3 (Gemini's proposal) EG2 interleaved image+text embedding -> MLP 768-256-7; "none provided" when no text.
  Run at blend 0.5 only (its embeddings cost ~1 h per level).

Training: D1/D2 are fitted on the **validation** images (the student never trained on them; on its own training images
it is ~95 % right and a head fitted there learns to ignore text), with train-pool wording, settings picked by 5-fold
cross-validation inside val. D3's encoder never saw any of these images, so it is fitted on the train split, early-stopped
on val. 3 seeds each. All scored on test v2 with held-out wording.

Test conditions: empty, vague, matched (held-out wording), handwritten (`urdu_symptoms_v0.tsv` test sentences, not
from the generator), mismatched (a different condition's description).

**Ship criterion at the primary level (3-seed means):**
1. empty text: equal to D0 (D1/D2 by construction; D3 within 0.5 pt of D0, since most screenings may have no text);
2. matched: >= +2.0 pt over D0, and the seed sd is below half the gain;
3. vague: within +-1.0 pt of D0;
4. handwritten: above D0;
5. mismatched: reported (it must drop, showing the text is used); not more than 15 pt below D0.

Among designs that pass, the highest matched accuracy wins; ties within 0.5 pt go to the cheaper design (D1 < D2 < D3).
If none passes, nothing ships to `/predict`, and the result is reported as is.

## Amendment 1 (2026-12-02 11:26, after the first run v2A_s0 only; before any arm B or C result)
v2A_s0 early-stopped at epoch 13 (val loss noisy at epochs 5 and 9; patience 5) and scored 67.83 % test, against
73.0-74.6 % for October's identical recipe, whose runs all trained 39-40 epochs with near-identical early epochs.
The student was undertrained, so every arm now uses `--min-epochs 20` (early stopping cannot trigger before epoch 20;
40-epoch cap and patience 5 unchanged). Same change for all arms; selection rules unchanged. The 13-epoch run is kept
as `models/dualkd_v2A_s0_earlystop13_*` and excluded from selection.

## Amendment 2 (2026-12-02 12:16, from smoke tests on the SHIPPED student; disclosed in full)
Smoke tests (1 seed, shipped-student features) showed: (a) EG2 text embeddings carry little label signal across
wording pools (text-only: 41 % on held-out generated wording, 61 % on handwritten sentences; the freer the fit, the worse
on new wording); (b) D1 as pre-registered scored 72.47 % with matched text vs 74.08 % without (its head re-learns the
image side from 1,613 val images and overfits). Test numbers of these smoke runs were seen. Changes:
1. CV inside val now scores held-fold images with their held-out-wording text (it scored train-pool wording, which
   rewards memorising phrasings). Grid widened to stronger regularisation (hidden 64/256, wd 1e-3/1e-1, 10/30/60 ep).
2. New design **D4 late fusion**: a text-only logistic model on the EG2 text embedding, trained on the TRAIN split's
   train-pool descriptions (text needs no image); fused logits = log p_student + lambda * (log p_text - log prior);
   C and lambda chosen on VAL held-out wording (matched, handwritten, vague). Empty text: lambda term absent = D0.
   D4 sits between D1 and D2 in the cheapness order (D1 < D4 < D2 < D3).
3. Stricter ship criterion 2 for every design: in addition, the 95 % paired-bootstrap CI (2,000 resamples of test
   images, seed-0 run) of the matched-text gain over D0 must exclude 0.
D1, D2 and D3 stay exactly as pre-registered otherwise and are reported regardless of outcome.
