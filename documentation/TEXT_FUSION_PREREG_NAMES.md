# Pre-registered rule: symptom-text vocabulary expansion (written 2026-12-02, before regenerating or refitting)

Change: the generator gains a "name" facet group (data/symptom_text/facet_probs.csv): the lay or medical name a
patient gives their condition (داد, چنبل, پھلبہری, چھائیاں, ایگزیما, سکری ...), including two catch-all names
(الرجی, خارش کی بیماری) spread over several conditions and a small chance of the WRONG specific name. At most one name
per description. Phrasings in Urdu and Roman Urdu with English loanwords, train and held-out pools with different
sentence frames (the core names themselves appear in both pools: there are too few of them to split).

Disclosed: this was prompted by a live check in which a Tinea photo with "جانگھوں میں کھجلی والا داد ہے" (a sentence of
the old handwritten test set, urdu_symptoms_v0.tsv t14) moved away from Tinea. The old handwritten set is therefore no
longer a clean judge of this change.

New clean test set, written before any refit: data/symptom_text/handwritten_v1.tsv, 84 sentences (8 Urdu, 2 Roman
Urdu, 2 English per condition), used ONLY on test images, never for choosing anything.

Procedure: generate blend 0.5 / labels v2 with the new facets (--tag _names), embed, refit the D4 text model with the
same selection as before (C in {0.01, 0.1, 1}, lambda in 0..2 step 0.1, chosen on VAL: matched, handwritten v0,
vague). Old head (symptom_head_v1) and new head are both scored on the same test images.

The new head replaces symptom_head_v1 only if, on the 2,114 test images:
1. handwritten v1 (all 84 sentences, one drawn per image, fixed seed): new > old;
2. vague (new generator's held-out vague text): new >= old - 0.5 pt;
3. matched (new generator's held-out descriptions): new >= old - 0.5 pt;
4. mismatched: new >= old - 1.0 pt.
Reported regardless: per-script results on handwritten v1 (Urdu / Roman / English), handwritten v0.
