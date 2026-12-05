# Retraining from clinician feedback

Clinicians review screenings and accept, dispute or correct the model's result. Photos whose patient agreed to it are
collected, with the clinician's label, into retraining batches. The model is then retrained offline with
`notebooks/train_dualkd.py`. Nothing is retrained automatically on the server.

## Consent

- **When it is asked.** Before a patient's first screening, a pop-up asks whether the photos they upload *from now on*
  may be kept, with the doctor's diagnosis, to retrain SkinSense. It cannot be closed without an answer. The pop-up is
  `client/src/components/common/ConsentDialog.jsx`, in English and Urdu.
- **What "no" means.** The photo is still used for that screening and the clinician's review, exactly as before. It is
  never copied into a retraining batch.
- **Where the answer is kept.**
  - On the patient's profile (`patient_profiles.training_consent`, with the time and the wording's version).
  - In a history of every grant and withdrawal (`consent_events`).
  - On each case when its photo is uploaded (`screening_cases.training_consent`).
  - The app also keeps the answer on the phone, so it can be given offline. Each queued offline screening carries the
    answer that was in force when the photo was taken, and an answer given offline is sent before queued screenings.
- **Changing the answer.** The patient's home page shows the current answer with a **Change** button.
- **Withdrawing.**
  - All of the patient's cases stop being eligible.
  - Copies already in retraining batches are deleted, and those batches' manifests are rewritten.
  - A model that was already trained on a batch is not changed.
- **A patient who declined or withdrew is never counted as agreeing**, even if an old queued screening says otherwise.
- **New wording.** Changing `CONSENT_VERSION` (API setting, default `2026-12`) makes the app ask everyone again. Do
  this whenever the wording of the pop-up changes.

## What becomes a training sample

A case is a sample when all of these hold:

1. The patient agreed, both on the case and still on their profile.
2. A clinician **accepted** the result (label = the model's top condition) or **corrected** it (label = the corrected
   condition).
3. The label is one of the seven conditions. In the review form the clinician picks the corrected condition from the
   list. "Other" is saved with the case but is not a training label, and neither is an accepted "No Disease /
   Inconclusive" result. Disputes without a correction are left out.
4. The photo file still exists, and the case was not exported before. A case is exported at most once.

## When a batch is made

The API checks once a day (`RETRAIN_CHECK_HOURS`, default 24) and makes a batch when either of these is reached:

| Setting | Default | Rule |
|---|---|---|
| `RETRAIN_MIN_CORRECTIONS` | `1000` | this many **corrected** samples are waiting (accepted ones ride along but do not count) |
| `RETRAIN_INTERVAL_DAYS` | `30` | this many days since the last batch (before the first one: since the oldest waiting review), and at least one sample is waiting |

Setting either to `0` turns that rule off. The clinician dashboard shows how many corrected photos are waiting
against the target, and when the last batch was made.

By hand (in Docker: `docker compose exec api …`):

```bash
node scripts/retraining.js status        # what is waiting, whether a batch is due
node scripts/retraining.js run           # make a batch if one is due
node scripts/retraining.js run --force   # make one now from whatever is waiting
```

## Batch format

A batch is a folder under `RETRAIN_DIR` (`/data/retraining` in Docker, the `retraining` volume):

```
batch-20261206-102030/
  manifest.csv
  tinea/case-17.jpg
  vitiligo/case-21.png
  ...
```

`manifest.csv` has the columns `image_path,label,numeric_label,source,case_id`:

- `image_path` is relative to the batch folder.
- `numeric_label` uses the model's class order (`Vitiligo, Melasma, Psoriasis, Eczema, Tinea, Contact Dermatitis,
  Seborrheic Dermatitis`), as in `data/processed/*.csv`.
- `source` is `corrected` or `confirmed`.

No usernames or contact details are written. `case_id` links a row back to the database for audits.

## Retraining with a batch

1. Copy the batches off the server, e.g. `docker compose cp api:/data/retraining ./retraining-export`.
2. Turn `image_path` into paths the training script can open, and append the rows to a copy of
   `data/processed/train.csv`.
3. Keep the validation and test splits unchanged, so the new model is compared with the old one on the same images.
4. Train with `python train_dualkd.py --train-csv <new csv> --run-name feedback-<date>`. Then export and deploy only if
   it beats the current model on the unchanged test split.

Feedback photos are phone photos of local patients, which is the population the public datasets cover least. Their
labels are one clinician's opinion, not a biopsy.

## Limits

- Changing a clinician's review after its case was exported does not update the batch.
- The batches hold copies of patient photos, so back up and protect the `retraining` volume like the database.
