-- Migration 005: the patient's symptom text is combined with the photo (documentation/TEXT_FUSION.md).
-- top_condition / confidence_score / all_scores hold the combined result; the photo-only result is kept beside it
-- so a clinician can see what the text changed. Rows without text (and on-device results) have text_used = FALSE.
BEGIN;

ALTER TABLE predictions
  ADD COLUMN IF NOT EXISTS text_used BOOLEAN NOT NULL DEFAULT FALSE,
  ADD COLUMN IF NOT EXISTS image_only_condition VARCHAR(100),
  ADD COLUMN IF NOT EXISTS image_only_confidence FLOAT,
  ADD COLUMN IF NOT EXISTS image_only_scores JSONB;

COMMIT;
