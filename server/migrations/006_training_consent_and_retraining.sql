-- Migration 006: patient consent for using screening photos to retrain the model, and the retraining batches built
-- from clinician-reviewed photos (documentation/RETRAINING.md).
--
-- Consent is recorded twice: the patient's standing choice on their profile (NULL until they answer the pop-up), and
-- a copy on every case, taken when its photo is uploaded. Only cases with training_consent = TRUE can ever be
-- copied into a retraining batch. Without consent the photo is still kept for the screening and the clinician's
-- review, exactly as before.
BEGIN;

ALTER TABLE patient_profiles
  ADD COLUMN IF NOT EXISTS training_consent BOOLEAN,
  ADD COLUMN IF NOT EXISTS training_consent_at TIMESTAMP,
  ADD COLUMN IF NOT EXISTS training_consent_version VARCHAR(20);

ALTER TABLE screening_cases
  ADD COLUMN IF NOT EXISTS training_consent BOOLEAN NOT NULL DEFAULT FALSE;

-- Every grant and withdrawal, so the history survives later changes of mind.
CREATE TABLE IF NOT EXISTS consent_events (
    event_id SERIAL PRIMARY KEY,
    patient_id INTEGER NOT NULL REFERENCES patient_profiles(patient_id) ON DELETE CASCADE,
    granted BOOLEAN NOT NULL,
    consent_version VARCHAR(20) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_consent_events_patient ON consent_events(patient_id, created_at);

-- One row per batch of photos handed to retraining.
CREATE TABLE IF NOT EXISTS retraining_batches (
    batch_id SERIAL PRIMARY KEY,
    trigger_reason VARCHAR(20) NOT NULL CHECK (trigger_reason IN ('threshold', 'schedule', 'manual')),
    corrected_count INTEGER NOT NULL,
    confirmed_count INTEGER NOT NULL,
    export_dir VARCHAR(500) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Which case went into which batch, with the label the clinician gave it. A case is exported at most once.
CREATE TABLE IF NOT EXISTS retraining_samples (
    sample_id SERIAL PRIMARY KEY,
    batch_id INTEGER NOT NULL REFERENCES retraining_batches(batch_id) ON DELETE CASCADE,
    case_id INTEGER NOT NULL UNIQUE REFERENCES screening_cases(case_id),
    label VARCHAR(100) NOT NULL,
    source VARCHAR(20) NOT NULL CHECK (source IN ('corrected', 'confirmed')),
    file_path VARCHAR(500) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

COMMIT;
