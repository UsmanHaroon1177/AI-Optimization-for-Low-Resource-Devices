// Retraining batches built from clinician feedback (documentation/RETRAINING.md).
//
// A case becomes a retraining sample when all of these hold:
//   - the patient agreed to the photo being used (on the case, and still on their profile);
//   - a clinician accepted the result or corrected it, so the label is verified;
//   - that label is one of the seven conditions the model knows ("Other" corrections and inconclusive results are
//     left out), and the photo file still exists;
//   - it has not been exported before.
// Samples are not exported one by one. A batch is made when RETRAIN_MIN_CORRECTIONS corrected samples are waiting
// (default 1000), or when RETRAIN_INTERVAL_DAYS have passed (default 30) and anything is waiting. A batch is a
// folder of copied photos, one subfolder per condition, plus a manifest.csv in the format of data/processed/*.csv.
const fs = require('fs');
const path = require('path');
const db = require('../models/db');
const config = require('../config');
const { CONDITIONS, canonicalCondition } = require('../utils/conditions');

const DAY_MS = 24 * 60 * 60 * 1000;
const MANIFEST_COLUMNS = ['image_path', 'label', 'numeric_label', 'source', 'case_id'];

function retrainDir() {
  return path.resolve(config.retraining.dir);
}

/** Consented, clinician-labelled photos that have not been exported yet, oldest review first. */
async function pendingSamples() {
  const { rows } = await db.query(
    `SELECT sc.case_id, i.file_path, cf.decision, cf.corrected_diagnosis, p.top_condition, cf.created_at AS reviewed_at
       FROM screening_cases sc
       JOIN patient_profiles pp ON pp.patient_id = sc.patient_id
       JOIN images i ON i.image_id = sc.image_id
       JOIN clinician_feedback cf ON cf.case_id = sc.case_id
       LEFT JOIN predictions p ON p.prediction_id = sc.prediction_id
       LEFT JOIN retraining_samples rs ON rs.case_id = sc.case_id
      WHERE sc.training_consent = TRUE
        AND pp.training_consent = TRUE
        AND rs.case_id IS NULL
        AND cf.decision IN ('accept', 'correct')
      ORDER BY cf.created_at, sc.case_id`
  );
  const samples = [];
  for (const r of rows) {
    const corrected = r.decision === 'correct';
    const label = canonicalCondition(corrected ? r.corrected_diagnosis : r.top_condition);
    if (!label || !r.file_path || !fs.existsSync(r.file_path)) continue;
    samples.push({
      case_id: r.case_id,
      file_path: r.file_path,
      label,
      source: corrected ? 'corrected' : 'confirmed',
      reviewed_at: r.reviewed_at ? new Date(r.reviewed_at) : null,
    });
  }
  return samples;
}

async function lastBatch() {
  const { rows } = await db.query(
    'SELECT batch_id, trigger_reason, corrected_count, confirmed_count, export_dir, created_at FROM retraining_batches ORDER BY created_at DESC LIMIT 1'
  );
  return rows[0] || null;
}

/**
 * Which rule, if any, says a batch is due: 'threshold', 'schedule' or null.
 * The month is counted from the last batch, or before the first batch from the oldest waiting review.
 */
function decideTrigger({ correctedCount, totalCount, lastBatchAt, oldestPendingAt, now = new Date() }, limits = config.retraining) {
  if (totalCount === 0) return null;
  if (limits.minCorrections > 0 && correctedCount >= limits.minCorrections) return 'threshold';
  const since = lastBatchAt || oldestPendingAt;
  if (limits.intervalDays > 0 && since && now - new Date(since) >= limits.intervalDays * DAY_MS) return 'schedule';
  return null;
}

async function getStatus(now = new Date()) {
  const samples = await pendingSamples();
  const last = await lastBatch();
  const correctedCount = samples.filter((s) => s.source === 'corrected').length;
  const counts = {
    correctedCount,
    totalCount: samples.length,
    lastBatchAt: last?.created_at || null,
    oldestPendingAt: samples[0]?.reviewed_at || null,
    now,
  };
  return {
    pending_corrected: correctedCount,
    pending_confirmed: samples.length - correctedCount,
    min_corrections: config.retraining.minCorrections,
    interval_days: config.retraining.intervalDays,
    last_batch: last,
    due: decideTrigger(counts),
  };
}

function csvCell(value) {
  const s = value === null || value === undefined ? '' : String(value);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function writeManifest(batchDir, samples) {
  const lines = [MANIFEST_COLUMNS.join(',')];
  for (const s of samples) {
    const row = {
      image_path: s.image_path,
      label: s.label,
      numeric_label: CONDITIONS.indexOf(s.label),
      source: s.source,
      case_id: s.case_id,
    };
    lines.push(MANIFEST_COLUMNS.map((c) => csvCell(row[c])).join(','));
  }
  fs.writeFileSync(path.join(batchDir, 'manifest.csv'), `${lines.join('\n')}\n`);
}

const slug = (label) => label.toLowerCase().replace(/[^a-z0-9]+/g, '_');

/** Copies every waiting sample into a new batch folder and records it. Returns the batch, or null if none waited. */
async function createBatch(trigger, now = new Date()) {
  const samples = await pendingSamples();
  if (samples.length === 0) return null;

  const stamp = now.toISOString().replace(/[-:]/g, '').replace(/\..*$/, '').replace('T', '-');
  const batchDir = path.join(retrainDir(), `batch-${stamp}`);
  fs.mkdirSync(batchDir, { recursive: true });
  try {
    for (const s of samples) {
      const ext = (path.extname(s.file_path) || '.jpg').toLowerCase();
      s.image_path = `${slug(s.label)}/case-${s.case_id}${ext}`;
      fs.mkdirSync(path.join(batchDir, slug(s.label)), { recursive: true });
      fs.copyFileSync(s.file_path, path.join(batchDir, s.image_path));
    }
    writeManifest(batchDir, samples);

    const corrected = samples.filter((s) => s.source === 'corrected').length;
    // One statement, so the batch and its samples are recorded together or not at all.
    const { rows } = await db.query(
      `WITH b AS (
         INSERT INTO retraining_batches (trigger_reason, corrected_count, confirmed_count, export_dir)
         VALUES ($1, $2, $3, $4) RETURNING batch_id, created_at
       ), s AS (
         INSERT INTO retraining_samples (batch_id, case_id, label, source, file_path)
         SELECT b.batch_id, x.case_id, x.label, x.source, x.image_path
           FROM b, jsonb_to_recordset($5::jsonb) AS x(case_id INTEGER, label TEXT, source TEXT, image_path TEXT)
       )
       SELECT batch_id, created_at FROM b`,
      [
        trigger,
        corrected,
        samples.length - corrected,
        batchDir,
        JSON.stringify(samples.map(({ case_id, label, source, image_path }) => ({ case_id, label, source, image_path }))),
      ]
    );
    return {
      batch_id: rows[0].batch_id,
      trigger_reason: trigger,
      corrected_count: corrected,
      confirmed_count: samples.length - corrected,
      export_dir: batchDir,
    };
  } catch (err) {
    fs.rmSync(batchDir, { recursive: true, force: true });
    throw err;
  }
}

let running = false;

/** Makes a batch if one is due (or always, with force). Safe to call often; overlapping calls do nothing. */
async function runIfDue({ force = false, now = new Date() } = {}) {
  if (running) return null;
  running = true;
  try {
    const status = await getStatus(now);
    const trigger = force ? 'manual' : status.due;
    if (!trigger) return null;
    const batch = await createBatch(trigger, now);
    if (batch) {
      console.log(
        `Retraining batch ${batch.batch_id} (${trigger}): ${batch.corrected_count} corrected and ` +
          `${batch.confirmed_count} confirmed photos in ${batch.export_dir}`
      );
    }
    return batch;
  } finally {
    running = false;
  }
}

/**
 * A patient withdrew consent: delete the copies of their photos from every batch, drop the sample rows and rewrite
 * the affected manifests. A model already trained on a batch is not changed by this.
 */
async function removePatientSamples(patientId) {
  const { rows } = await db.query(
    `DELETE FROM retraining_samples rs
      USING screening_cases sc, retraining_batches rb
      WHERE rs.case_id = sc.case_id AND rb.batch_id = rs.batch_id AND sc.patient_id = $1
      RETURNING rs.batch_id, rs.file_path, rb.export_dir`,
    [patientId]
  );
  const batches = new Map();
  for (const r of rows) {
    fs.rmSync(path.join(r.export_dir, r.file_path), { force: true });
    batches.set(r.batch_id, r.export_dir);
  }
  for (const [batchId, exportDir] of batches) {
    const remaining = await db.query(
      'SELECT case_id, label, source, file_path AS image_path FROM retraining_samples WHERE batch_id = $1 ORDER BY sample_id',
      [batchId]
    );
    if (fs.existsSync(exportDir)) writeManifest(exportDir, remaining.rows);
  }
  return rows.length;
}

/** Checks once shortly after start-up and then every RETRAIN_CHECK_HOURS. Returns a function that stops it. */
function startScheduler() {
  const hours = config.retraining.checkHours;
  if (!hours) return () => {};
  const check = () => runIfDue().catch((err) => console.error('Retraining check failed:', err.message));
  const first = setTimeout(check, 60 * 1000);
  const timer = setInterval(check, hours * 60 * 60 * 1000);
  first.unref();
  timer.unref();
  return () => {
    clearTimeout(first);
    clearInterval(timer);
  };
}

module.exports = {
  pendingSamples,
  decideTrigger,
  getStatus,
  createBatch,
  runIfDue,
  removePatientSamples,
  startScheduler,
};
