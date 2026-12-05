/**
 * Consent for retraining, clinician labels and retraining batches.
 *
 * db.query is mocked by SQL text (not call order), so each test states only the rows it cares about. Batch export
 * runs against real files in a temp folder: photos are copied, the manifest is written and withdrawals delete copies.
 */
jest.mock('../src/models/db', () => ({ query: jest.fn(), pool: { end: jest.fn() } }));
jest.mock('../src/middleware/rateLimiter', () => ({
  loginLimiter: (req, res, next) => next(),
  registerLimiter: (req, res, next) => next(),
}));

const fs = require('fs');
const os = require('os');
const path = require('path');
const request = require('supertest');
const jwt = require('jsonwebtoken');
const app = require('../src/app');
const db = require('../src/models/db');
const config = require('../src/config');
const retraining = require('../src/services/retraining');
const { canonicalCondition, CONDITIONS } = require('../src/utils/conditions');

const SECRET = process.env.JWT_SECRET;
const token = (o = {}) => jwt.sign({ userId: 10, username: 'p', role: 'patient', ...o }, SECRET, { expiresIn: '1h' });
const PATIENT = token();
const CLINICIAN = token({ userId: 20, username: 'dr', role: 'clinician' });

const MINIMAL_JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0xff, 0xd9]);

/** Routes each query to the first handler whose pattern matches its SQL; unmatched queries return no rows. */
function mockDb(handlers) {
  db.query.mockImplementation(async (sql, params) => {
    for (const [pattern, handler] of handlers) {
      if (pattern.test(sql)) return typeof handler === 'function' ? handler(sql, params) : handler;
    }
    return { rows: [] };
  });
}
const callsMatching = (pattern) => db.query.mock.calls.filter(([sql]) => pattern.test(sql));

let workDir;
beforeEach(() => {
  workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'skinsense-retrain-'));
  fs.rmSync(config.retraining.dir, { recursive: true, force: true });
});
afterEach(() => fs.rmSync(workDir, { recursive: true, force: true }));

function photo(name, content = name) {
  const p = path.join(workDir, name);
  fs.writeFileSync(p, content);
  return p;
}

// ─── Conditions ──────────────────────────────────────────────────────────────

describe('canonicalCondition', () => {
  it('SUCCESS: matches the seven conditions whatever the case and spacing', () => {
    expect(canonicalCondition('  contact   dermatitis ')).toBe('Contact Dermatitis');
    expect(canonicalCondition('ECZEMA')).toBe('Eczema');
  });
  it('EDGE: anything else is not a training label', () => {
    expect(canonicalCondition('Lichen planus')).toBeNull();
    expect(canonicalCondition('No Disease / Inconclusive')).toBeNull();
    expect(canonicalCondition(undefined)).toBeNull();
  });
});

// ─── When a batch is due ─────────────────────────────────────────────────────

describe('decideTrigger', () => {
  const limits = { minCorrections: 1000, intervalDays: 30 };
  const now = new Date('2026-12-06T00:00:00Z');
  const daysAgo = (d) => new Date(now - d * 24 * 60 * 60 * 1000);

  it('SUCCESS: 1000 corrected photos make a batch straight away', () => {
    expect(retraining.decideTrigger({ correctedCount: 1000, totalCount: 1400, lastBatchAt: daysAgo(1), now }, limits)).toBe('threshold');
  });
  it('SUCCESS: below the threshold, nothing is due until a month has passed since the last batch', () => {
    expect(retraining.decideTrigger({ correctedCount: 999, totalCount: 999, lastBatchAt: daysAgo(29), now }, limits)).toBeNull();
    expect(retraining.decideTrigger({ correctedCount: 3, totalCount: 5, lastBatchAt: daysAgo(30), now }, limits)).toBe('schedule');
  });
  it('SUCCESS: before the first batch, the month counts from the oldest waiting review', () => {
    expect(retraining.decideTrigger({ correctedCount: 1, totalCount: 1, oldestPendingAt: daysAgo(10), now }, limits)).toBeNull();
    expect(retraining.decideTrigger({ correctedCount: 1, totalCount: 1, oldestPendingAt: daysAgo(31), now }, limits)).toBe('schedule');
  });
  it('EDGE: nothing waiting means no batch, however long it has been', () => {
    expect(retraining.decideTrigger({ correctedCount: 0, totalCount: 0, lastBatchAt: daysAgo(400), now }, limits)).toBeNull();
  });
  it('EDGE: a limit of 0 turns that rule off', () => {
    const counts = { correctedCount: 5000, totalCount: 5000, lastBatchAt: daysAgo(400), now };
    expect(retraining.decideTrigger(counts, { minCorrections: 0, intervalDays: 30 })).toBe('schedule');
    expect(retraining.decideTrigger(counts, { minCorrections: 0, intervalDays: 0 })).toBeNull();
  });
});

// ─── Consent pop-up answer ───────────────────────────────────────────────────

describe('PUT /api/auth/consent', () => {
  const profileRow = { training_consent: true, training_consent_at: '2026-12-06', training_consent_version: config.consentVersion };

  it('SUCCESS: records a grant on the profile and in the consent history', async () => {
    mockDb([[/UPDATE patient_profiles/, { rows: [profileRow] }]]);
    const res = await request(app).put('/api/auth/consent').set('Authorization', `Bearer ${PATIENT}`).send({ granted: true });
    expect(res.status).toBe(200);
    expect(res.body.training_consent).toBe(true);
    expect(callsMatching(/UPDATE patient_profiles/)[0][1]).toEqual([true, config.consentVersion, 10]);
    expect(callsMatching(/INSERT INTO consent_events/)[0][1]).toEqual([10, true, config.consentVersion]);
    expect(callsMatching(/UPDATE screening_cases SET training_consent = FALSE/)).toHaveLength(0);
  });

  it('SUCCESS: withdrawing takes back earlier photos, including copies already in a batch', async () => {
    const batchDir = path.join(workDir, 'batch-1');
    fs.mkdirSync(path.join(batchDir, 'eczema'), { recursive: true });
    fs.writeFileSync(path.join(batchDir, 'eczema', 'case-5.jpg'), 'mine');
    fs.writeFileSync(path.join(batchDir, 'eczema', 'case-6.jpg'), 'someone else');
    mockDb([
      [/UPDATE patient_profiles/, { rows: [{ ...profileRow, training_consent: false }] }],
      [/DELETE FROM retraining_samples/, { rows: [{ batch_id: 1, file_path: 'eczema/case-5.jpg', export_dir: batchDir }] }],
      [/SELECT case_id, label, source, file_path AS image_path FROM retraining_samples/, {
        rows: [{ case_id: 6, label: 'Eczema', source: 'confirmed', image_path: 'eczema/case-6.jpg' }],
      }],
    ]);
    const res = await request(app).put('/api/auth/consent').set('Authorization', `Bearer ${PATIENT}`).send({ granted: false });
    expect(res.status).toBe(200);
    expect(res.body.removed_from_retraining).toBe(1);
    expect(callsMatching(/UPDATE screening_cases SET training_consent = FALSE WHERE patient_id = \$1/)[0][1]).toEqual([10]);
    expect(fs.existsSync(path.join(batchDir, 'eczema', 'case-5.jpg'))).toBe(false);
    expect(fs.existsSync(path.join(batchDir, 'eczema', 'case-6.jpg'))).toBe(true);
    const manifest = fs.readFileSync(path.join(batchDir, 'manifest.csv'), 'utf8').trim().split('\n');
    expect(manifest).toEqual(['image_path,label,numeric_label,source,case_id', 'eczema/case-6.jpg,Eczema,3,confirmed,6']);
  });

  it('ERROR: the answer must be true or false', async () => {
    for (const granted of [undefined, 'yes', 1, null]) {
      const res = await request(app).put('/api/auth/consent').set('Authorization', `Bearer ${PATIENT}`).send({ granted });
      expect(res.status).toBe(400);
    }
    expect(db.query).not.toHaveBeenCalled();
  });

  it('ERROR: clinicians have no photos to consent for', async () => {
    const res = await request(app).put('/api/auth/consent').set('Authorization', `Bearer ${CLINICIAN}`).send({ granted: true });
    expect(res.status).toBe(403);
  });

  it('ERROR: needs a login', async () => {
    const res = await request(app).put('/api/auth/consent').send({ granted: true });
    expect(res.status).toBe(401);
  });
});

describe('GET /api/auth/profile', () => {
  it('SUCCESS: tells the app which consent wording is current', async () => {
    mockDb([
      [/FROM users/, { rows: [{ user_id: 10, username: 'p', role: 'patient' }] }],
      [/FROM patient_profiles/, { rows: [{ patient_id: 10, training_consent: null }] }],
    ]);
    const res = await request(app).get('/api/auth/profile').set('Authorization', `Bearer ${PATIENT}`);
    expect(res.body.current_consent_version).toBe(config.consentVersion);
    expect(res.body.profile.training_consent).toBeNull();
  });
});

// ─── Consent stored with each photo ──────────────────────────────────────────

describe('POST /api/screening/:caseId/upload-image records consent on the case', () => {
  async function upload(onProfile, sent) {
    db.query.mockClear();
    mockDb([
      [/FROM screening_cases WHERE case_id::text/, { rows: [{ case_id: 7, patient_id: 10 }] }],
      [/SELECT training_consent FROM patient_profiles/, { rows: [{ training_consent: onProfile }] }],
      [/INSERT INTO images/, { rows: [{ image_id: 99 }] }],
    ]);
    const req = request(app).post('/api/screening/7/upload-image').set('Authorization', `Bearer ${PATIENT}`);
    if (sent !== undefined) req.field('training_consent', sent);
    const res = await req.attach('image', MINIMAL_JPEG, { filename: 'skin.jpg', contentType: 'image/jpeg' });
    expect(res.status).toBe(200);
    const [, params] = callsMatching(/UPDATE screening_cases SET image_id/)[0];
    expect(res.body.training_consent).toBe(params[1]);
    return params[1];
  }

  it('SUCCESS: the answer given with the photo is stored', async () => {
    expect(await upload(true, 'true')).toBe(true);
    expect(await upload(true, 'false')).toBe(false);
  });
  it('SUCCESS: an answer given offline counts before the profile has caught up', async () => {
    expect(await upload(null, 'true')).toBe(true);
  });
  it('SUCCESS: without an answer on the photo, the profile decides', async () => {
    expect(await upload(true, undefined)).toBe(true);
    expect(await upload(null, undefined)).toBe(false);
  });
  it('GUARD: a patient who declined or withdrew is never counted as agreeing', async () => {
    expect(await upload(false, 'true')).toBe(false);
  });
});

// ─── Clinician labels ────────────────────────────────────────────────────────

describe('POST /api/clinician/cases/:caseId/feedback', () => {
  async function send(body) {
    mockDb([[/SELECT case_id FROM screening_cases/, { rows: [{ case_id: 3 }] }]]);
    return request(app).post('/api/clinician/cases/3/feedback').set('Authorization', `Bearer ${CLINICIAN}`).send(body);
  }
  const stored = () => callsMatching(/INSERT INTO clinician_feedback/)[0][1][3];

  it('SUCCESS: a correction to one of the seven is stored under its exact name', async () => {
    const res = await send({ decision: 'correct', corrected_diagnosis: ' tinea ' });
    expect(res.status).toBe(200);
    expect(stored()).toBe('Tinea');
  });
  it('SUCCESS: a condition outside the seven is kept as typed', async () => {
    await send({ decision: 'correct', corrected_diagnosis: 'Lichen planus' });
    expect(stored()).toBe('Lichen planus');
  });
  it('SUCCESS: accepting stores no corrected diagnosis', async () => {
    await send({ decision: 'accept', corrected_diagnosis: 'Eczema' });
    expect(stored()).toBeNull();
  });
  it('ERROR: an over-long diagnosis is refused', async () => {
    const res = await send({ decision: 'correct', corrected_diagnosis: 'x'.repeat(201) });
    expect(res.status).toBe(400);
  });
});

// ─── Batches ─────────────────────────────────────────────────────────────────

describe('retraining batches', () => {
  function pendingRows() {
    return [
      { case_id: 1, file_path: photo('a.jpg', 'A'), decision: 'correct', corrected_diagnosis: 'Tinea', top_condition: 'Eczema', reviewed_at: '2026-11-01' },
      { case_id: 2, file_path: photo('b.png', 'B'), decision: 'accept', corrected_diagnosis: null, top_condition: 'Vitiligo', reviewed_at: '2026-11-02' },
      // Left out: a correction outside the seven, an accepted inconclusive result, and a photo that no longer exists.
      { case_id: 3, file_path: photo('c.jpg'), decision: 'correct', corrected_diagnosis: 'Lichen planus', top_condition: 'Tinea', reviewed_at: '2026-11-03' },
      { case_id: 4, file_path: photo('d.jpg'), decision: 'accept', corrected_diagnosis: null, top_condition: 'No Disease / Inconclusive', reviewed_at: '2026-11-04' },
      { case_id: 5, file_path: path.join(workDir, 'gone.jpg'), decision: 'correct', corrected_diagnosis: 'Eczema', top_condition: 'Tinea', reviewed_at: '2026-11-05' },
    ];
  }

  it('SUCCESS: only consented photos are ever considered', async () => {
    mockDb([]);
    await retraining.pendingSamples();
    const [sql] = db.query.mock.calls[0];
    expect(sql).toMatch(/sc\.training_consent = TRUE/);
    expect(sql).toMatch(/pp\.training_consent = TRUE/);
    expect(sql).toMatch(/rs\.case_id IS NULL/); // never exported twice
  });

  it('SUCCESS: keeps verified labels of the seven conditions whose photo still exists', async () => {
    mockDb([[/FROM screening_cases sc/, { rows: pendingRows() }]]);
    const samples = await retraining.pendingSamples();
    expect(samples.map((s) => [s.case_id, s.label, s.source])).toEqual([
      [1, 'Tinea', 'corrected'],
      [2, 'Vitiligo', 'confirmed'],
    ]);
  });

  it('SUCCESS: a batch copies the photos by condition, writes the manifest and records every sample', async () => {
    mockDb([
      [/FROM screening_cases sc/, { rows: pendingRows() }],
      [/INSERT INTO retraining_batches/, { rows: [{ batch_id: 4, created_at: '2026-12-06' }] }],
    ]);
    const batch = await retraining.createBatch('manual', new Date('2026-12-06T10:20:30Z'));
    expect(batch).toMatchObject({ batch_id: 4, trigger_reason: 'manual', corrected_count: 1, confirmed_count: 1 });
    expect(path.basename(batch.export_dir)).toBe('batch-20261206-102030');
    expect(fs.readFileSync(path.join(batch.export_dir, 'tinea', 'case-1.jpg'), 'utf8')).toBe('A');
    expect(fs.readFileSync(path.join(batch.export_dir, 'vitiligo', 'case-2.png'), 'utf8')).toBe('B');

    const manifest = fs.readFileSync(path.join(batch.export_dir, 'manifest.csv'), 'utf8').trim().split('\n');
    expect(manifest).toEqual([
      'image_path,label,numeric_label,source,case_id',
      `tinea/case-1.jpg,Tinea,${CONDITIONS.indexOf('Tinea')},corrected,1`,
      `vitiligo/case-2.png,Vitiligo,${CONDITIONS.indexOf('Vitiligo')},confirmed,2`,
    ]);

    const [sql, params] = callsMatching(/INSERT INTO retraining_batches/)[0];
    expect(sql).toMatch(/INSERT INTO retraining_samples/); // batch and samples in one statement
    expect(params.slice(0, 3)).toEqual(['manual', 1, 1]);
    expect(JSON.parse(params[4]).map((s) => s.case_id)).toEqual([1, 2]);
  });

  it('ERROR: if the database refuses the batch, its folder is removed', async () => {
    mockDb([
      [/FROM screening_cases sc/, { rows: pendingRows() }],
      [/INSERT INTO retraining_batches/, () => Promise.reject(new Error('duplicate case_id'))],
    ]);
    await expect(retraining.createBatch('manual')).rejects.toThrow('duplicate');
    expect(fs.existsSync(config.retraining.dir) ? fs.readdirSync(config.retraining.dir) : []).toEqual([]);
  });

  it('EDGE: nothing waiting makes no batch', async () => {
    mockDb([]);
    expect(await retraining.createBatch('manual')).toBeNull();
    expect(callsMatching(/INSERT INTO retraining_batches/)).toHaveLength(0);
  });

  it('SUCCESS: runIfDue does nothing while below both limits', async () => {
    mockDb([
      [/FROM screening_cases sc/, { rows: pendingRows() }],
      [/FROM retraining_batches ORDER BY/, { rows: [{ batch_id: 1, created_at: new Date() }] }],
    ]);
    expect(await retraining.runIfDue()).toBeNull();
    expect(callsMatching(/INSERT INTO retraining_batches/)).toHaveLength(0);
  });
});

describe('GET /api/clinician/retraining', () => {
  it('SUCCESS: shows what is waiting and the last batch, without its server folder', async () => {
    mockDb([
      [/FROM retraining_batches ORDER BY/, {
        rows: [{ batch_id: 2, trigger_reason: 'schedule', corrected_count: 4, confirmed_count: 9, export_dir: '/data/retraining/batch-x', created_at: '2026-11-06' }],
      }],
    ]);
    const res = await request(app).get('/api/clinician/retraining').set('Authorization', `Bearer ${CLINICIAN}`);
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({ pending_corrected: 0, pending_confirmed: 0, min_corrections: 1000, interval_days: 30 });
    expect(res.body.last_batch).toMatchObject({ batch_id: 2, corrected_count: 4 });
    expect(res.body.last_batch.export_dir).toBeUndefined();
    expect(res.body.conditions).toEqual(CONDITIONS);
  });

  it('ERROR: patients cannot see it', async () => {
    const res = await request(app).get('/api/clinician/retraining').set('Authorization', `Bearer ${PATIENT}`);
    expect(res.status).toBe(403);
  });
});
