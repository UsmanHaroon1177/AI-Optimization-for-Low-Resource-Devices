// Peak browser memory of one on-device screening, as documented in documentation/ONDEVICE_MEMORY.md.
//
// Windows only (the sampler is PowerShell). Needs the e2e setup: the stack running and the client on
// http://localhost:4173 (see e2e/README.md), and a Chromium that is not the browser you have open, because every
// process started from the browser's folder is counted: Playwright's own (`npx playwright install chromium`), or any
// other Chromium build via MEMORY_BROWSER_PATH (its folder is what the sampler matches).
//
//   node memory/measure-memory.mjs --runs 3            photo + typed symptoms (no voice note)
//   node memory/measure-memory.mjs --runs 3 --voice    also records a voice note (needs E2E_AUDIO, a WAV file)
//   node memory/measure-memory.mjs --cold              one measured run on an empty profile: a first screening that
//                                                       downloads every model while it runs
//
// Each run reuses one browser profile (memory/.profile), so the models are downloaded by the first, unmeasured
// warm-up run and loaded from Cache Storage after that, as on a phone that has used the app before.
import { chromium, devices } from '@playwright/test';
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { LESION_IMAGE, TEST_USER, URDU_AUDIO } from '../tests/helpers.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? dflt : process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[i + 1] : true;
};
const RUNS = Number(arg('runs', 3));
const VOICE = Boolean(arg('voice', false));
const COLD = Boolean(arg('cold', false));
const BASE = 'http://localhost:4173';
const PROFILE = path.join(HERE, '.profile');
const BROWSER = process.env.MEMORY_BROWSER_PATH || undefined;
const MATCH = BROWSER ? path.dirname(BROWSER) : 'ms-playwright';
const OUT = path.join(HERE, '.results');
mkdirSync(OUT, { recursive: true });
if (!LESION_IMAGE) throw new Error('No lesion photo: set E2E_LESION_IMAGE');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let whisperCachedAfter = null;
async function screening(marks) {
  const mark = (name) => marks.push({ name, ms: Date.now() });
  const ctx = await chromium.launchPersistentContext(PROFILE, {
    ...devices['Pixel 7'],
    executablePath: BROWSER,
    args: VOICE
      ? ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${URDU_AUDIO}`]
      : [],
    permissions: VOICE ? ['microphone'] : [],
  });
  const page = ctx.pages()[0] || (await ctx.newPage());
  const warnings = [];
  page.on('console', (m) => m.type() === 'warning' && warnings.push(m.text()));
  try {
    mark('launched');
    await page.goto(`${BASE}/login`);
    const signIn = () => page.evaluate(async (u) => {
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: u.username, password: u.password }),
      });
      const body = await res.json();
      if (!body.token) return `login ${res.status}`;
      sessionStorage.setItem('ss_token', body.token);
      sessionStorage.setItem('ss_user', JSON.stringify(body.user));
      return null;
    }, TEST_USER);
    let login = await signIn();
    if (login === 'login 429') {
      // the API allows a few logins per 2 minutes (server/src/middleware/rateLimiter.js); wait it out once
      console.log('login rate-limited, waiting 2 minutes ...');
      await sleep(125_000);
      login = await signIn();
    }
    if (login) throw new Error(login);
    await page.goto(`${BASE}/screening`);
    await page.getByRole('button', { name: /This phone/ }).click();
    await sleep(2000);
    mark('idle');
    await page.getByTestId('photo-gallery-input').setInputFiles(LESION_IMAGE);
    await page.getByText(/Image ready/).waitFor();
    await page.getByRole('button', { name: /^Next/ }).click();
    mark('next');
    await page.getByText('Describe Your Symptoms').waitFor();
    await sleep(4000);
    if (VOICE) {
      await page.getByRole('button', { name: 'Start Recording' }).click();
      await sleep(5000);
      await page.getByRole('button', { name: 'Stop Recording' }).click();
    }
    await page.locator('textarea').fill('White patches on my hands for several months. They do not itch.');
    await sleep(1500);
    mark('run');
    await page.getByRole('button', { name: /Run Analysis/ }).click();
    await page.waitForURL(/\/results\//, { timeout: 600_000 });
    mark('result');
    await sleep(5000);
    mark('end');
    // Is Whisper on the phone for a later offline voice note? (downloaded in the background after Next)
    whisperCachedAfter = await page.evaluate(async () => {
      const t0 = performance.now();
      const key = '/models/whisper-small-ur-v1/onnx/decoder_model_merged_quantized.onnx';
      while (performance.now() - t0 < 240_000) {
        for (const name of await caches.keys()) if (await (await caches.open(name)).match(key)) return Math.round((performance.now() - t0) / 1000);
        await new Promise((r) => setTimeout(r, 1000));
      }
      return null;
    });
  } finally {
    await ctx.close();
  }
  return warnings.filter((w) => /failed/i.test(w));
}

function summarise(csvFile, marks) {
  const rows = readFileSync(csvFile, 'utf8').trim().split(/\r?\n/).slice(1).map((l) => l.split(',').map(Number));
  const at = Object.fromEntries(marks.map((m) => [m.name, m.ms]));
  const peak = (a, b) => Math.max(0, ...rows.filter((r) => r[0] >= at[a] && r[0] < at[b]).map((r) => r[2]));
  const last = rows.filter((r) => r[0] < at.end).at(-1);
  return {
    idle_mb: peak('launched', 'idle'),
    peak_mb: peak('next', 'end'),
    held_after_result_mb: last ? last[2] : null,
    analysis_s: (at.result - at.run) / 1000,
  };
}

async function measured(label) {
  const csv = path.join(OUT, `${label}.csv`);
  const sampler = spawn('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', path.join(HERE, 'sampler.ps1'),
    '-Out', csv, '-Match', MATCH], { stdio: 'ignore' });
  await sleep(1000);
  const marks = [];
  let failures;
  try {
    failures = await screening(marks);
  } finally {
    sampler.kill();
    await sleep(500);
  }
  return { label, ...summarise(csv, marks), whisper_cached_s_after_end: whisperCachedAfter, fallbacks: failures };
}

if (COLD) {
  rmSync(PROFILE, { recursive: true, force: true });
  console.log(JSON.stringify(await measured(`cold_${VOICE ? 'voice' : 'text'}`)));
} else {
  console.log('warm-up run (downloads the models; not measured) ...');
  await screening([]);
  for (let i = 1; i <= RUNS; i += 1) {
    console.log(JSON.stringify(await measured(`${VOICE ? 'voice' : 'text'}_${i}`)));
  }
}
