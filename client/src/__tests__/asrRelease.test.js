/**
 * Releasing the Whisper worker gives its memory back (well over 1 GB once loaded) before the symptom-text model loads.
 */
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

let workers;
class FakeWorker {
  constructor() {
    workers.push(this);
    this.posted = [];
    this.terminated = false;
  }
  postMessage(msg) {
    this.posted.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
}

async function loadAsr() {
  vi.resetModules();
  return import('../ondevice/asr');
}

beforeEach(() => {
  workers = [];
  vi.stubGlobal('Worker', FakeWorker);
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe('releasing the speech model', () => {
  test('SUCCESS: closes the running worker', async () => {
    const asr = await loadAsr();
    asr.loadAsr().catch(() => {});
    asr.releaseAsr();
    expect(workers).toHaveLength(1);
    expect(workers[0].terminated).toBe(true);
  });

  test('SUCCESS: the next voice note starts a fresh worker', async () => {
    const asr = await loadAsr();
    asr.loadAsr().catch(() => {});
    asr.releaseAsr();
    asr.loadAsr().catch(() => {});
    expect(workers).toHaveLength(2);
    expect(workers[1].terminated).toBe(false);
    expect(workers[1].posted[0]).toMatchObject({ type: 'load' });
  });

  test('EDGE: a call still waiting on the closed worker is rejected instead of hanging', async () => {
    const asr = await loadAsr();
    const pending = asr.transcribeOnDevice(new Float32Array(16));
    asr.releaseAsr();
    await expect(pending).rejects.toThrow('Speech model released');
  });

  test('EDGE: releasing when nothing was loaded does nothing', async () => {
    const asr = await loadAsr();
    expect(() => asr.releaseAsr()).not.toThrow();
    expect(workers).toHaveLength(0);
  });

  test('EDGE: releasing twice is safe', async () => {
    const asr = await loadAsr();
    asr.loadAsr().catch(() => {});
    asr.releaseAsr();
    expect(() => asr.releaseAsr()).not.toThrow();
    expect(workers).toHaveLength(1);
  });

  test('EDGE: a late message from the closed worker does not resolve a later call', async () => {
    const asr = await loadAsr();
    asr.loadAsr().catch(() => {});
    const old = workers[0];
    asr.releaseAsr();
    const next = asr.loadAsr();
    // the old worker answers id 1 after being closed; the new call (id 2) must stay pending
    old.onmessage({ data: { id: 1, type: 'loaded' } });
    const settled = await Promise.race([next.then(() => 'resolved'), Promise.resolve('pending')]);
    expect(settled).toBe('pending');
    workers[1].onmessage({ data: { id: workers[1].posted[0].id, type: 'loaded' } });
    await expect(next).resolves.toMatchObject({ type: 'loaded' });
  });
});

describe('downloading the speech model without loading it', () => {
  const reply = (w, type, extra = {}) => w.onmessage({ data: { id: w.posted.at(-1).id, type, ...extra } });

  test('SUCCESS: asks the worker for the files only, then closes it', async () => {
    const asr = await loadAsr();
    const done = asr.prefetchAsr();
    expect(workers[0].posted[0]).toMatchObject({ type: 'prefetch' });
    reply(workers[0], 'prefetched', { cached: true });
    await expect(done).resolves.toMatchObject({ cached: true });
    expect(workers[0].terminated).toBe(true);
  });

  test('EDGE: a voice note that starts during the download keeps the worker for the model', async () => {
    const asr = await loadAsr();
    const done = asr.prefetchAsr();
    const prefetchMsg = workers[0].posted[0];
    asr.loadAsr().catch(() => {});
    workers[0].onmessage({ data: { id: prefetchMsg.id, type: 'prefetched', cached: true } });
    await done;
    expect(workers[0].terminated).toBe(false);
    expect(workers[0].posted.map((m) => m.type)).toEqual(['prefetch', 'load']);
  });

  test('EDGE: a transcription that starts during the download also keeps the worker', async () => {
    const asr = await loadAsr();
    const done = asr.prefetchAsr();
    const prefetchMsg = workers[0].posted[0];
    asr.transcribeOnDevice(new Float32Array(16)).catch(() => {});
    workers[0].onmessage({ data: { id: prefetchMsg.id, type: 'prefetched', cached: true } });
    await done;
    expect(workers[0].terminated).toBe(false);
  });

  test('ERROR: a full release during the download rejects it and closes the worker', async () => {
    const asr = await loadAsr();
    const done = asr.prefetchAsr();
    asr.releaseAsr();
    await expect(done).rejects.toThrow('Speech model released');
    expect(workers[0].terminated).toBe(true);
  });

  test('EDGE: after a release, a download-only call closes its worker again (the earlier voice note no longer counts)', async () => {
    const asr = await loadAsr();
    asr.loadAsr().catch(() => {});
    asr.releaseAsr();
    const done = asr.prefetchAsr();
    reply(workers[1], 'prefetched', { cached: true });
    await done;
    expect(workers[1].terminated).toBe(true);
  });

  test('SUCCESS: finishing the screening leaves a download-only worker running, and it closes itself when done', async () => {
    const asr = await loadAsr();
    const done = asr.prefetchAsr();
    asr.releaseAsrModel(); // what the page does before the symptom-text model and when it closes
    expect(workers[0].terminated).toBe(false);
    reply(workers[0], 'prefetched', { cached: true });
    await done;
    expect(workers[0].terminated).toBe(true);
  });

  test('SUCCESS: finishing the screening closes the worker once a voice note loaded the model', async () => {
    const asr = await loadAsr();
    asr.loadAsr().catch(() => {});
    asr.releaseAsrModel();
    expect(workers[0].terminated).toBe(true);
  });

  test('EDGE: finishing the screening with nothing loaded does nothing', async () => {
    const asr = await loadAsr();
    expect(() => asr.releaseAsrModel()).not.toThrow();
    expect(workers).toHaveLength(0);
  });
});
