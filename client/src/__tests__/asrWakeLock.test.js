import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

// A stand-in for the Whisper worker that lets a test push messages to the page.
let worker;
class FakeWorker {
  constructor() {
    worker = this;
    this.posted = [];
  }
  postMessage(msg) {
    this.posted.push(msg);
  }
}

function fakeWakeLock() {
  const lock = { release: vi.fn(() => Promise.resolve()), addEventListener: vi.fn() };
  return { lock, request: vi.fn(() => Promise.resolve(lock)) };
}

async function loadAsr() {
  vi.resetModules();
  return import('../ondevice/asr');
}

const progress = (loaded = 10, total = 100) => worker.onmessage({ data: { type: 'progress', file: 'whisper', loaded, total } });
const flush = () => Promise.resolve().then(() => Promise.resolve());

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal('Worker', FakeWorker);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  delete navigator.wakeLock;
});

describe('speech model download keeps the screen awake', () => {
  test('requests a screen wake lock when the first progress message arrives', async () => {
    const wl = fakeWakeLock();
    navigator.wakeLock = { request: wl.request };
    const asr = await loadAsr();
    asr.loadAsr();
    progress();
    await flush();
    expect(wl.request).toHaveBeenCalledWith('screen');
  });

  test('does not ask again while a lock is already held', async () => {
    const wl = fakeWakeLock();
    navigator.wakeLock = { request: wl.request };
    const asr = await loadAsr();
    asr.loadAsr();
    progress(10);
    await flush();
    progress(20);
    progress(30);
    await flush();
    expect(wl.request).toHaveBeenCalledTimes(1);
  });

  test('releases the lock five seconds after the last progress message', async () => {
    const wl = fakeWakeLock();
    navigator.wakeLock = { request: wl.request };
    const asr = await loadAsr();
    asr.loadAsr();
    progress();
    await flush();
    vi.advanceTimersByTime(4900);
    expect(wl.lock.release).not.toHaveBeenCalled();
    vi.advanceTimersByTime(200);
    expect(wl.lock.release).toHaveBeenCalledTimes(1);
  });

  test('new progress extends the hold instead of releasing early', async () => {
    const wl = fakeWakeLock();
    navigator.wakeLock = { request: wl.request };
    const asr = await loadAsr();
    asr.loadAsr();
    progress(10);
    await flush();
    vi.advanceTimersByTime(4000);
    progress(20);
    vi.advanceTimersByTime(4000);
    expect(wl.lock.release).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1500);
    expect(wl.lock.release).toHaveBeenCalledTimes(1);
  });

  test('asks for a new lock after the old one was released', async () => {
    const wl = fakeWakeLock();
    navigator.wakeLock = { request: wl.request };
    const asr = await loadAsr();
    asr.loadAsr();
    progress();
    await flush();
    vi.advanceTimersByTime(6000);
    progress();
    await flush();
    expect(wl.request).toHaveBeenCalledTimes(2);
  });

  test('browsers without the Wake Lock API are fine', async () => {
    const asr = await loadAsr();
    asr.loadAsr();
    expect(() => progress()).not.toThrow();
  });

  test('a refused wake lock (for example low battery) does not break the download', async () => {
    navigator.wakeLock = { request: vi.fn(() => Promise.reject(new Error('NotAllowedError'))) };
    const asr = await loadAsr();
    asr.loadAsr();
    expect(() => progress()).not.toThrow();
    await flush();
  });
});

describe('speech model progress reporting', () => {
  test('listeners receive the combined progress figures', async () => {
    const asr = await loadAsr();
    const seen = vi.fn();
    asr.onAsrProgress(seen);
    asr.loadAsr();
    progress(25, 100);
    expect(seen).toHaveBeenCalledWith(expect.objectContaining({ loaded: 25, total: 100 }));
  });

  test('an unsubscribed listener hears nothing more', async () => {
    const asr = await loadAsr();
    const seen = vi.fn();
    const off = asr.onAsrProgress(seen);
    asr.loadAsr();
    off();
    progress();
    expect(seen).not.toHaveBeenCalled();
  });

  test('asks the worker to load the model', async () => {
    const asr = await loadAsr();
    asr.loadAsr();
    expect(worker.posted[0]).toMatchObject({ type: 'load' });
  });
});
