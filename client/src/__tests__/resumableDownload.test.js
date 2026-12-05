// @vitest-environment node
import { describe, expect, test, vi } from 'vitest';
import { CHUNK_BYTES, downloadAll, downloadFile, remoteSize } from '../ondevice/resumableDownload';

// Minimal in-memory Cache Storage stand-in. Like the real one, it ignores the URL fragment (#...) when matching.
function fakeCache() {
  const m = new Map();
  const key = (k) => String(k).split('#')[0];
  return {
    m,
    match: async (k) => (m.has(key(k)) ? new Response(m.get(key(k))) : undefined),
    put: async (k, res) => void m.set(key(k), await res.blob()),
    delete: async (k) => m.delete(key(k)),
  };
}

// A server that supports Range, can be told to fail some requests, and counts what was asked for.
function fakeServer(size, { failAt = [] } = {}) {
  const bytes = new Uint8Array(size).map((_, i) => i % 251);
  const calls = [];
  const fetchFn = vi.fn(async (url, init = {}) => {
    if (init.method === 'HEAD') return new Response(null, { status: 200, headers: { 'content-length': String(size) } });
    const [, a, b] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range);
    calls.push([Number(a), Number(b)]);
    if (failAt.includes(calls.length)) throw new TypeError('network lost');
    return new Response(bytes.slice(Number(a), Number(b) + 1), { status: 206 });
  });
  return { bytes, calls, fetchFn };
}

const noWait = async () => {};
const SIZE = CHUNK_BYTES * 2 + 123;

describe('resumable model download', () => {
  test('downloads in pieces and stores the assembled file under the cache key', async () => {
    const server = fakeServer(SIZE);
    const modelCache = fakeCache();
    const partCache = fakeCache();
    await downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache, onBytes() {}, fetchFn: server.fetchFn, wait: noWait });
    expect(server.calls).toHaveLength(3);
    const stored = new Uint8Array(await (await modelCache.match('k')).arrayBuffer());
    expect(stored.length).toBe(SIZE);
    expect(stored.every((v, i) => v === server.bytes[i])).toBe(true);
    expect(partCache.m.size).toBe(0); // scratch pieces cleaned up
  });

  test('a lost connection is retried and the file still completes', async () => {
    const server = fakeServer(SIZE, { failAt: [2] });
    const modelCache = fakeCache();
    await downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache: fakeCache(), onBytes() {}, fetchFn: server.fetchFn, wait: noWait });
    expect((await modelCache.match('k')) !== undefined).toBe(true);
  });

  test('after an interruption only the missing pieces are downloaded again', async () => {
    const partCache = fakeCache();
    const modelCache = fakeCache();
    const first = fakeServer(SIZE, { failAt: [3, 4, 5, 6, 7, 8, 9, 10, 11] });
    await expect(
      downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache, onBytes() {}, fetchFn: first.fetchFn, wait: noWait })
    ).rejects.toThrow();
    expect(partCache.m.size).toBe(2); // two pieces survived

    const second = fakeServer(SIZE);
    await downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache, onBytes() {}, fetchFn: second.fetchFn, wait: noWait });
    expect(second.calls).toEqual([[CHUNK_BYTES * 2, SIZE - 1]]); // only the last piece
    expect((await (await modelCache.match('k')).blob()).size).toBe(SIZE);
  });

  test('a server that ignores Range is reported, not stored as a corrupt file', async () => {
    const fetchFn = async (url, init) =>
      init?.method === 'HEAD' ? new Response(null, { headers: { 'content-length': String(SIZE) } }) : new Response(new Uint8Array(SIZE), { status: 200 });
    const modelCache = fakeCache();
    await expect(
      downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache: fakeCache(), onBytes() {}, fetchFn, wait: noWait })
    ).rejects.toThrow(/Range/);
    expect(modelCache.m.size).toBe(0);
  });

  test('combined progress never goes backwards and ends at the total', async () => {
    const server = fakeServer(SIZE);
    const seen = [];
    await downloadAll(
      [{ url: 'a', cacheKey: 'a' }, { url: 'b', cacheKey: 'b' }],
      { modelCache: fakeCache(), partCache: fakeCache(), fetchFn: server.fetchFn, wait: noWait, onProgress: (l, t) => seen.push([l, t]) }
    );
    expect(seen.at(-1)).toEqual([SIZE * 2, SIZE * 2]);
    expect(new Set(seen.map(([, t]) => t)).size).toBe(1); // total is fixed up front
    for (let i = 1; i < seen.length; i += 1) expect(seen[i][0]).toBeGreaterThanOrEqual(seen[i - 1][0]);
  });

  test('files already in the cache are skipped', async () => {
    const modelCache = fakeCache();
    const server = fakeServer(SIZE);
    await modelCache.put('a', new Response(server.bytes));
    const seen = [];
    await downloadAll([{ url: 'a', cacheKey: 'a' }], { modelCache, partCache: fakeCache(), fetchFn: server.fetchFn, wait: noWait, onProgress: (l, t) => seen.push([l, t]) });
    expect(server.calls).toEqual([]); // only the size check (HEAD), no download
    expect(seen).toEqual([]);
  });

  test('a cached copy of the wrong size is deleted and downloaded again', async () => {
    // What the old "#part-N" keys produced: every piece was a copy of the first, so the file is 3 whole pieces long.
    const server = fakeServer(SIZE);
    const modelCache = fakeCache();
    const firstPiece = server.bytes.slice(0, CHUNK_BYTES);
    await modelCache.put('a', new Response(new Blob([firstPiece, firstPiece, firstPiece])));
    await downloadAll([{ url: 'a', cacheKey: 'a' }], { modelCache, partCache: fakeCache(), fetchFn: server.fetchFn, wait: noWait, onProgress() {} });
    expect(server.calls).toHaveLength(3);
    const stored = new Uint8Array(await (await modelCache.match('a')).arrayBuffer());
    expect(stored.length).toBe(SIZE);
    expect(stored.every((v, i) => v === server.bytes[i])).toBe(true);
  });

  test('offline, a cached copy is kept because its size cannot be checked', async () => {
    const modelCache = fakeCache();
    await modelCache.put('a', new Response('x'));
    const fetchFn = vi.fn(async () => {
      throw new TypeError('offline');
    });
    await downloadAll([{ url: 'a', cacheKey: 'a' }], { modelCache, partCache: fakeCache(), fetchFn, wait: noWait, onProgress() {} });
    expect(fetchFn).toHaveBeenCalledTimes(1); // the HEAD only
    expect(await (await modelCache.match('a')).text()).toBe('x');
  });

  test('the stale piece left by the old fragment keys is cleaned up', async () => {
    const partCache = fakeCache();
    await partCache.put('u#part-10-0', new Response(new Uint8Array(4))); // stored under "u" once the fragment is ignored
    await downloadFile({ url: 'u', cacheKey: 'k', size: 1000, modelCache: fakeCache(), partCache, onBytes() {}, fetchFn: fakeServer(1000).fetchFn, wait: noWait });
    expect(partCache.m.size).toBe(0);
  });

  test('remoteSize returns null for a missing file', async () => {
    expect(await remoteSize('u', async () => new Response(null, { status: 404 }))).toBeNull();
  });

  test('a file that is an exact multiple of the piece size has no empty last piece', async () => {
    const size = CHUNK_BYTES * 2;
    const server = fakeServer(size);
    await downloadFile({ url: 'u', cacheKey: 'k', size, modelCache: fakeCache(), partCache: fakeCache(), onBytes() {}, fetchFn: server.fetchFn, wait: noWait });
    expect(server.calls).toEqual([[0, CHUNK_BYTES - 1], [CHUNK_BYTES, size - 1]]);
  });

  test('a file smaller than one piece is fetched in a single request', async () => {
    const server = fakeServer(1000);
    const modelCache = fakeCache();
    await downloadFile({ url: 'u', cacheKey: 'k', size: 1000, modelCache, partCache: fakeCache(), onBytes() {}, fetchFn: server.fetchFn, wait: noWait });
    expect(server.calls).toEqual([[0, 999]]);
    expect((await (await modelCache.match('k')).blob()).size).toBe(1000);
  });

  test('retries back off 1 s, 2 s, 4 s and so on, capped at 20 s', async () => {
    const waits = [];
    const fetchFn = vi.fn(async () => {
      throw new TypeError('offline');
    });
    await expect(
      downloadFile({ url: 'u', cacheKey: 'k', size: 10, modelCache: fakeCache(), partCache: fakeCache(), onBytes() {}, fetchFn, wait: async (ms) => void waits.push(ms) })
    ).rejects.toThrow('offline');
    expect(waits).toEqual([1000, 2000, 4000, 8000, 16000, 20000, 20000, 20000]);
  });

  test('gives up after eight attempts on one piece', async () => {
    const fetchFn = vi.fn(async () => {
      throw new TypeError('offline');
    });
    await expect(
      downloadFile({ url: 'u', cacheKey: 'k', size: 10, modelCache: fakeCache(), partCache: fakeCache(), onBytes() {}, fetchFn, wait: noWait })
    ).rejects.toThrow();
    expect(fetchFn).toHaveBeenCalledTimes(8);
  });

  test('a piece that arrives short is retried, never stored', async () => {
    let n = 0;
    const fetchFn = async (url, init) => {
      if (init?.method === 'HEAD') return new Response(null, { headers: { 'content-length': '100' } });
      n += 1;
      return new Response(new Uint8Array(n === 1 ? 40 : 100), { status: 206 });
    };
    const partCache = fakeCache();
    const modelCache = fakeCache();
    await downloadFile({ url: 'u', cacheKey: 'k', size: 100, modelCache, partCache, onBytes() {}, fetchFn, wait: noWait });
    expect(n).toBe(2);
    expect((await (await modelCache.match('k')).blob()).size).toBe(100);
  });

  test('pieces saved before a failure are reported as already downloaded on resume', async () => {
    const partCache = fakeCache();
    const modelCache = fakeCache();
    const failing = fakeServer(SIZE, { failAt: [2, 3, 4, 5, 6, 7, 8, 9, 10] });
    await expect(downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache, onBytes() {}, fetchFn: failing.fetchFn, wait: noWait })).rejects.toThrow();
    const onBytes = vi.fn();
    await downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache, partCache, onBytes, fetchFn: fakeServer(SIZE).fetchFn, wait: noWait });
    expect(onBytes.mock.calls.reduce((s, [n]) => s + n, 0)).toBe(SIZE);
    expect(onBytes.mock.calls[0][0]).toBe(CHUNK_BYTES); // the saved first piece counts straight away
  });

  test('a changed file size does not reuse stale pieces', async () => {
    const partCache = fakeCache();
    await partCache.put('u?skinsense-part=999-0', new Response(new Uint8Array(10)));
    const server = fakeServer(SIZE);
    await downloadFile({ url: 'u', cacheKey: 'k', size: SIZE, modelCache: fakeCache(), partCache, onBytes() {}, fetchFn: server.fetchFn, wait: noWait });
    expect(server.calls).toHaveLength(3);
  });

  test('remoteSize reads the content length', async () => {
    expect(await remoteSize('u', async () => new Response(null, { headers: { 'content-length': '1234' } }))).toBe(1234);
  });

  test('remoteSize is null when the request fails or the header is junk', async () => {
    expect(await remoteSize('u', async () => { throw new TypeError('x'); })).toBeNull();
    expect(await remoteSize('u', async () => new Response(null, { headers: { 'content-length': 'abc' } }))).toBeNull();
  });

  test('a file whose size cannot be read is left to the default loader', async () => {
    const fetchFn = async (url, init) => (init?.method === 'HEAD' ? new Response(null, { status: 404 }) : new Response('x', { status: 206 }));
    const seen = [];
    await downloadAll([{ url: 'a', cacheKey: 'a' }], { modelCache: fakeCache(), partCache: fakeCache(), fetchFn, wait: noWait, onProgress: (l, t) => seen.push([l, t]) });
    expect(seen).toEqual([]);
  });

  test('progress starts at zero of the full total before any bytes arrive', async () => {
    const seen = [];
    await downloadAll([{ url: 'a', cacheKey: 'a' }], { modelCache: fakeCache(), partCache: fakeCache(), fetchFn: fakeServer(SIZE).fetchFn, wait: noWait, onProgress: (l, t) => seen.push([l, t]) });
    expect(seen[0]).toEqual([0, SIZE]);
  });

  test('already cached files do not count toward the total, so progress is for what is left', async () => {
    const modelCache = fakeCache();
    const server = fakeServer(SIZE);
    await modelCache.put('a', new Response(server.bytes));
    const seen = [];
    await downloadAll([{ url: 'a', cacheKey: 'a' }, { url: 'b', cacheKey: 'b' }], { modelCache, partCache: fakeCache(), fetchFn: server.fetchFn, wait: noWait, onProgress: (l, t) => seen.push([l, t]) });
    expect(seen.at(-1)).toEqual([SIZE, SIZE]);
  });
});
