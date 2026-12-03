// @vitest-environment node
import { describe, expect, test, vi } from 'vitest';
import { CHUNK_BYTES, downloadAll, downloadFile, remoteSize } from '../ondevice/resumableDownload';

// Minimal in-memory Cache Storage stand-in.
function fakeCache() {
  const m = new Map();
  return {
    m,
    match: async (k) => (m.has(k) ? new Response(m.get(k)) : undefined),
    put: async (k, res) => void m.set(k, await res.blob()),
    delete: async (k) => m.delete(k),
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
    await modelCache.put('a', new Response('x'));
    const server = fakeServer(SIZE);
    const seen = [];
    await downloadAll([{ url: 'a', cacheKey: 'a' }], { modelCache, partCache: fakeCache(), fetchFn: server.fetchFn, wait: noWait, onProgress: (l, t) => seen.push([l, t]) });
    expect(server.fetchFn).not.toHaveBeenCalled();
    expect(seen).toEqual([]);
  });

  test('remoteSize returns null for a missing file', async () => {
    expect(await remoteSize('u', async () => new Response(null, { status: 404 }))).toBeNull();
  });
});
