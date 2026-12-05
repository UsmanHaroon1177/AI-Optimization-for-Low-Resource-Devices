// Resumable model download for phones.
//
// transformers.js caches a model file only once it is complete, so when a phone sleeps, the browser is switched away or
// the connection drops, a 237 MB Whisper file restarts from zero. This downloads each file in small Range requests,
// keeps every finished piece in Cache Storage, and only assembles the file under the key transformers.js looks for
// when all pieces are in. Starting again after an interruption continues from the first missing piece.

export const PART_CACHE = 'skinsense-model-parts-v1';
export const CHUNK_BYTES = 4 * 1024 * 1024;
const MAX_ATTEMPTS = 8;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Size in bytes of a remote file, or null when it cannot be determined. */
export async function remoteSize(url, fetchFn = fetch) {
  try {
    const res = await fetchFn(url, { method: 'HEAD' });
    if (!res.ok) return null;
    const n = Number(res.headers.get('content-length'));
    return Number.isFinite(n) && n > 0 ? n : null;
  } catch {
    return null;
  }
}

async function fetchChunk(url, start, end, fetchFn, wait) {
  let lastError;
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt += 1) {
    try {
      const res = await fetchFn(url, { headers: { Range: `bytes=${start}-${end}` }, cache: 'no-store' });
      if (res.status !== 206) throw new Error(`Server did not honour the Range request (${res.status})`);
      const blob = await res.blob();
      if (blob.size !== end - start + 1) throw new Error('Incomplete download piece');
      return blob;
    } catch (err) {
      lastError = err;
      // Back off: 1 s, 2 s, 4 s ... up to 20 s. A suspended tab or a dead connection usually recovers on its own.
      await wait(Math.min(20000, 1000 * 2 ** attempt));
    }
  }
  throw lastError;
}

/**
 * Makes sure `cacheKey` is in `modelCache`, downloading `url` in pieces if it is not.
 * @param {object} o
 * @param {string} o.url        where to download from
 * @param {string} o.cacheKey   key the model loader will look the file up under
 * @param {number} o.size       file size in bytes (from remoteSize)
 * @param {Cache}  o.modelCache cache the model loader reads
 * @param {Cache}  o.partCache  scratch cache for finished pieces
 * @param {(bytes:number)=>void} o.onBytes called with every newly available number of bytes
 */
export async function downloadFile({
  url,
  cacheKey,
  size,
  modelCache,
  partCache,
  onBytes,
  fetchFn = fetch,
  wait = sleep,
}) {
  if (await modelCache.match(cacheKey)) {
    onBytes(size);
    return;
  }

  const count = Math.ceil(size / CHUNK_BYTES);
  // A query string, not a #fragment: Cache Storage ignores fragments when matching, so "#part-N" keys all collapse
  // into one entry (every piece overwrote the last, and files over one piece were assembled from copies of it).
  const partKey = (i) => `${url}${url.includes('?') ? '&' : '?'}skinsense-part=${size}-${i}`;

  for (let i = 0; i < count; i += 1) {
    const start = i * CHUNK_BYTES;
    const end = Math.min(size, start + CHUNK_BYTES) - 1;
    if (await partCache.match(partKey(i))) {
      onBytes(end - start + 1);
      continue;
    }
    const blob = await fetchChunk(url, start, end, fetchFn, wait);
    await partCache.put(partKey(i), new Response(blob));
    onBytes(blob.size);
  }

  const blobs = [];
  for (let i = 0; i < count; i += 1) blobs.push(await (await partCache.match(partKey(i))).blob());
  await modelCache.put(
    cacheKey,
    new Response(new Blob(blobs), {
      headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(size) },
    })
  );
  for (let i = 0; i < count; i += 1) await partCache.delete(partKey(i));
  await partCache.delete(url); // the single stale "#part-N" piece left by the old fragment keys, if any
}

/** True when the cached copy is known to be the wrong size (offline, or a file the server cannot size, counts as fine). */
async function cachedCopyIsBroken(cached, url, fetchFn) {
  const size = await remoteSize(url, fetchFn);
  return size !== null && (await cached.blob()).size !== size;
}

/**
 * Downloads a list of model files with one combined, never-decreasing progress figure.
 * @param {{url:string, cacheKey:string}[]} files
 * @param {(loaded:number,total:number)=>void} onProgress
 */
export async function downloadAll(files, { modelCache, partCache, onProgress, fetchFn = fetch, wait = sleep }) {
  const sized = [];
  for (const f of files) {
    const cached = await modelCache.match(f.cacheKey);
    // A copy assembled by the old fragment-keyed download is several copies of its first piece, so its size is wrong.
    // Measure the bytes, not the stored Content-Length header (that was written with the right size), and re-download.
    if (cached && (await cachedCopyIsBroken(cached, f.url, fetchFn))) {
      await modelCache.delete(f.cacheKey);
    } else if (cached) {
      sized.push({ ...f, size: 0, cached: true });
      continue;
    }
    const size = await remoteSize(f.url, fetchFn);
    if (size) sized.push({ ...f, size }); // a file we cannot size is left to the model loader's own fetch
  }
  const todo = sized.filter((f) => !f.cached);
  const total = todo.reduce((s, f) => s + f.size, 0);
  if (!total) return;

  let loaded = 0;
  let reported = -1;
  const onBytes = (n) => {
    loaded += n;
    if (loaded > reported) {
      reported = loaded;
      onProgress(Math.min(loaded, total), total);
    }
  };
  onProgress(0, total);
  for (const f of todo) {
    await downloadFile({ ...f, modelCache, partCache, onBytes, fetchFn, wait });
  }
}
