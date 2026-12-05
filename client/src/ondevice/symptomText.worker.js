// Runs the English + Urdu EmbeddingGemma 2 text encoder (8-bit, ~250 MB; the same files as the server) off the main
// thread and returns the symptom text's shift for the skin model. Files come from the model origin (VITE_MODEL_BASE,
// default the app's own), are downloaded once into Cache Storage in resumable pieces, and the worker is closed after
// each use so the ~0.5 GB it needs is given back.
import * as ort from 'onnxruntime-web/wasm';
import { SYMPTOM_TEXT_DIR, SYMPTOM_TEXT_FILES, ORT_WASM_PATH, MODEL_CACHE } from './config';
import { downloadAll, PART_CACHE } from './resumableDownload';
import { encodeTexts, textShift } from './symptomTextCore';

ort.env.wasm.wasmPaths = ORT_WASM_PATH;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const fileUrl = (name) => `${SYMPTOM_TEXT_DIR}/${name}`;

// Download the files in small resumable pieces into Cache Storage first (resumableDownload.js, as for Whisper), so a
// phone that sleeps or loses the connection continues instead of restarting 250 MB. Best effort: without Cache
// Storage or Range support, getFile below downloads the files directly.
async function prefetch() {
  if (typeof caches === 'undefined') return;
  try {
    navigator.storage?.persist?.().catch(() => {});
    await downloadAll(SYMPTOM_TEXT_FILES.map((f) => ({ url: fileUrl(f), cacheKey: fileUrl(f) })), {
      modelCache: await caches.open(MODEL_CACHE),
      partCache: await caches.open(PART_CACHE),
      onProgress: (loaded, total) => self.postMessage({ type: 'progress', loaded, total }),
      fetchFn: (url, init) => fetch(url, init),
    });
  } catch (err) {
    console.warn('Resumable symptom-model download failed, falling back to a direct download:', err);
  }
}

async function getFile(name) {
  const url = fileUrl(name);
  const cache = typeof caches === 'undefined' ? null : await caches.open(MODEL_CACHE);
  const hit = cache && (await cache.match(url));
  if (hit) return hit;
  // no-store: Cache Storage keeps the copy; the HTTP cache would hold a second 250 MB one (see asr.worker.js)
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to download ${url} (${res.status})`);
  if (cache) await cache.put(url, res.clone());
  return res;
}

let loaded = null;

async function load() {
  if (!loaded) {
    await prefetch();
    const [meta, head, tokenizerJSON, graph, data] = await Promise.all([
      getFile('meta.json').then((r) => r.json()),
      getFile('head.json').then((r) => r.json()),
      getFile('tokenizer.json').then((r) => r.json()),
      getFile('model_quantized.onnx').then((r) => r.arrayBuffer()),
      getFile('model_quantized.onnx_data').then((r) => r.arrayBuffer()),
    ]);
    const session = await ort.InferenceSession.create(graph, {
      executionProviders: ['wasm'],
      externalData: [{ path: 'model_quantized.onnx_data', data }],
    });
    loaded = { session, meta, head, tokenizerJSON };
  }
  return loaded;
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === 'shift') {
      const { session, meta, head, tokenizerJSON } = await load();
      const t0 = performance.now();
      const { embeddings } = await encodeTexts(ort, session, tokenizerJSON, meta.prompt, [data.text]);
      self.postMessage({ id, type: 'result', shift: textShift(head, embeddings[0]), version: head.version,
        classes: head.classes, ms: Math.round(performance.now() - t0) });
    }
  } catch (err) {
    self.postMessage({ id, type: 'error', message: err?.message || String(err) });
  }
};
