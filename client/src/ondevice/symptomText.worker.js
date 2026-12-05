// Runs the English + Urdu EmbeddingGemma 2 text encoder (8-bit, ~250 MB; the same files as the server) off the main
// thread and returns the symptom text's shift for the skin model. Files come from our own origin, are downloaded once
// into Cache Storage, and the worker is closed after each use so the ~0.5 GB it needs is given back.
import * as ort from 'onnxruntime-web/wasm';
import { SYMPTOM_TEXT_DIR, ORT_WASM_PATH, MODEL_CACHE } from './config';
import { encodeTexts, textShift } from './symptomTextCore';

ort.env.wasm.wasmPaths = ORT_WASM_PATH;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

async function fetchCached(url, onProgress) {
  const cache = await caches.open(MODEL_CACHE);
  const hit = await cache.match(url);
  if (hit) return hit;
  // no-store: Cache Storage keeps the copy; the HTTP cache would hold a second 250 MB one (see asr.worker.js)
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to download ${url} (${res.status})`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    if (onProgress && total) onProgress(loaded, total);
  }
  const body = new Blob(chunks, { type: res.headers.get('content-type') || 'application/octet-stream' });
  const stored = new Response(body, { headers: { 'content-type': body.type, 'content-length': String(body.size) } });
  await cache.put(url, stored.clone());
  return stored;
}

let loaded = null;

async function load() {
  if (!loaded) {
    const f = (name, progress) => fetchCached(`${SYMPTOM_TEXT_DIR}/${name}`, progress);
    const [meta, head, tokenizerJSON, graph] = await Promise.all([
      f('meta.json').then((r) => r.json()),
      f('head.json').then((r) => r.json()),
      f('tokenizer.json').then((r) => r.json()),
      f('model_quantized.onnx').then((r) => r.arrayBuffer()),
    ]);
    const data = await f('model_quantized.onnx_data', (l, t) => self.postMessage({ type: 'progress', loaded: l, total: t }))
      .then((r) => r.arrayBuffer());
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
