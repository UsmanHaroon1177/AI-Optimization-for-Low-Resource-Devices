// Runs our Urdu whisper-small fine-tune (int8 ONNX, ~330 MB) off the main thread with transformers.js.
// Model files come from our own origin (no Hugging Face Hub calls) and stay in the browser cache for offline use.
// Backend: WebAssembly. The int8 (q8) graph is not suited to the WebGPU backend - in testing it hung and crashed the
// tab even on a desktop RTX GPU - and WebGPU support on phones is patchy anyway.
import { pipeline, env } from '@huggingface/transformers';
import { WHISPER_MODEL_ROOT, WHISPER_MODEL_ID, WHISPER_FILES, ORT_WASM_PATH } from './config';
import { downloadAll, PART_CACHE } from './resumableDownload';

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = WHISPER_MODEL_ROOT;
env.useBrowserCache = true;
// transformers.js keeps the files in Cache Storage; skip the HTTP disk cache, which would hold a second 330 MB copy
// and fails outright (ERR_CACHE_WRITE_FAILURE) when it is small, as on phones low on space.
env.fetch = (url, init) => fetch(url, { ...init, cache: 'no-store' });
env.backends.onnx.wasm.wasmPaths = ORT_WASM_PATH;
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let asrPromise = null;

// Where transformers.js looks a file up in its cache: pathJoin(localModelPath, `${modelId}/${file}`).
const fileUrl = (file) => `${WHISPER_MODEL_ROOT.replace(/\/$/, '')}/${WHISPER_MODEL_ID}/${file}`;

// Fetch the model files in small resumable pieces first, so an interrupted download (phone asleep, app switched,
// connection lost) continues instead of restarting, and report one combined progress figure. Best effort: when Cache
// Storage or Range requests are unavailable, transformers.js downloads the files itself as before.
let prefetched = false;
let prefetchPromise = null;
// One download at a time: a voice note that starts while the background download (type 'prefetch') is running waits
// for the same download instead of starting a second one. A failed attempt can be retried by the next call.
function prefetch() {
  if (!prefetchPromise) {
    prefetchPromise = downloadFiles().finally(() => {
      if (!prefetched) prefetchPromise = null;
    });
  }
  return prefetchPromise;
}
async function downloadFiles() {
  if (typeof caches === 'undefined') return;
  try {
    navigator.storage?.persist?.().catch(() => {});
    await downloadAll(
      WHISPER_FILES.map((f) => ({ url: fileUrl(f), cacheKey: fileUrl(f) })),
      {
        modelCache: await caches.open(env.cacheKey),
        partCache: await caches.open(PART_CACHE),
        onProgress: (loaded, total) => self.postMessage({ type: 'progress', file: 'whisper', loaded, total }),
        fetchFn: (url, init) => fetch(url, init),
      }
    );
    prefetched = true;
  } catch (err) {
    console.warn('Resumable model download failed, falling back to the default loader:', err);
  }
}

// Fallback progress (when the resumable download did not run): combine transformers.js's per-file events so the
// figure is one total that only grows, instead of jumping between files.
const fileProgress = new Map();
let highWater = 0;

function load() {
  if (!asrPromise) {
    const progress_callback = (p) => {
      if (p.status !== 'progress' || prefetched) return;
      fileProgress.set(p.file, { loaded: p.loaded, total: p.total });
      let loaded = 0;
      let total = 0;
      for (const v of fileProgress.values()) {
        loaded += v.loaded;
        total += v.total;
      }
      highWater = Math.max(highWater, loaded);
      self.postMessage({ type: 'progress', file: 'whisper', loaded: Math.min(highWater, total), total });
    };
    asrPromise = prefetch()
      .then(() =>
        pipeline('automatic-speech-recognition', WHISPER_MODEL_ID, {
          dtype: 'q8',
          device: 'wasm',
          // Files already in Cache Storage (the usual case): no progress callback, so transformers.js reads each file
          // in one go instead of streaming it in small pieces into a buffer, which leaves a whole file's worth of
          // pieces for the garbage collector on top of the copy it keeps.
          ...(prefetched ? {} : { progress_callback }),
        })
      )
      .catch((err) => {
        asrPromise = null;
        throw err;
      });
  }
  return asrPromise;
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === 'prefetch') {
      // Store the files only: little memory, unlike loading the model (see asr.js prefetchAsr)
      await prefetch();
      self.postMessage({ id, type: 'prefetched', cached: prefetched });
    } else if (type === 'load') {
      await load();
      self.postMessage({ id, type: 'loaded', device: 'wasm' });
    } else if (type === 'transcribe') {
      const asr = await load();
      const t0 = performance.now();
      // The server also transcribes everything as Urdu (server.py /transcribe): this model is an Urdu fine-tune.
      const out = await asr(data.audio, { language: 'urdu', task: 'transcribe', chunk_length_s: 30 });
      self.postMessage({ id, type: 'result', text: (out.text || '').trim(), ms: Math.round(performance.now() - t0), device: 'wasm' });
    }
  } catch (err) {
    self.postMessage({ id, type: 'error', message: err?.message || String(err) });
  }
};
