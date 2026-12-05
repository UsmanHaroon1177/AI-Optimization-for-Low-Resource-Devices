// Main-thread client for the symptom-text worker: one request at a time, worker closed afterwards (memory).
import { SYMPTOM_TEXT_DIR, MODEL_CACHE } from './config';
import { keepAwake } from './keepAwake';

/** True when the text model is already on the phone (no download needed, works offline). */
export async function symptomModelCached() {
  if (typeof caches === 'undefined') return false;
  const cache = await caches.open(MODEL_CACHE);
  return Boolean(await cache.match(`${SYMPTOM_TEXT_DIR}/model_quantized.onnx_data`));
}

/** The text's shift for the 7 disease classes ({shift, version, classes, ms}); downloads the model the first time. */
export function symptomShift(text, onProgress) {
  const worker = new Worker(new URL('./symptomText.worker.js', import.meta.url), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === 'progress') {
        keepAwake();
        onProgress?.(data.loaded, data.total);
      } else if (data.type === 'result') {
        resolve(data);
      } else if (data.type === 'error') {
        reject(new Error(data.message));
      }
    };
    worker.onerror = (e) => reject(new Error(e.message || 'symptom text worker failed'));
    worker.postMessage({ id: 1, type: 'shift', text });
  }).finally(() => worker.terminate());
}
