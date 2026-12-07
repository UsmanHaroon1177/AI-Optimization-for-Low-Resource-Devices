// Main-thread client for the Whisper worker.
import { keepAwake } from './keepAwake';

let worker = null;
let nextId = 1;
const pending = new Map();
const progressListeners = new Set();

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL('./asr.worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }) => {
      if (data.type === 'progress') {
        keepAwake();
        progressListeners.forEach((fn) => fn(data));
        return;
      }
      const p = pending.get(data.id);
      if (!p) return;
      pending.delete(data.id);
      if (data.type === 'error') p.reject(new Error(data.message));
      else p.resolve(data);
    };
  }
  return worker;
}

function call(msg, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    getWorker().postMessage({ ...msg, id }, transfer);
  });
}

export function onAsrProgress(fn) {
  progressListeners.add(fn);
  return () => progressListeners.delete(fn);
}

export const loadAsr = () => call({ type: 'load' });

/**
 * Closes the Whisper worker so the memory it holds (well over 1 GB once loaded, far more than its 330 MB of files) is
 * given back before the next model loads. The files stay cached, so the next voice note loads it again from disk.
 * Safe to call at any time; pending calls are rejected.
 */
export function releaseAsr() {
  if (!worker) return;
  worker.terminate();
  worker = null;
  for (const p of pending.values()) p.reject(new Error('Speech model released'));
  pending.clear();
}

/** @param {Float32Array} audio 16 kHz mono PCM */
export async function transcribeOnDevice(audio) {
  const copy = audio.slice();
  const res = await call({ type: 'transcribe', audio: copy }, [copy.buffer]);
  return { text: res.text, ms: res.ms, device: res.device };
}
