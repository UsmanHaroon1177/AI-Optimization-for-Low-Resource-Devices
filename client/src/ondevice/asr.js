// Main-thread client for the Whisper worker.
import { keepAwake } from './keepAwake';

let worker = null;
let modelWanted = false; // a voice note asked for the model itself, not just its files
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

export function loadAsr() {
  modelWanted = true;
  return call({ type: 'load' });
}

/**
 * Downloads Whisper's files into Cache Storage without loading the model, so a voice note recorded later works offline.
 * Storing the files takes little memory; loading the model takes well over 1 GB, which only a voice note pays for.
 * The worker is closed afterwards unless a voice note started needing the model in the meantime.
 */
export async function prefetchAsr() {
  const res = await call({ type: 'prefetch' });
  if (!modelWanted) releaseAsr();
  return res;
}

/**
 * Closes the Whisper worker so the memory it holds (well over 1 GB once loaded, far more than its 330 MB of files) is
 * given back before the next model loads. The files stay cached, so the next voice note loads it again from disk.
 * Safe to call at any time; pending calls are rejected.
 */
export function releaseAsr() {
  if (!worker) return;
  worker.terminate();
  worker = null;
  modelWanted = false;
  for (const p of pending.values()) p.reject(new Error('Speech model released'));
  pending.clear();
}

/**
 * Closes the worker only if the model itself was asked for (a voice note). A worker that is just downloading the files
 * (prefetchAsr) uses little memory, so it carries on in the background, even after the screening page closes, and
 * closes itself when the download ends; on a slow connection that can take minutes.
 */
export function releaseAsrModel() {
  if (modelWanted) releaseAsr();
}

/** @param {Float32Array} audio 16 kHz mono PCM */
export async function transcribeOnDevice(audio) {
  modelWanted = true;
  const copy = audio.slice();
  const res = await call({ type: 'transcribe', audio: copy }, [copy.buffer]);
  return { text: res.text, ms: res.ms, device: res.device };
}
