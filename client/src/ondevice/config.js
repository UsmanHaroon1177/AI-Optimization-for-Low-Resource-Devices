// Where the PWA finds its on-device models. Paths are versioned because the reverse proxy serves /models/* as
// immutable: ship a new model under a new folder name instead of overwriting files.
// VITE_MODEL_BASE moves the (~350 MB) model files to another origin (the backend VM) when the app itself is on Vercel.
// Empty = same origin as the app.
const MODEL_BASE = (import.meta.env.VITE_MODEL_BASE || '').replace(/\/+$/, '');
export const SKIN_MODEL_DIR = `${MODEL_BASE}/models/skin-v6`;
export const WHISPER_MODEL_ROOT = `${MODEL_BASE}/models/`;
export const WHISPER_MODEL_ID = 'whisper-small-ur-v1';
// Every file transformers.js loads for this model (dtype q8). Fetched up front, in resumable pieces, by asr.worker.js.
export const WHISPER_FILES = [
  'config.json',
  'generation_config.json',
  'preprocessor_config.json',
  'tokenizer_config.json',
  'tokenizer.json',
  'onnx/encoder_model_quantized.onnx',
  'onnx/decoder_model_merged_quantized.onnx',
];
// English + Urdu EmbeddingGemma 2 text encoder and the symptom-text model (~250 MB; built at deploy time, not in Git).
// Fetched in resumable pieces by symptomText.worker.js.
export const SYMPTOM_TEXT_DIR = `${MODEL_BASE}/models/symptom-text-v1`;
export const SYMPTOM_TEXT_FILES = ['meta.json', 'head.json', 'tokenizer.json', 'model_quantized.onnx', 'model_quantized.onnx_data'];
export const ORT_WASM_PATH = '/ort/';
export const MODEL_CACHE = 'skinsense-models-v1';
