// Symptom text -> EmbeddingGemma 2 embedding -> late fusion with the skin model, without any browser APIs, so the same
// code runs in the worker and in Node checks. Mirrors inference/text_encoder.py and inference/symptom_fusion.py.
import { PreTrainedTokenizer } from '@huggingface/transformers';

let tokenizer = null;
let tokenizerSource = null;

function getTokenizer(tokenizerJSON) {
  if (tokenizer === null || tokenizerSource !== tokenizerJSON) {
    tokenizer = new PreTrainedTokenizer(tokenizerJSON, {});
    tokenizerSource = tokenizerJSON;
  }
  return tokenizer;
}

/** L2-normalised sentence embeddings, as text_encoder.TextEncoder.encode (classification prompt, max 256 tokens). */
export async function encodeTexts(ort, session, tokenizerJSON, prompt, texts, maxLen = 256) {
  const tok = getTokenizer(tokenizerJSON);
  const ids = texts.map((t) => tok.encode(prompt + t).slice(0, maxLen));
  const n = Math.max(...ids.map((x) => x.length));
  const inputIds = new BigInt64Array(texts.length * n);
  const mask = new BigInt64Array(texts.length * n);
  ids.forEach((row, i) => row.forEach((v, j) => { inputIds[i * n + j] = BigInt(v); mask[i * n + j] = 1n; }));
  const feeds = {
    input_ids: new ort.Tensor('int64', inputIds, [texts.length, n]),
    attention_mask: new ort.Tensor('int64', mask, [texts.length, n]),
  };
  for (const name of ['image_features', 'video_features', 'audio_features']) {
    if (session.inputNames.includes(name)) feeds[name] = new ort.Tensor('float32', new Float32Array(0), [0, 512]);
  }
  const out = await session.run(feeds, ['sentence_embedding']);
  const data = out.sentence_embedding.data;
  const dim = out.sentence_embedding.dims[1];
  const embeddings = texts.map((_, i) => {
    const e = Array.from(data.subarray(i * dim, (i + 1) * dim));
    const norm = Math.sqrt(e.reduce((s, v) => s + v * v, 0));
    return e.map((v) => v / norm);
  });
  return { ids, embeddings };
}

// ── Late fusion (inference/symptom_fusion.py) ─────────────────────────────────────────────────────────────────────
export const MAX_TEXT_CHARS = 2000;

/** The symptom text exactly as the server sees it: voice transcript, then the typed note (screeningController). */
export function combineSymptomText(transcript, typed) {
  const v = (transcript || '').trim();
  const w = (typed || '').trim();
  const text = v && w ? `${v}\n\n[Written note: ${w}]` : v || w;
  return text.split(/\s+/).filter(Boolean).join(' ').slice(0, MAX_TEXT_CHARS);
}

export function logSoftmax(z) {
  const m = Math.max(...z);
  const lse = m + Math.log(z.reduce((s, v) => s + Math.exp(v - m), 0));
  return z.map((v) => v - lse);
}

/** lambda * (log p_text - log prior) for one L2-normalised embedding. */
export function textShift(head, embedding) {
  const z = head.weight.map((row, k) => row.reduce((s, w, j) => s + w * embedding[j], head.bias[k]));
  return logSoftmax(z).map((v, k) => head.lambda * (v - head.log_prior[k]));
}
