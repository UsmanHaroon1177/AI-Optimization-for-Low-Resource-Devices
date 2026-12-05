// Checks the browser text-encoder path (onnxruntime-web + the transformers.js tokenizer) against the Python one
// (inference/text_encoder.py): token ids and embeddings for a few sentences. Needs the built encoder folder.
//   node scripts/check_symptom_text_parity.mjs <model_dir> <python_reference.json> [head.json]
// The reference holds texts, ids, emb (and shift, if a head is given) from the Python side.
import fs from 'node:fs';
import path from 'node:path';
import * as ort from 'onnxruntime-web';
import { encodeTexts, textShift } from '../src/ondevice/symptomTextCore.js';

const [dir, refPath, headPath] = process.argv.slice(2);
const tokenizerJSON = JSON.parse(fs.readFileSync(path.join(dir, 'tokenizer.json'), 'utf8'));
const meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8'));
ort.env.wasm.numThreads = 1;
const t0 = Date.now();
const session = await ort.InferenceSession.create(fs.readFileSync(path.join(dir, 'model_quantized.onnx')), {
  executionProviders: ['wasm'],
  externalData: [{ path: 'model_quantized.onnx_data', data: fs.readFileSync(path.join(dir, 'model_quantized.onnx_data')) }],
});
console.log(`session ${Date.now() - t0} ms; inputs ${session.inputNames.join(',')}`);
const ref = JSON.parse(fs.readFileSync(refPath, 'utf8'));
const { ids, embeddings } = await encodeTexts(ort, session, tokenizerJSON, meta.prompt, ref.texts);
let worstCos = 1;
ref.texts.forEach((t, i) => {
  const same = JSON.stringify(ids[i]) === JSON.stringify(ref.ids[i]);
  const e = embeddings[i];
  const cos = e.reduce((s, v, k) => s + v * ref.emb[i][k], 0);
  worstCos = Math.min(worstCos, cos);
  console.log(`${same ? 'ids same' : 'IDS DIFFER'}  cos ${cos.toFixed(5)}  ${t.slice(0, 40)}`);
  if (!same) console.log('  js', ids[i].slice(0, 20).join(','), '\n  py', ref.ids[i].slice(0, 20).join(','));
});
console.log(`worst cosine ${worstCos.toFixed(5)}`);
if (headPath && ref.shift) {
  const head = JSON.parse(fs.readFileSync(headPath, 'utf8'));
  const worst = Math.max(...embeddings.map((e, i) => Math.max(...textShift(head, e).map((v, k) => Math.abs(v - ref.shift[i][k])))));
  console.log(`text shift vs Python: max abs diff ${worst.toExponential(2)}`);
}
