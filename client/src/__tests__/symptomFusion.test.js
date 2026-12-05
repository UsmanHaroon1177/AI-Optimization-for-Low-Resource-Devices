/**
 * On-device symptom-text fusion (ondevice/symptomFusion.js, symptomTextCore.js): the same maths as
 * inference/symptom_fusion.py, checked on a small hand-made text model.
 */
import { describe, it, expect } from 'vitest';
import { fusePrediction } from '../ondevice/symptomFusion';
import { combineSymptomText, textShift, logSoftmax, MAX_TEXT_CHARS } from '../ondevice/symptomTextCore';

const CLASSES = ['Vitiligo', 'Melasma', 'Psoriasis', 'Eczema', 'Tinea', 'Contact Dermatitis', 'Seborrheic Dermatitis'];
const GUARDS = { low_confidence_threshold: 0.3, ood_entropy_threshold: 1.65, ood_margin_threshold: 0.08, ood_energy_threshold: 2.25 };
// reads every embedding with a positive first component as evidence for Tinea
const HEAD = {
  lambda: 1.0,
  weight: CLASSES.map((_, k) => [k === 4 ? 5 : 0, 0, 0, 0]),
  bias: Array(7).fill(0),
  log_prior: Array(7).fill(Math.log(1 / 7)),
};
const IMAGE_LOGITS = [0, 0, 0, 3.0, 2.6, 0, 0]; // Eczema first, Tinea second
const IMAGE_PREDICTION = {
  model_version: 'mnv3l-test-onnx', top_condition: 'Eczema', confidence_score: 0.5, status: 'classified',
  all_scores: { Eczema: 0.5 }, telemetry: { device_type: 'browser-wasm' },
};

describe('textShift', () => {
  it('SUCCESS: a text at the prior changes nothing', () => {
    textShift(HEAD, [0, 0, 0, 0]).forEach((v) => expect(Math.abs(v)).toBeLessThan(1e-12));
  });
});

describe('fusePrediction', () => {
  it('SUCCESS: the text moves the result and keeps the photo-only one', () => {
    const fused = fusePrediction(IMAGE_PREDICTION, IMAGE_LOGITS, textShift(HEAD, [1, 0, 0, 0]), GUARDS, CLASSES);
    expect(fused.top_condition).toBe('Tinea');
    expect(fused.text_used).toBe(true);
    expect(fused.image_only.top_condition).toBe('Eczema');
    expect(fused.model_version).toBe('mnv3l-test-onnx');
    const total = Object.values(fused.all_scores).reduce((s, v) => s + v, 0);
    expect(Math.abs(total - 1)).toBeLessThan(1e-3);
  });

  it('SUCCESS: a zero shift reproduces the image probabilities', () => {
    const fused = fusePrediction(IMAGE_PREDICTION, IMAGE_LOGITS, Array(7).fill(0), GUARDS, CLASSES);
    const expected = logSoftmax(IMAGE_LOGITS).map(Math.exp);
    CLASSES.forEach((c, i) => expect(fused.all_scores[c]).toBeCloseTo(expected[i], 4));
  });
});

describe('combineSymptomText', () => {
  it('SUCCESS: matches what the server stores for voice + typed text', () => {
    expect(combineSymptomText('mujhe kharish hai', 'groin')).toBe('mujhe kharish hai [Written note: groin]');
    expect(combineSymptomText(null, '  red  patch ')).toBe('red patch');
    expect(combineSymptomText('', '')).toBe('');
    expect(combineSymptomText('x'.repeat(3000), '')).toHaveLength(MAX_TEXT_CHARS);
  });
});
