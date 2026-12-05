// The seven conditions the skin model knows (same list and order as server/src/utils/conditions.js and the model).
// A clinician's correction to one of these can become a retraining label; "Other" is stored but not used for training.
export const CONDITIONS = [
  'Vitiligo',
  'Melasma',
  'Psoriasis',
  'Eczema',
  'Tinea',
  'Contact Dermatitis',
  'Seborrheic Dermatitis',
];

export const OTHER_CONDITION = '__other__';

/** Splits a stored corrected diagnosis into the select's value and the free-text "other" field. */
export function splitDiagnosis(stored) {
  const text = (stored || '').trim();
  if (!text) return { choice: '', other: '' };
  const match = CONDITIONS.find((c) => c.toLowerCase() === text.toLowerCase());
  return match ? { choice: match, other: '' } : { choice: OTHER_CONDITION, other: text };
}
