// The seven conditions the skin model is trained on, in the model's output order (inference/server.py CLASS_NAMES).
// numeric_label in a retraining manifest is the index into this list, as in data/processed/*.csv.
const CONDITIONS = [
  'Vitiligo',
  'Melasma',
  'Psoriasis',
  'Eczema',
  'Tinea',
  'Contact Dermatitis',
  'Seborrheic Dermatitis',
];

/** The canonical condition name for `name` (case and spacing ignored), or null when it is not one of the seven. */
function canonicalCondition(name) {
  if (typeof name !== 'string') return null;
  const wanted = name.trim().replace(/\s+/g, ' ').toLowerCase();
  return CONDITIONS.find((c) => c.toLowerCase() === wanted) || null;
}

module.exports = { CONDITIONS, canonicalCondition };
