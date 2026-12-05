// Combines the on-device image prediction with the symptom text's shift, like /predict does on the server: the photo
// checks already ran on the image; the disease probabilities move; the photo-only result is kept beside the new one.
import { softmax, entropy, logSumExp, assessPrediction } from './preprocess';
import { logSoftmax } from './symptomTextCore';

export function fusePrediction(imagePrediction, imageLogits, shift, guards, classNames) {
  const fused = logSoftmax(imageLogits).map((v, k) => v + shift[k]);
  const probs = softmax(fused);
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const [top, topIdx] = order[0];
  // energy stays the image's: whether the photo is in-distribution does not depend on the text
  const status = assessPrediction(top, top - order[1][0], entropy(probs), logSumExp(imageLogits), guards);
  const allScores = {};
  classNames.forEach((name, i) => { allScores[name] = Math.round(probs[i] * 1e4) / 1e4; });
  const { top_condition, confidence_score, status: imageStatus, all_scores } = imagePrediction;
  return {
    ...imagePrediction,
    top_condition: status === 'classified' ? classNames[topIdx] : 'No Disease / Inconclusive',
    confidence_score: Math.round(top * 1e4) / 1e4,
    status,
    all_scores: allScores,
    text_used: true,
    image_only: { top_condition, confidence_score, status: imageStatus, all_scores },
  };
}
