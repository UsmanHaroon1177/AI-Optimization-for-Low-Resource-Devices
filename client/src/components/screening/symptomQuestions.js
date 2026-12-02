// The symptom step's questions (labels and sentences in i18n symptomPrompts.*) and the add/remove helper.
// "single" questions keep one answer: picking another replaces it.
export const QUESTIONS = [
  { id: 'where', options: ['face', 'scalp', 'hands', 'feet', 'groin', 'elbowsKnees', 'body'] },
  { id: 'itch', options: ['itchLot', 'itchLittle', 'itchNo'], single: true },
  { id: 'look', options: ['red', 'white', 'dark', 'scaly', 'ring', 'blisters'] },
  { id: 'since', options: ['days', 'weeks', 'months', 'childhood'], single: true },
  { id: 'trigger', options: ['newProduct', 'sun', 'heatSweat', 'winter'] },
  { id: 'others', options: ['homeToo', 'family'] },
];

export function toggleSentence(text, sentence) {
  if (text.includes(sentence)) {
    return text.replace(sentence, '').replace(/\s{2,}/g, ' ').trim();
  }
  const base = text.trim();
  return base ? `${base} ${sentence}` : sentence;
}
