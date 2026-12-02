import { useTranslation } from 'react-i18next';
import { Lightbulb } from 'lucide-react';
import { QUESTIONS, toggleSentence } from './symptomQuestions';

// The text model only helps when the description says what the photo cannot show: where it is, what started it,
// how long it has been there, whether others have it (documentation/TEXT_FUSION.md). A bare "mujhe kharish ho rahi
// hai" changes almost nothing. So the symptom step shows an example and asks those questions as tap-to-add answers:
// each chip adds (or, tapped again, removes) a short sentence in the app's language; the text stays editable.
// "single" questions keep one answer: picking another replaces it.
export default function SymptomPrompts({ value, onChange }) {
  const { t } = useTranslation();
  return (
    <div className="mb-4" data-testid="symptom-prompts">
      <div className="notice notice-info mb-4">
        <Lightbulb size={17} className="shrink-0 mt-0.5 text-brand-600" />
        <div>
          <p className="text-meta font-semibold text-ink-950 m-0">{t('symptomPrompts.exampleTitle')}</p>
          <p className="text-body text-ink-800 m-0 mt-1" dir="auto">{t('symptomPrompts.example')}</p>
        </div>
      </div>
      <p className="text-meta text-ink-600 m-0 mb-3">{t('symptomPrompts.hint')}</p>
      <div className="flex flex-col gap-3">
        {QUESTIONS.map((q) => (
          <div key={q.id} role="group" aria-label={t(`symptomPrompts.q.${q.id}`)}>
            <p className="text-meta font-semibold text-ink-800 m-0 mb-1.5">{t(`symptomPrompts.q.${q.id}`)}</p>
            <div className="flex flex-wrap gap-2">
              {q.options.map((o) => {
                const sentence = t(`symptomPrompts.s.${o}`);
                const on = value.includes(sentence);
                return (
                  <button
                    key={o}
                    type="button"
                    aria-pressed={on}
                    onClick={() => {
                      let next = value;
                      if (q.single && !on) {
                        for (const other of q.options) {
                          const s = t(`symptomPrompts.s.${other}`);
                          if (other !== o && next.includes(s)) next = toggleSentence(next, s);
                        }
                      }
                      onChange(toggleSentence(next, sentence));
                    }}
                    className={`chip ${on ? 'chip-on' : ''}`}
                  >
                    {t(`symptomPrompts.o.${o}`)}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
