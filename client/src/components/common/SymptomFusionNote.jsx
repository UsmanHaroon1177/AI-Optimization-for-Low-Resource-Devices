import { useTranslation } from 'react-i18next';
import { MessageSquare } from 'lucide-react';

// Shown under the reading when the patient's symptom text was combined with the photo (server screenings only):
// says so, and gives the photo-only result so the change the text made is visible.
export default function SymptomFusionNote({ data }) {
  const { t } = useTranslation();
  if (!data?.text_used || !data.image_only_condition) return null;
  const percent = Math.round((Number(data.image_only_confidence) || 0) * 100);
  return (
    <div className="text-meta text-ink-600 mt-4" data-testid="symptom-fusion-note">
      <p className="m-0 flex items-center gap-1.5">
        <MessageSquare size={13} className="shrink-0" />
        {t('results.textUsed')}
      </p>
      <p className="m-0 mt-1 tnum">
        {t('results.photoOnly', { condition: data.image_only_condition, percent })}
      </p>
    </div>
  );
}
