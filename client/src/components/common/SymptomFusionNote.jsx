import { useTranslation } from 'react-i18next';
import { MessageSquare } from 'lucide-react';

// Shown under the reading when the patient's symptom text was combined with the photo: says so, and gives the
// photo-only result so the change the text made is visible. Server results carry image_only_* columns; results
// still on the phone carry the prediction's image_only object.
export default function SymptomFusionNote({ data }) {
  const { t } = useTranslation();
  const condition = data?.image_only_condition ?? data?.image_only?.top_condition;
  if (!data?.text_used || !condition) return null;
  const percent = Math.round((Number(data.image_only_confidence ?? data.image_only?.confidence_score) || 0) * 100);
  return (
    <div className="text-meta text-ink-600 mt-4" data-testid="symptom-fusion-note">
      <p className="m-0 flex items-center gap-1.5">
        <MessageSquare size={13} className="shrink-0" />
        {t('results.textUsed')}
      </p>
      <p className="m-0 mt-1 tnum">
        {t('results.photoOnly', { condition, percent })}
      </p>
    </div>
  );
}
