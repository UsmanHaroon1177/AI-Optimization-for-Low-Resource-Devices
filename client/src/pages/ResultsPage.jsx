import { useEffect, useState } from 'react';
import { useParams, Link, useNavigate } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { useScreening } from '../hooks/useScreening';
import { getConfidenceColor } from '../utils/imageValidation';
import SymptomFusionNote from '../components/common/SymptomFusionNote';
import {
  MapPin,
  Plus,
  AlertTriangle,
  Clock,
  Eye,
  ShieldAlert,
  CheckCircle2,
  XCircle,
  PenLine,
  Stethoscope,
  Mic,
  Info,
  FlaskConical,
  Smartphone,
  CloudOff,
} from 'lucide-react';

const OUT_OF_SCOPE_THRESHOLD = 0.3;
const LOW_CONFIDENCE_THRESHOLD = 0.6;
const SCALE_TICKS = [30, 60, 80];

// A screening analysed on the phone and not uploaded yet, shaped like GET /screening/:id/results.
async function loadLocalResult(localId) {
  const { getScreening } = await import('../ondevice/outbox');
  const r = await getScreening(localId);
  if (!r) throw new Error('not found');
  if (r.caseId) return { redirect: r.caseId };
  const transcript = [r.transcript, r.text?.trim()].filter(Boolean).join('\n\n') || null;
  return {
    ...r.prediction,
    // same fields as a server result (predictions.image_only_*) when the symptom text was used on the phone
    image_only_condition: r.prediction.image_only?.top_condition ?? null,
    image_only_confidence: r.prediction.image_only?.confidence_score ?? null,
    heatmap_url: r.heatmapBlob ? URL.createObjectURL(r.heatmapBlob) : null,
    transcript_id: r.audioBlob || r.text?.trim() ? 'local' : null,
    transcript_text: transcript,
    transcript_language: r.language,
    pending_sync: true,
  };
}

export default function ResultsPage() {
  const { t } = useTranslation();
  const { caseId, localId } = useParams();
  const navigate = useNavigate();
  const { getResults, loading } = useScreening();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [showHeatmap, setShowHeatmap] = useState(true);

  useEffect(() => {
    if (localId) {
      loadLocalResult(localId)
        .then((d) => (d.redirect ? navigate(`/results/${d.redirect}`, { replace: true }) : setData(d)))
        .catch(() => setError(t('common.error')));
    } else if (caseId) {
      getResults(caseId)
        .then(setData)
        .catch((err) => setError(err.response?.data?.error || t('common.error')));
    }
  }, [caseId, localId, t, navigate]);

  // Loading and Error prioritization: Check error first so failed requests do not hang
  if (error) {
    return (
      <div className="max-w-2xl mx-auto py-12 space-y-4">
        <div className="notice notice-critical" role="alert">
          <AlertTriangle size={18} className="text-conf-critical shrink-0 mt-px" />
          <span className="text-body">{error}</span>
        </div>
        <div className="flex justify-center pt-2">
          <Link to="/screening" className="btn btn-secondary">
            <Plus size={16} /> {t('results.newScreening')}
          </Link>
        </div>
      </div>
    );
  }

  if ((loading && !localId) || !data) {
    return (
      <div className="flex justify-center py-24">
        <div className="w-9 h-9 border-2 border-line-strong border-t-brand-800 rounded-pill animate-spin" />
      </div>
    );
  }

  const isMock = Boolean(
    data.is_mock ||
    data.model_version?.includes('mock') ||
    data.model_version?.includes('UNTRAINED')
  );

  const onDevice = Boolean(data.pending_sync || data.model_version?.includes('onnx'));
  const isOutOfScope = (data.confidence_score || 0) <= OUT_OF_SCOPE_THRESHOLD;
  const isLowConfidence = !isOutOfScope && (data.confidence_score || 0) < LOW_CONFIDENCE_THRESHOLD;
  const confColor = getConfidenceColor(data.confidence_score);
  const confPercent = (data.confidence_score * 100).toFixed(0);
  const allScores = data.all_scores || {};
  const sortedConditions = Object.entries(allScores).sort((a, b) => b[1] - a[1]);

  return (
    <div className="max-w-2xl mx-auto pb-6">
      {/* ── Mock / Demonstration Warning Banner ── */}
      {isMock && (
        <div className="notice notice-caution mb-6">
          <FlaskConical size={19} className="text-conf-caution shrink-0 mt-0.5" />
          <div>
            <h2 className="text-h2 text-ink-950 m-0">{t('results.mockBannerTitle')}</h2>
            <p className="text-body text-ink-800 m-0 mt-0.5">{t('results.mockBannerDesc')}</p>
          </div>
        </div>
      )}

      {data.pending_sync && (
        <div className="notice notice-caution mb-6">
          <CloudOff size={19} className="text-conf-caution shrink-0 mt-0.5" />
          <p className="text-body text-ink-800 m-0">{t('results.pendingSync')}</p>
        </div>
      )}

      {/* ── Report masthead ── */}
      <header className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-1 sm:gap-4 pb-3 border-b-2 border-ink-950">
        <h1 className="text-h1 text-ink-950 m-0">{t('results.title')}</h1>
        {data.inference_time_ms ? (
          <span className="flex items-center gap-1.5 text-meta text-ink-500 shrink-0 tnum">
            <Clock size={13} />
            {t('results.inferenceTime')} {data.inference_time_ms} {t('common.ms')}
            {onDevice && (
              <span className="flex items-center gap-1 ms-2">
                <Smartphone size={13} /> {t('results.onDevice')}
              </span>
            )}
          </span>
        ) : null}
      </header>

      {/* ── The reading ── */}
      <section
        className="border-s-4 ps-5 mt-7"
        style={{ borderColor: confColor }}
        aria-label={t('results.topCondition')}
      >
        <p className="label m-0">{t('results.topCondition')}</p>
        <p className="text-display text-ink-950 m-0 mt-2">
          {isOutOfScope ? t('results.clearOrOutOfScope') : data.top_condition}
        </p>

        <div className="mt-6">
          <div className="flex items-end justify-between gap-4">
            <span className="label m-0">{t('results.confidence')}</span>
            <span className="text-metric tnum" style={{ color: confColor }}>
              {confPercent}%
            </span>
          </div>

          <div className="h-2.5 bg-wash mt-2 overflow-hidden">
            <div
              className="h-full animate-grow"
              style={{ width: `${confPercent}%`, backgroundColor: confColor }}
            />
          </div>
          <div className="relative h-1.5" aria-hidden="true">
            {SCALE_TICKS.map((p) => (
              <span
                key={p}
                className="absolute top-0 w-px h-1.5 bg-line-strong"
                style={{ insetInlineStart: `${p}%` }}
              />
            ))}
          </div>
        </div>

        {isOutOfScope ? (
          <p className="text-meta text-ink-600 mt-3 mb-0">{t('results.outOfScopeNote')}</p>
        ) : isLowConfidence ? (
          <p className="text-meta text-ink-600 mt-3 mb-0">
            {t('results.lowConfidenceNote', { condition: data.top_condition })}
          </p>
        ) : null}

        <SymptomFusionNote data={data} />
      </section>

      {/* ── Qualifier notices ── */}
      {isOutOfScope ? (
        <div className="notice notice-neutral mt-6">
          <Info size={19} className="text-ink-600 shrink-0 mt-0.5" />
          <div>
            <h2 className="text-h2 text-ink-950 m-0">{t('results.outOfScopeTitle')}</h2>
            <p className="text-body text-ink-800 m-0 mt-1">{t('results.outOfScopeDesc')}</p>
          </div>
        </div>
      ) : isLowConfidence ? (
        <div className="notice notice-caution mt-6">
          <ShieldAlert size={19} className="text-conf-caution shrink-0 mt-0.5" />
          <div>
            <h2 className="text-h2 text-ink-950 m-0">{t('results.unidentified')}</h2>
            <p className="text-body text-ink-800 m-0 mt-1">{t('results.unidentifiedDesc')}</p>
          </div>
        </div>
      ) : null}

      {/* ── Grad-CAM heatmap ── */}
      {data.heatmap_url && (
        <section className="panel mt-6">
          <div className="panel-head">
            <h2 className="label m-0 flex items-center gap-2">
              <Eye size={14} className="text-ink-600" />
              {t('results.heatmap')}
            </h2>
            <button
              onClick={() => setShowHeatmap(!showHeatmap)}
              className="text-meta font-semibold text-brand-600 hover:text-brand-800 cursor-pointer bg-transparent border-none p-0"
            >
              {showHeatmap ? 'Hide' : 'Show'}
            </button>
          </div>
          {showHeatmap && (
            <div className="panel-body">
              <div className="rounded-frame overflow-hidden border border-line-strong bg-wash">
                <img
                  src={data.heatmap_url}
                  alt="Grad-CAM Heatmap"
                  className="w-full object-contain max-h-96"
                  onError={(e) => { e.target.style.display = 'none'; }}
                />
              </div>
              <p className="text-meta text-ink-600 mt-3 mb-0">
                {t('results.heatmapDesc')}
                {data.text_used && data.image_only_condition && data.image_only_condition !== data.top_condition
                  ? ` ${t('results.heatmapPhotoOnly', { condition: data.image_only_condition })}` : ''}
              </p>
            </div>
          )}
        </section>
      )}

      {/* ── Full differential ── */}
      <section className="panel mt-6">
        <div className="panel-head">
          <h2 className="label m-0">{t('results.allConditions')}</h2>
        </div>
        <div>
          {sortedConditions.map(([condition, score], i) => {
            const isTop = i === 0 && !isOutOfScope;
            return (
              <div
                key={condition}
                className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5 border-b border-line last:border-b-0"
              >
                <span
                  className={`text-body flex-1 min-w-0 sm:flex-none sm:w-44 ${
                    isTop ? 'font-semibold text-ink-950' : 'text-ink-600'
                  }`}
                >
                  {condition}
                </span>
                <span
                  className={`text-meta w-11 text-end tnum order-2 sm:order-none ${
                    isTop ? 'font-semibold text-ink-950' : 'text-ink-500'
                  }`}
                >
                  {(score * 100).toFixed(0)}%
                </span>
                <div className="w-full order-3 sm:order-none sm:w-auto sm:flex-1 h-1.5 bg-wash overflow-hidden">
                  <div
                    className="h-full animate-grow"
                    style={{
                      width: `${(score * 100).toFixed(0)}%`,
                      backgroundColor: isTop ? confColor : 'var(--color-line-strong)',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* ── Reported symptoms ── */}
      {data.transcript_id && (
        <section className="panel mt-6">
          <div className="panel-head">
            <h2 className="label m-0 flex items-center gap-2">
              <Mic size={14} className="text-ink-600" />
              {t('results.symptoms')}
            </h2>
            {data.transcript_language && (
              <span className="text-meta font-semibold text-ink-600">
                {data.transcript_language === 'ur' ? 'Urdu' : 'English'}
              </span>
            )}
          </div>

          <div className="panel-body">
            {data.transcript_text ? (
              <p className="inset text-body text-ink-950 px-4 py-3 m-0">
                "{data.transcript_text}"
              </p>
            ) : (
              <p className="inset text-body text-ink-600 px-4 py-3 m-0">
                Voice recorded — transcription processing.
              </p>
            )}

            {data.symptoms && data.symptoms.length > 0 && (
              <div className="mt-4 pt-4 border-t border-line">
                <p className="label m-0 mb-2.5">Keywords</p>
                <div className="flex flex-wrap gap-2">
                  {data.symptoms.map((s, i) => (
                    <span
                      key={i}
                      className="text-meta font-semibold text-ink-800 bg-wash border border-line-strong rounded-control px-2.5 py-1"
                    >
                      {s.keyword}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* ── Clinician review card ── */}
      {data.clinician_decision && <ClinicianReviewCard data={data} t={t} />}

      {/* ── Medical Disclaimer ── */}
      <div className="notice notice-caution mt-6">
        <AlertTriangle size={19} className="text-conf-caution shrink-0 mt-0.5" />
        <p className="text-body text-ink-950 m-0">{t('results.disclaimer')}</p>
      </div>

      {/* ── Navigation Actions ── */}
      <div className="flex flex-col sm:flex-row gap-3 mt-7">
        <Link to="/clinics" className="btn btn-primary flex-1">
          <MapPin size={16} /> {t('results.findClinic')}
        </Link>
        <Link to="/screening" className="btn btn-secondary flex-1">
          <Plus size={16} /> {t('results.newScreening')}
        </Link>
      </div>
    </div>
  );
}

const DECISION_CONFIG = {
  accept: {
    icon: <CheckCircle2 size={16} className="text-conf-good shrink-0" />,
    label: (t) => t('clinician.feedback.accept'),
    tone: 'text-conf-good',
    rule: 'var(--color-conf-good)',
  },
  dispute: {
    icon: <XCircle size={16} className="text-conf-caution shrink-0" />,
    label: (t) => t('clinician.feedback.dispute'),
    tone: 'text-conf-caution',
    rule: 'var(--color-conf-caution)',
  },
  correct: {
    icon: <PenLine size={16} className="text-info shrink-0" />,
    label: (t) => t('clinician.feedback.correct'),
    tone: 'text-info',
    rule: 'var(--color-info)',
  },
};

function ClinicianReviewCard({ data, t }) {
  const cfg = DECISION_CONFIG[data.clinician_decision];
  if (!cfg) return null;

  return (
    <section className="panel mt-6 border-s-4" style={{ borderInlineStartColor: cfg.rule }}>
      <div className="panel-head">
        <h2 className="label m-0 flex items-center gap-2">
          <Stethoscope size={14} className="text-ink-600" />
          {t('results.clinicianReview')}
        </h2>
        <span className={`flex items-center gap-1.5 text-meta font-semibold ${cfg.tone}`}>
          {cfg.icon}
          {cfg.label(t)}
        </span>
      </div>

      <div className="panel-body space-y-4">
        {data.corrected_diagnosis && (
          <div>
            <p className="label m-0 mb-1">{t('results.clinicianCorrectedDiagnosis')}</p>
            <p className="text-h2 text-ink-950 m-0">{data.corrected_diagnosis}</p>
          </div>
        )}
        {data.clinician_notes && (
          <div>
            <p className="label m-0 mb-1">{t('results.clinicianNotes')}</p>
            <p className="text-body text-ink-800 m-0">{data.clinician_notes}</p>
          </div>
        )}
        <div className="flex items-center gap-1.5 text-meta text-ink-500 pt-3 border-t border-line">
          <Clock size={13} />
          {t('results.reviewedBy')} {data.reviewer_username} ·{' '}
          {new Date(data.reviewed_at).toLocaleString()}
        </div>
      </div>
    </section>
  );
}
