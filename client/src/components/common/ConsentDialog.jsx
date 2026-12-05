import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ShieldCheck, Check, X, Loader2 } from 'lucide-react';

/**
 * Asks the patient whether the photos they upload may be kept to retrain the model.
 * Before a first screening it must be answered (no way to close it); with onCancel it changes an earlier answer.
 */
export default function ConsentDialog({ open, onAnswer, onCancel, current = null }) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(null); // the answer being saved
  const [failed, setFailed] = useState(false);
  const firstButton = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    setFailed(false);
    firstButton.current?.focus();
    const onKey = (e) => {
      if (e.key === 'Escape' && onCancel) onCancel();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onCancel]);

  if (!open) return null;

  async function choose(granted) {
    setBusy(granted);
    setFailed(false);
    try {
      await onAnswer(granted);
    } catch {
      setFailed(true);
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/50 p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="consent-title"
        aria-describedby="consent-body"
        className="panel w-full max-w-lg max-h-[90vh] overflow-y-auto"
      >
        <div className="panel-body space-y-4">
          <div className="flex items-start gap-3">
            <ShieldCheck size={22} className="text-brand-700 shrink-0 mt-0.5" />
            <h2 id="consent-title" className="text-h2 text-ink-950 m-0">
              {t('consent.title')}
            </h2>
          </div>

          <div id="consent-body" className="space-y-3">
            <p className="text-body text-ink-800 m-0">{t('consent.body')}</p>
            <ul className="text-body text-ink-700 m-0 ps-5 space-y-1.5">
              <li>{t('consent.pointAlwaysUsed')}</li>
              <li>{t('consent.pointPrivate')}</li>
              <li>{t('consent.pointNoEffect')}</li>
              <li>{t('consent.pointChange')}</li>
            </ul>
          </div>

          {current !== null && (
            <p className="text-meta text-ink-600 m-0">
              {current ? t('consent.currentYes') : t('consent.currentNo')}
            </p>
          )}

          {failed && (
            <p className="text-meta text-conf-critical m-0" role="alert">
              {t('consent.saveFailed')}
            </p>
          )}

          <div className="flex flex-col sm:flex-row-reverse gap-3 pt-1">
            <button
              ref={firstButton}
              onClick={() => choose(true)}
              disabled={busy !== null}
              className="btn btn-primary flex-1"
            >
              {busy === true ? <Loader2 size={16} className="animate-spin" /> : <Check size={16} />}
              {t('consent.agree')}
            </button>
            <button onClick={() => choose(false)} disabled={busy !== null} className="btn btn-secondary flex-1">
              {busy === false ? <Loader2 size={16} className="animate-spin" /> : <X size={16} />}
              {t('consent.decline')}
            </button>
          </div>
          {onCancel && (
            <div className="text-center">
              <button onClick={onCancel} className="btn btn-quiet">
                {t('common.cancel')}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
