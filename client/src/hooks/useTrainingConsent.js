import { useCallback, useEffect, useState } from 'react';
import api from '../utils/api';
import { useAuth } from '../context/AuthContext';
import {
  FALLBACK_CONSENT_VERSION,
  readLocalConsent,
  saveConsent,
  syncConsent,
  userIdOf,
  writeLocalConsent,
} from '../utils/trainingConsent';

/**
 * The patient's consent for their photos to be used for retraining.
 * status: 'loading' | 'needed' (ask now) | 'answered' | 'not-applicable' (not a patient).
 * granted is true only after the patient said yes; anything else means the photo is not used for training.
 */
export function useTrainingConsent() {
  const { user } = useAuth();
  const userId = userIdOf(user);
  const isPatient = user?.role === 'patient';
  const [state, setState] = useState({ status: 'loading', granted: null, version: null });

  useEffect(() => {
    if (!isPatient) return undefined;
    let cancelled = false;
    const local = readLocalConsent(userId);
    const settle = (next) => !cancelled && setState(next);

    api
      .get('/auth/profile')
      .then(({ data }) => {
        const current = data.current_consent_version || FALLBACK_CONSENT_VERSION;
        const profile = data.profile || {};
        if (local && !local.synced && local.version === current) {
          // Answered offline and not sent yet: that answer is the newest.
          settle({ status: 'answered', granted: local.granted, version: current });
          syncConsent(userId).catch(() => {});
        } else if (typeof profile.training_consent === 'boolean' && profile.training_consent_version === current) {
          writeLocalConsent(userId, { granted: profile.training_consent, version: current, synced: true });
          settle({ status: 'answered', granted: profile.training_consent, version: current });
        } else {
          // Never asked, or asked with older wording.
          settle({ status: 'needed', granted: null, version: current });
        }
      })
      .catch(() => {
        // Offline: trust the answer saved on this device, or ask.
        if (local) settle({ status: 'answered', granted: local.granted, version: local.version });
        else settle({ status: 'needed', granted: null, version: FALLBACK_CONSENT_VERSION });
      });
    return () => {
      cancelled = true;
    };
  }, [userId, isPatient]);

  const answer = useCallback(
    async (granted) => {
      const version = state.version || FALLBACK_CONSENT_VERSION;
      // Offline, saveConsent keeps the answer on the device and resolves; a server error throws and the dialog
      // stays open with its error message.
      await saveConsent(userId, granted, version);
      setState({ status: 'answered', granted, version });
    },
    [userId, state.version]
  );

  if (!isPatient) return { status: 'not-applicable', granted: null, version: null, answer };
  return { ...state, answer };
}
