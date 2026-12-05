// The patient's answer to "may your photos be used to improve SkinSense?". The answer is kept on the device as well
// as on the server, so it can be given offline and every queued screening carries the answer in force when it was
// taken. An answer not yet sent is sent by syncConsent() once the device is back online.
import api from './api';

// Used only when the device has never reached the server; the server's current version replaces it.
export const FALLBACK_CONSENT_VERSION = '2026-12';

const storageKey = (userId) => `ss_training_consent_${userId}`;

export function userIdOf(user) {
  return user?.id ?? user?.user_id ?? null;
}

/** { granted, version, synced } or null. */
export function readLocalConsent(userId) {
  if (userId == null) return null;
  try {
    const record = JSON.parse(localStorage.getItem(storageKey(userId)));
    return record && typeof record.granted === 'boolean' ? record : null;
  } catch {
    return null;
  }
}

export function writeLocalConsent(userId, record) {
  if (userId == null) return;
  try {
    localStorage.setItem(storageKey(userId), JSON.stringify(record));
  } catch {
    // Storage full or blocked: the server copy still holds the answer once it is sent.
  }
}

/**
 * Records the answer on the device, then on the server. Throws only if the server refused it. When offline, or when
 * the API is older than this app (404: no /auth/consent yet, e.g. the web app deployed before the API), the answer
 * stays on the device and syncConsent() sends it later.
 */
export async function saveConsent(userId, granted, version) {
  writeLocalConsent(userId, { granted, version, synced: false });
  try {
    await api.put('/auth/consent', { granted });
    writeLocalConsent(userId, { granted, version, synced: true });
  } catch (err) {
    if (err.response && err.response.status !== 404) throw err;
  }
}

/** Sends an answer given offline. Safe to call often. */
export async function syncConsent(userId) {
  const local = readLocalConsent(userId);
  if (!local || local.synced) return false;
  await api.put('/auth/consent', { granted: local.granted });
  writeLocalConsent(userId, { ...local, synced: true });
  return true;
}
