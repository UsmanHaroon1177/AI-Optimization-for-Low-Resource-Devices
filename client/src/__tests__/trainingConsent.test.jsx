/**
 * Consent for retraining: the pop-up, the answer kept on the device and on the server, and when the app asks.
 * The dialog uses the app's real i18n setup, so the English and Urdu strings are checked too.
 */
import { render, screen, fireEvent, renderHook, act, waitFor } from '@testing-library/react';
import { vi, describe, it, expect, beforeEach, afterEach } from 'vitest';

vi.mock('../utils/api', () => ({ default: { get: vi.fn(), put: vi.fn(), post: vi.fn() } }));
const authState = { user: { id: 10, role: 'patient' } };
vi.mock('../context/AuthContext', () => ({ useAuth: () => authState }));

import api from '../utils/api';
import i18n from '../i18n/i18n';
import ConsentDialog from '../components/common/ConsentDialog';
import { useTrainingConsent } from '../hooks/useTrainingConsent';
import { readLocalConsent, saveConsent, syncConsent, writeLocalConsent } from '../utils/trainingConsent';
import { CONDITIONS, OTHER_CONDITION, splitDiagnosis } from '../utils/conditions';

const offline = () => Object.assign(new Error('Network Error'), { response: undefined });
const serverError = () => Object.assign(new Error('500'), { response: { status: 500 } });
const profile = (training_consent, version = '2026-12') => ({
  data: { current_consent_version: '2026-12', profile: { training_consent, training_consent_version: version } },
});

beforeEach(() => {
  vi.clearAllMocks();
  localStorage.clear();
  authState.user = { id: 10, role: 'patient' };
});

// ─── Answer kept on the device and on the server ─────────────────────────────

describe('saving the answer', () => {
  it('SUCCESS: online, the answer is sent and marked as sent', async () => {
    api.put.mockResolvedValueOnce({ data: {} });
    await saveConsent(10, true, '2026-12');
    expect(api.put).toHaveBeenCalledWith('/auth/consent', { granted: true });
    expect(readLocalConsent(10)).toEqual({ granted: true, version: '2026-12', synced: true });
  });

  it('SUCCESS: offline, the answer is kept on the device and sent later', async () => {
    api.put.mockRejectedValueOnce(offline());
    await saveConsent(10, false, '2026-12');
    expect(readLocalConsent(10)).toEqual({ granted: false, version: '2026-12', synced: false });

    api.put.mockResolvedValueOnce({ data: {} });
    expect(await syncConsent(10)).toBe(true);
    expect(api.put).toHaveBeenLastCalledWith('/auth/consent', { granted: false });
    expect(readLocalConsent(10).synced).toBe(true);
    expect(await syncConsent(10)).toBe(false); // nothing left to send
  });

  it('ERROR: a server refusal is reported, and the answer stays queued', async () => {
    api.put.mockRejectedValueOnce(serverError());
    await expect(saveConsent(10, true, '2026-12')).rejects.toThrow();
    expect(readLocalConsent(10).synced).toBe(false);
  });

  it('EDGE: an API without the consent endpoint yet (404) keeps the answer on the device instead of blocking', async () => {
    api.put.mockRejectedValueOnce(Object.assign(new Error('404'), { response: { status: 404 } }));
    await expect(saveConsent(10, true, '2026-12')).resolves.toBeUndefined();
    expect(readLocalConsent(10)).toEqual({ granted: true, version: '2026-12', synced: false });

    api.put.mockResolvedValueOnce({ data: {} }); // the API is updated later
    expect(await syncConsent(10)).toBe(true);
    expect(readLocalConsent(10).synced).toBe(true);
  });

  it('EDGE: a damaged stored answer counts as no answer', () => {
    localStorage.setItem('ss_training_consent_10', '{not json');
    expect(readLocalConsent(10)).toBeNull();
    localStorage.setItem('ss_training_consent_10', JSON.stringify({ granted: 'yes' }));
    expect(readLocalConsent(10)).toBeNull();
  });

  it('EDGE: each account on a shared phone has its own answer', () => {
    writeLocalConsent(10, { granted: true, version: '2026-12', synced: true });
    expect(readLocalConsent(11)).toBeNull();
  });
});

// ─── When the app asks ───────────────────────────────────────────────────────

describe('useTrainingConsent', () => {
  async function settle() {
    const hook = renderHook(() => useTrainingConsent());
    await waitFor(() => expect(hook.result.current.status).not.toBe('loading'));
    return hook;
  }

  it('SUCCESS: a patient who was never asked is asked', async () => {
    api.get.mockResolvedValueOnce(profile(null, null));
    const { result } = await settle();
    expect(result.current.status).toBe('needed');
  });

  it('SUCCESS: an answer to the current wording is not asked again', async () => {
    api.get.mockResolvedValueOnce(profile(true));
    const { result } = await settle();
    expect(result.current).toMatchObject({ status: 'answered', granted: true });
  });

  it('SUCCESS: an answer to older wording is asked again', async () => {
    api.get.mockResolvedValueOnce(profile(true, '2025-01'));
    const { result } = await settle();
    expect(result.current.status).toBe('needed');
  });

  it('SUCCESS: offline, the answer saved on the device is used', async () => {
    writeLocalConsent(10, { granted: false, version: '2026-12', synced: true });
    api.get.mockRejectedValueOnce(offline());
    const { result } = await settle();
    expect(result.current).toMatchObject({ status: 'answered', granted: false });
  });

  it('SUCCESS: offline with no saved answer, the patient is asked', async () => {
    api.get.mockRejectedValueOnce(offline());
    const { result } = await settle();
    expect(result.current.status).toBe('needed');
  });

  it('SUCCESS: an answer given offline wins over the server and is sent', async () => {
    writeLocalConsent(10, { granted: false, version: '2026-12', synced: false });
    api.get.mockResolvedValueOnce(profile(true));
    api.put.mockResolvedValueOnce({ data: {} });
    const { result } = await settle();
    expect(result.current).toMatchObject({ status: 'answered', granted: false });
    await waitFor(() => expect(api.put).toHaveBeenCalledWith('/auth/consent', { granted: false }));
  });

  it('SUCCESS: answering records the choice', async () => {
    api.get.mockResolvedValueOnce(profile(null, null));
    api.put.mockResolvedValueOnce({ data: {} });
    const { result } = await settle();
    await act(async () => result.current.answer(true));
    expect(result.current).toMatchObject({ status: 'answered', granted: true });
    expect(api.put).toHaveBeenCalledWith('/auth/consent', { granted: true });
  });

  it('EDGE: clinicians are never asked', async () => {
    authState.user = { id: 20, role: 'clinician' };
    const { result } = await settle();
    expect(result.current.status).toBe('not-applicable');
    expect(api.get).not.toHaveBeenCalled();
  });
});

// ─── The pop-up ──────────────────────────────────────────────────────────────

describe('ConsentDialog', () => {
  afterEach(() => i18n.changeLanguage('en'));

  it('SUCCESS: explains the choice and records yes or no', async () => {
    await i18n.changeLanguage('en');
    const onAnswer = vi.fn().mockResolvedValue();
    render(<ConsentDialog open onAnswer={onAnswer} />);
    expect(screen.getByRole('dialog', { name: /keep your photos/i })).toBeInTheDocument();
    expect(screen.getByText(/always used for your own screening/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /yes, i agree/i }));
    await waitFor(() => expect(onAnswer).toHaveBeenCalledWith(true));
    // Both buttons stay disabled while an answer is being saved; wait for that to finish before the second answer.
    const decline = screen.getByRole('button', { name: /don't use my photos/i });
    await waitFor(() => expect(decline).toBeEnabled());
    fireEvent.click(decline);
    await waitFor(() => expect(onAnswer).toHaveBeenCalledWith(false));
  });

  it('SUCCESS: before a first screening it cannot be closed without an answer', async () => {
    await i18n.changeLanguage('en');
    render(<ConsentDialog open onAnswer={vi.fn()} />);
    expect(screen.queryByRole('button', { name: /cancel/i })).toBeNull();
  });

  it('SUCCESS: when changing an answer it can be cancelled, also with Escape', async () => {
    await i18n.changeLanguage('en');
    const onCancel = vi.fn();
    render(<ConsentDialog open current onAnswer={vi.fn()} onCancel={onCancel} />);
    expect(screen.getByText(/you agreed/i)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    fireEvent.click(screen.getByRole('button', { name: /cancel/i }));
    expect(onCancel).toHaveBeenCalledTimes(2);
  });

  it('ERROR: a failed save is shown and the dialog stays open', async () => {
    await i18n.changeLanguage('en');
    render(<ConsentDialog open onAnswer={vi.fn().mockRejectedValue(new Error('x'))} />);
    fireEvent.click(screen.getByRole('button', { name: /yes, i agree/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/could not be saved/i);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
  });

  it('SUCCESS: renders in Urdu', async () => {
    await i18n.changeLanguage('ur');
    render(<ConsentDialog open onAnswer={vi.fn()} />);
    expect(screen.getByRole('button', { name: 'جی ہاں، میں اجازت دیتا/دیتی ہوں' })).toBeInTheDocument();
  });

  it('EDGE: renders nothing when closed', () => {
    const { container } = render(<ConsentDialog open={false} onAnswer={vi.fn()} />);
    expect(container).toBeEmptyDOMElement();
  });
});

// ─── Clinician's corrected diagnosis ─────────────────────────────────────────

describe('splitDiagnosis', () => {
  it('SUCCESS: one of the seven is selected in the list', () => {
    expect(splitDiagnosis('tinea')).toEqual({ choice: 'Tinea', other: '' });
    expect(CONDITIONS).toHaveLength(7);
  });
  it('SUCCESS: anything else is shown as "Other" with its text', () => {
    expect(splitDiagnosis('Lichen planus')).toEqual({ choice: OTHER_CONDITION, other: 'Lichen planus' });
  });
  it('EDGE: no diagnosis selects nothing', () => {
    expect(splitDiagnosis(null)).toEqual({ choice: '', other: '' });
  });
});
