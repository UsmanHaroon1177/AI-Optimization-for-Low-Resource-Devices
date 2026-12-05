import { afterEach, describe, expect, test, vi } from 'vitest';

// api.js and config.js read import.meta.env when they load, so every case imports a fresh copy.
async function loadApi(env = {}) {
  vi.resetModules();
  vi.unstubAllEnvs();
  vi.stubEnv('VITE_API_URL', env.VITE_API_URL ?? '');
  return import('../utils/api');
}

afterEach(() => vi.unstubAllEnvs());

describe('API client base URL', () => {
  test('is same-origin /api by default (Docker single-domain deployment)', async () => {
    const { default: api } = await loadApi();
    expect(api.defaults.baseURL).toBe('/api');
  });

  test('points at the backend origin when VITE_API_URL is set (Vercel + Azure)', async () => {
    const { default: api } = await loadApi({ VITE_API_URL: 'https://skinsense.example.net' });
    expect(api.defaults.baseURL).toBe('https://skinsense.example.net/api');
  });

  test('a trailing slash does not produce //api', async () => {
    const { default: api } = await loadApi({ VITE_API_URL: 'https://skinsense.example.net/' });
    expect(api.defaults.baseURL).toBe('https://skinsense.example.net/api');
  });

  test('several trailing slashes are removed too', async () => {
    const { default: api } = await loadApi({ VITE_API_URL: 'https://skinsense.example.net///' });
    expect(api.defaults.baseURL).toBe('https://skinsense.example.net/api');
  });

  test('sends JSON by default', async () => {
    const { default: api } = await loadApi();
    expect(api.defaults.headers['Content-Type']).toBe('application/json');
  });
});

describe('API client auth header', () => {
  const run = (api, config = { headers: {} }) => api.interceptors.request.handlers[0].fulfilled(config);

  test('adds the bearer token once it is set', async () => {
    const { default: api, setAuthToken } = await loadApi();
    setAuthToken('abc123');
    expect(run(api).headers.Authorization).toBe('Bearer abc123');
  });

  test('sends no Authorization header before login', async () => {
    const { default: api } = await loadApi();
    expect(run(api).headers.Authorization).toBeUndefined();
  });

  test('stops sending the token after logout', async () => {
    const { default: api, setAuthToken, clearAuthToken } = await loadApi();
    setAuthToken('abc123');
    clearAuthToken();
    expect(run(api).headers.Authorization).toBeUndefined();
  });
});
