// @vitest-environment node
import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, test } from 'vitest';

const cfg = JSON.parse(fs.readFileSync(path.resolve('vercel.json'), 'utf8'));
const headersFor = (source) => Object.fromEntries((cfg.headers.find((h) => h.source === source)?.headers || []).map((h) => [h.key, h.value]));

describe('vercel.json', () => {
  test('builds the Vite app into dist', () => {
    expect(cfg.framework).toBe('vite');
    expect(cfg.outputDirectory).toBe('dist');
    expect(cfg.buildCommand).toMatch(/^npm run build/);
  });

  test('removes the 350 MB of models from the deployment, since the backend serves them', () => {
    expect(cfg.buildCommand).toContain('rm -rf dist/models');
  });

  test('installs with the lockfile for repeatable builds', () => {
    expect(cfg.installCommand).toBe('npm ci');
  });

  test('falls back to index.html so deep links like /screening work', () => {
    expect(cfg.rewrites).toContainEqual({ source: '/(.*)', destination: '/index.html' });
  });

  test('cross-origin isolation headers are on every page (needed for multi-threaded Whisper)', () => {
    const h = headersFor('/(.*)');
    expect(h['Cross-Origin-Opener-Policy']).toBe('same-origin');
    expect(h['Cross-Origin-Embedder-Policy']).toBe('credentialless');
  });

  test('microphone and camera are allowed for the app itself only', () => {
    const p = headersFor('/(.*)')['Permissions-Policy'];
    expect(p).toContain('microphone=(self)');
    expect(p).toContain('camera=(self)');
  });

  test('the service worker and manifest are never cached, so updates reach users', () => {
    const rule = cfg.headers.find((h) => h.source.includes('sw.js'));
    expect(rule.source).toContain('manifest.webmanifest');
    expect(rule.headers).toContainEqual({ key: 'Cache-Control', value: 'no-cache' });
  });

  test('hashed build assets are cached for a year', () => {
    expect(headersFor('/assets/(.*)')['Cache-Control']).toBe('public, max-age=31536000, immutable');
  });

  test('is valid JSON with no stray top-level keys', () => {
    expect(Object.keys(cfg).sort()).toEqual(['buildCommand', 'framework', 'headers', 'installCommand', 'outputDirectory', 'rewrites']);
  });
});
