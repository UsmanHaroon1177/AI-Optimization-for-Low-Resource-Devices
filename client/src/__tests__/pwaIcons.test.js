// @vitest-environment node
import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, test } from 'vitest';

const dir = path.resolve('public/icons');
const png = (name) => fs.readFileSync(path.join(dir, name));
// PNG header: 8-byte signature, then the IHDR chunk with width and height.
const size = (buf) => ({ w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) });

describe('PWA icons', () => {
  test.each([
    ['icon-192.png', 192],
    ['icon-512.png', 512],
    ['maskable-512.png', 512],
    ['apple-touch-icon.png', 180],
  ])('%s is a valid PNG of %i px', (name, px) => {
    const buf = png(name);
    expect(buf.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
    expect(size(buf)).toEqual({ w: px, h: px });
  });

  test.each(['icon-192.png', 'icon-512.png', 'maskable-512.png', 'apple-touch-icon.png'])('%s is not blank', (name) => {
    // A near-empty icon (white tile with a tiny logo) compresses far smaller than one that is filled with the logo.
    expect(png(name).length).toBeGreaterThan(8000);
  });

  test('the vite config lists every icon the manifest needs', () => {
    const cfg = fs.readFileSync(path.resolve('vite.config.js'), 'utf8');
    for (const f of ['icon-192.png', 'icon-512.png', 'maskable-512.png']) expect(cfg).toContain(`/icons/${f}`);
    expect(cfg).toContain("purpose: 'maskable'");
    expect(cfg).toContain('apple-touch-icon.png');
  });

  test('the PWA is installable as a standalone app', () => {
    const cfg = fs.readFileSync(path.resolve('vite.config.js'), 'utf8');
    expect(cfg).toContain("display: 'standalone'");
    expect(cfg).toContain("start_url: '/'");
  });
});
