// heatmapUrl reads its env vars when the module loads, so each case loads a fresh copy.
function load(env) {
  jest.resetModules();
  const saved = { ...process.env };
  Object.assign(process.env, env);
  const mod = require('../src/utils/heatmapUrl');
  process.env = saved;
  return mod;
}

describe('heatmapUrl', () => {
  test('returns null without a path', () => {
    expect(load({}).heatmapUrl(null)).toBeNull();
  });

  test('same-origin deployments keep relative device-heatmap URLs', () => {
    const { heatmapUrl } = load({ PUBLIC_API_ORIGIN: '', PUBLIC_HEATMAP_BASE: '/heatmaps' });
    expect(heatmapUrl('device/abc.png')).toBe('/api/device-heatmaps/abc.png');
    expect(heatmapUrl('abc.png')).toBe('/heatmaps/abc.png');
  });

  test('a separate web origin (Vercel) gets absolute device-heatmap URLs', () => {
    const { heatmapUrl } = load({ PUBLIC_API_ORIGIN: 'https://api.example.com/', PUBLIC_HEATMAP_BASE: 'https://api.example.com/heatmaps' });
    expect(heatmapUrl('device/abc.png')).toBe('https://api.example.com/api/device-heatmaps/abc.png');
    expect(heatmapUrl('abc.png')).toBe('https://api.example.com/heatmaps/abc.png');
  });
});
