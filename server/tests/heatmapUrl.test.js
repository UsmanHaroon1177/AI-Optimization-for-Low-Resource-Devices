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

  test('strips every trailing slash from PUBLIC_API_ORIGIN', () => {
    const { heatmapUrl } = load({ PUBLIC_API_ORIGIN: 'https://api.example.com///' });
    expect(heatmapUrl('device/a.png')).toBe('https://api.example.com/api/device-heatmaps/a.png');
  });

  test('without PUBLIC_HEATMAP_BASE it falls back to the inference service URL', () => {
    const { heatmapUrl } = load({ INFERENCE_URL: 'http://inference:5001', PUBLIC_HEATMAP_BASE: '' });
    expect(heatmapUrl('abc.png')).toBe('http://inference:5001/heatmaps/abc.png');
  });

  test('only paths starting with device/ are treated as on-device heatmaps', () => {
    const { heatmapUrl } = load({ PUBLIC_API_ORIGIN: 'https://api.example.com', PUBLIC_HEATMAP_BASE: '/heatmaps' });
    expect(heatmapUrl('my-device/abc.png')).toBe('/heatmaps/my-device/abc.png');
  });

  test('an empty path gives no URL', () => {
    expect(load({}).heatmapUrl('')).toBeNull();
  });

  test('exports the route and prefix the Express app mounts', () => {
    const m = load({});
    expect(m.DEVICE_HEATMAP_ROUTE).toBe('/api/device-heatmaps');
    expect(m.DEVICE_HEATMAP_PREFIX).toBe('device/');
  });
});
