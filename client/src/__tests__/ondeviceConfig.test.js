import { afterEach, describe, expect, test, vi } from 'vitest';

async function loadConfig(base) {
  vi.resetModules();
  vi.unstubAllEnvs();
  vi.stubEnv('VITE_MODEL_BASE', base ?? '');
  return import('../ondevice/config');
}

afterEach(() => vi.unstubAllEnvs());

describe('on-device model locations', () => {
  test('are same-origin paths by default', async () => {
    const c = await loadConfig();
    expect(c.SKIN_MODEL_DIR).toBe('/models/skin-v6');
    expect(c.WHISPER_MODEL_ROOT).toBe('/models/');
  });

  test('move to the backend origin when VITE_MODEL_BASE is set', async () => {
    const c = await loadConfig('https://skinsense.example.net');
    expect(c.SKIN_MODEL_DIR).toBe('https://skinsense.example.net/models/skin-v6');
    expect(c.WHISPER_MODEL_ROOT).toBe('https://skinsense.example.net/models/');
  });

  test('a trailing slash on VITE_MODEL_BASE is ignored', async () => {
    const c = await loadConfig('https://skinsense.example.net//');
    expect(c.SKIN_MODEL_DIR).toBe('https://skinsense.example.net/models/skin-v6');
  });

  test('the ONNX runtime files always come from the app itself, so they work offline', async () => {
    const c = await loadConfig('https://skinsense.example.net');
    expect(c.ORT_WASM_PATH).toBe('/ort/');
  });

  test('the Whisper root keeps its trailing slash for transformers.js', async () => {
    expect((await loadConfig()).WHISPER_MODEL_ROOT.endsWith('/')).toBe(true);
    expect((await loadConfig('https://x.net')).WHISPER_MODEL_ROOT.endsWith('/')).toBe(true);
  });

  test('the Whisper file list has the two ONNX graphs, the tokenizer and the configs, with no duplicates', async () => {
    const { WHISPER_FILES } = await loadConfig();
    expect(WHISPER_FILES).toEqual(
      expect.arrayContaining([
        'onnx/encoder_model_quantized.onnx',
        'onnx/decoder_model_merged_quantized.onnx',
        'tokenizer.json',
        'config.json',
        'preprocessor_config.json',
        'generation_config.json',
        'tokenizer_config.json',
      ])
    );
    expect(new Set(WHISPER_FILES).size).toBe(WHISPER_FILES.length);
  });

  test('every listed Whisper file exists in the shipped model folder', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const { WHISPER_FILES, WHISPER_MODEL_ID } = await loadConfig();
    for (const f of WHISPER_FILES) {
      expect(fs.existsSync(path.resolve('public/models', WHISPER_MODEL_ID, f)), f).toBe(true);
    }
  });

  test('the skin model folder has its weights and metadata', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    for (const f of ['student.onnx', 'meta.json']) expect(fs.existsSync(path.resolve('public/models/skin-v6', f)), f).toBe(true);
  });
});
