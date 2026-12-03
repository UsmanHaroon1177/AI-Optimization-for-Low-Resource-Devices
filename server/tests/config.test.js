// config/index.js reads process.env when it loads. Each case loads a fresh copy with a controlled environment.
// Unset values are set to '' (not deleted): dotenv would otherwise refill them from server/.env.
const KEYS = ['NODE_ENV', 'JWT_SECRET', 'CORS_ORIGIN', 'TRUST_PROXY', 'PORT', 'DB_HOST', 'DB_PORT', 'DB_NAME', 'DB_USER', 'UPLOAD_DIR', 'JWT_EXPIRES_IN'];

function load(env = {}) {
  jest.resetModules();
  const saved = { ...process.env };
  for (const k of KEYS) process.env[k] = '';
  Object.assign(process.env, env);
  try {
    return require('../src/config');
  } finally {
    process.env = saved;
  }
}

describe('config: CORS origins', () => {
  test('defaults to the Vite dev server', () => {
    expect(load().corsOrigins).toEqual(['http://localhost:5173']);
  });

  test('accepts a single deployed web origin', () => {
    expect(load({ CORS_ORIGIN: 'https://app.vercel.app' }).corsOrigins).toEqual(['https://app.vercel.app']);
  });

  test('splits a comma-separated list and trims spaces', () => {
    expect(load({ CORS_ORIGIN: 'https://a.vercel.app , https://b.example.com' }).corsOrigins).toEqual(['https://a.vercel.app', 'https://b.example.com']);
  });

  test('ignores empty entries from stray commas', () => {
    expect(load({ CORS_ORIGIN: 'https://a.vercel.app,, ,' }).corsOrigins).toEqual(['https://a.vercel.app']);
  });
});

describe('config: proxy, port and database defaults', () => {
  test('trustProxy is false unless TRUST_PROXY is set', () => {
    expect(load().trustProxy).toBe(false);
  });

  test('TRUST_PROXY=1 becomes the number 1', () => {
    expect(load({ TRUST_PROXY: '1' }).trustProxy).toBe(1);
  });

  test('port and database fall back to local development values', () => {
    const c = load();
    expect(c.port).toBe(5000);
    expect(c.db).toMatchObject({ host: 'localhost', database: 'skinsense', user: 'postgres' });
  });

  test('environment values override the defaults', () => {
    const c = load({ PORT: '8080', DB_HOST: 'db', DB_NAME: 'x', JWT_EXPIRES_IN: '5m' });
    expect(c.port).toBe('8080');
    expect(c.db.host).toBe('db');
    expect(c.db.database).toBe('x');
    expect(c.jwt.expiresIn).toBe('5m');
  });
});

describe('config: production JWT secret guard', () => {
  const secret = 'a'.repeat(40);

  test('refuses to start in production without a secret', () => {
    expect(() => load({ NODE_ENV: 'production' })).toThrow(/JWT_SECRET/);
  });

  test('refuses a secret shorter than 32 characters', () => {
    expect(() => load({ NODE_ENV: 'production', JWT_SECRET: 'short' })).toThrow(/JWT_SECRET/);
  });

  test('refuses a placeholder secret', () => {
    expect(() => load({ NODE_ENV: 'production', JWT_SECRET: 'please-change-me-' + 'x'.repeat(20) })).toThrow(/JWT_SECRET/);
  });

  test('starts in production with a strong secret', () => {
    const c = load({ NODE_ENV: 'production', JWT_SECRET: secret });
    expect(c.isProduction).toBe(true);
    expect(c.jwt.secret).toBe(secret);
  });

  test('development may use the built-in development secret', () => {
    expect(load().isProduction).toBe(false);
    expect(load().jwt.secret).toBe('dev_secret_change_me');
  });
});
