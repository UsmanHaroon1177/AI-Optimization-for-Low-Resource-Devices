require('dotenv').config();

const isProduction = process.env.NODE_ENV === 'production';

// Refuse to boot a production server with a missing or placeholder JWT secret: anyone could forge tokens.
if (isProduction && (!process.env.JWT_SECRET || process.env.JWT_SECRET.length < 32 || /change/i.test(process.env.JWT_SECRET))) {
  throw new Error('JWT_SECRET must be set to a random string of at least 32 characters in production');
}

function intEnv(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 0) throw new Error(`${name} must be a whole number of 0 or more`);
  return n;
}

module.exports = {
  port: process.env.PORT || 5000,
  isProduction,
  db: {
    host: process.env.DB_HOST || 'localhost',
    port: process.env.DB_PORT || 5432,
    database: process.env.DB_NAME || 'skinsense',
    user: process.env.DB_USER || 'postgres',
    password: process.env.DB_PASSWORD || '',
  },
  jwt: {
    secret: process.env.JWT_SECRET || 'dev_secret_change_me',
    expiresIn: process.env.JWT_EXPIRES_IN || '30m',
  },
  uploadDir: process.env.UPLOAD_DIR || './uploads',
  // Clinician-reviewed photos that patients agreed to share are copied here in batches for retraining
  // (documentation/RETRAINING.md). A batch is made when either limit is reached; 0 turns that limit off.
  retraining: {
    dir: process.env.RETRAIN_DIR || './retraining',
    minCorrections: intEnv('RETRAIN_MIN_CORRECTIONS', 1000),
    intervalDays: intEnv('RETRAIN_INTERVAL_DAYS', 30),
    checkHours: intEnv('RETRAIN_CHECK_HOURS', 24),
  },
  // Version of the wording in the consent pop-up; stored with every answer, so a changed text can be asked again.
  consentVersion: process.env.CONSENT_VERSION || '2026-12',
  // Comma-separated list of allowed browser origins (the Vite dev server by default).
  corsOrigins: (process.env.CORS_ORIGIN || 'http://localhost:5173').split(',').map((o) => o.trim()).filter(Boolean),
  // Number of reverse proxies in front of the API (Caddy in production = 1). Needed so rate limiting
  // sees the real client IP from X-Forwarded-For instead of the proxy's.
  trustProxy: process.env.TRUST_PROXY ? Number(process.env.TRUST_PROXY) : false,
};
