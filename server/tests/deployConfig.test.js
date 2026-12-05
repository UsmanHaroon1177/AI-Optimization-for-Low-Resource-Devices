// Static checks on the deployment files. Each assertion guards something that broke, or would break, a real deployment.
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..', '..');
const read = (...p) => fs.readFileSync(path.join(root, ...p), 'utf8').replace(/\r\n/g, '\n');

const compose = read('deploy', 'docker-compose.azure.yml');
const caddy = read('deploy', 'Caddyfile.azure');
const envExample = read('deploy', 'azure.env.example');
const migration = read('server', 'migrations', '005_symptom_text_fusion.sql');

// The text of one top-level service block in the compose file.
function service(name) {
  const m = compose.match(new RegExp(`\\n  ${name}:\\n([\\s\\S]*?)(?=\\n  [a-z_]+:\\n|\\n[a-z]+:)`));
  return m ? m[1] : '';
}

describe('docker-compose.azure.yml', () => {
  test('runs the four backend services and no web container', () => {
    for (const s of ['db', 'inference', 'api', 'edge']) expect(service(s)).not.toBe('');
    expect(compose).not.toMatch(/\n  web:/);
  });

  test('lowers the container MTU, which Azure needs for pip/npm to work inside containers', () => {
    expect(compose).toMatch(/networks:\s*\n\s+default:\s*\n\s+driver_opts:\s*\n\s+com\.docker\.network\.driver\.mtu: "1350"/);
  });

  test('refuses to start without the secrets and the allowed web origin', () => {
    expect(compose).toContain('${POSTGRES_PASSWORD:?');
    expect(compose).toContain('${JWT_SECRET:?');
    expect(compose).toContain('${CORS_ORIGIN:?');
    expect(compose).toContain('${DOMAIN:?');
  });

  test('gives the browser absolute heatmap and API URLs on the VM domain', () => {
    expect(compose).toContain('PUBLIC_HEATMAP_BASE: https://${DOMAIN}/heatmaps');
    expect(compose).toContain('PUBLIC_API_ORIGIN: https://${DOMAIN}');
  });

  test('only the edge publishes ports, and only 80 and 443', () => {
    expect(service('db')).not.toMatch(/ports:/);
    expect(service('api')).not.toMatch(/ports:/);
    expect(service('inference')).not.toMatch(/ports:/);
    const ports = [...service('edge').matchAll(/- "(\d+):\d+(\/udp)?"/g)].map((m) => m[1]);
    expect(new Set(ports)).toEqual(new Set(['80', '443']));
  });

  test('every service has a memory limit that fits a 4 GB VM', () => {
    for (const s of ['db', 'inference', 'api', 'edge']) expect(service(s)).toMatch(/mem_limit:/);
    expect(service('inference')).toMatch(/INFERENCE_MEM_LIMIT:-2g/);
  });

  test('applies every migration on the first boot of an empty database', () => {
    expect(service('db')).toContain('../server/migrations:/docker-entrypoint-initdb.d:ro');
  });

  test('the API waits for a healthy database', () => {
    expect(service('api')).toMatch(/db:\s*\n\s+condition: service_healthy/);
  });

  test('the edge serves the model files read-only', () => {
    expect(service('edge')).toContain('../client/public/models:/srv/models:ro');
  });

  test('does not carry the placeholder certificate email that Let\'s Encrypt rejects', () => {
    expect(compose).not.toMatch(/example\.com/);
  });
});

describe('Caddyfile.azure', () => {
  test('has no certificate email placeholder', () => {
    expect(caddy).not.toMatch(/^\s*email\s/m);
    expect(caddy).not.toContain('example.com');
  });

  test('compression is limited to the API, because model files are fetched in exact byte ranges', () => {
    const apiBlock = caddy.match(/handle \/api\/\* \{([\s\S]*?)\n\t\}/)[1];
    expect(apiBlock).toContain('encode zstd gzip');
    const outsideApi = caddy.replace(apiBlock, '');
    expect(outsideApi).not.toMatch(/encode /);
  });

  test('routes /api to the API and /heatmaps to inference', () => {
    expect(caddy).toMatch(/handle \/api\/\*[\s\S]*reverse_proxy api:5000/);
    expect(caddy).toMatch(/handle \/heatmaps\/\*[\s\S]*reverse_proxy inference:5001/);
  });

  test('lets the Vercel page request model files in pieces (CORS for Range)', () => {
    const models = caddy.match(/handle \/models\/\* \{([\s\S]*?)\n\t\}/)[1];
    expect(models).toContain('Access-Control-Allow-Origin "*"');
    expect(models).toContain('Access-Control-Allow-Headers "Range"');
    expect(models).toMatch(/Access-Control-Expose-Headers "[^"]*Content-Range/);
  });

  test('answers the browser preflight request for model files without a body', () => {
    expect(caddy).toMatch(/@preflight method OPTIONS\s*\n\s*respond @preflight 204/);
  });

  test('marks responses as cross-origin readable for the isolated (COEP) Vercel page', () => {
    expect(caddy).toContain('Cross-Origin-Resource-Policy "cross-origin"');
  });

  test('serves ONNX files as binary and caches the versioned models forever', () => {
    expect(caddy).toContain('Content-Type "application/octet-stream"');
    expect(caddy).toMatch(/Cache-Control "public, max-age=31536000, immutable"/);
  });

  test('forces HTTPS in browsers', () => {
    expect(caddy).toContain('Strict-Transport-Security');
  });
});

describe('azure.env.example', () => {
  const keys = Object.fromEntries(
    envExample.split('\n').filter((l) => /^[A-Z_]+=/.test(l)).map((l) => [l.split('=')[0], l.slice(l.indexOf('=') + 1)])
  );

  test('lists everything the compose file requires', () => {
    for (const k of ['DOMAIN', 'CORS_ORIGIN', 'POSTGRES_PASSWORD', 'JWT_SECRET']) expect(keys).toHaveProperty(k);
  });

  test('ships no real secrets', () => {
    expect(keys.POSTGRES_PASSWORD).toBe('');
    expect(keys.JWT_SECRET).toBe('');
  });

  test('sizes inference for a 4 GB VM', () => {
    expect(keys.INFERENCE_MEM_LIMIT).toBe('2g');
    expect(Number(keys.INFERENCE_THREADS)).toBeLessThanOrEqual(2);
  });
});

describe('migration 005 (symptom text fusion)', () => {
  test('is idempotent, so it is safe to run twice', () => {
    expect(migration.match(/ADD COLUMN IF NOT EXISTS/g)).toHaveLength(4);
    expect(migration).not.toMatch(/DROP|DELETE|TRUNCATE/i);
  });

  test('runs in one transaction', () => {
    expect(migration).toMatch(/^BEGIN;/m);
    expect(migration).toMatch(/^COMMIT;/m);
  });

  test('adds text_used with a safe default plus the photo-only result columns', () => {
    expect(migration).toMatch(/text_used BOOLEAN NOT NULL DEFAULT FALSE/);
    for (const c of ['image_only_condition', 'image_only_confidence', 'image_only_scores']) expect(migration).toContain(c);
  });
});

describe('autodeploy.sh (pushes to main deploy themselves)', () => {
  const script = read('deploy', 'autodeploy.sh');

  test('the whole script is parsed before it runs, so a deploy that pulls a new version cannot change it mid-run', () => {
    expect(script.trimEnd().split('\n').pop()).toBe('main "$@"; exit $?');
  });

  test('is valid bash with Unix line endings (the VM runs it as checked out)', () => {
    expect(read('.gitattributes')).toMatch(/^\*\.sh text eol=lf$/m);
    if (process.platform === 'win32') return; // Windows checkouts convert line endings; CI runs on Linux
    expect(fs.readFileSync(path.join(root, 'deploy', 'autodeploy.sh'), 'utf8')).not.toContain('\r');
    const { status, stderr } = require('child_process').spawnSync('bash', ['-n', path.join(root, 'deploy', 'autodeploy.sh')]);
    expect(stderr.toString()).toBe('');
    expect(status).toBe(0);
  });

  test('waits for the services the compose file defines, and only deploys commits whose CI passed', () => {
    for (const name of ['api', 'inference', 'edge', 'db']) {
      expect(service(name)).not.toBe('');
      expect(script).toContain(`'^${name} `);
    }
    expect(script).toMatch(/check-runs/);
    expect(script).toMatch(/failure\)[\s\S]*not deploying/);
  });

  test('backs up the database before migrating, and stops a migration at its first error', () => {
    const body = script.slice(script.indexOf('\ndeploy() {'));
    expect(body.indexOf('backup_db')).toBeLessThan(body.indexOf('apply_migrations'));
    expect(body.indexOf('apply_migrations')).toBeLessThan(body.indexOf('compose up'));
    expect(script).toMatch(/psql -v ON_ERROR_STOP=1/);
  });

  test('migrations are applied in name order, so their names must be numbered and unique', () => {
    const names = fs.readdirSync(path.join(root, 'server', 'migrations')).filter((n) => n.endsWith('.sql'));
    for (const n of names) expect(n).toMatch(/^\d{3}_[a-z0-9_]+\.sql$/);
    const numbers = names.map((n) => n.slice(0, 3));
    expect(new Set(numbers).size).toBe(numbers.length);
  });

  test('builds the phone model into the folder the app downloads from', () => {
    const appDir = read('client', 'src', 'ondevice', 'config.js').match(/models\/(symptom-text-v\d+)/)[1];
    expect(script).toContain(`client/public/models/${appDir}`);
  });
});
