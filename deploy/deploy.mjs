// npm run deploy — builds the image, deploys to Cloudflare and uploads the secrets from .env
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

const fail = (m) => { console.error(`\n✖ ${m}\n`); process.exit(1); };
const SECRETS = ['MONGODB_URI', 'QDRANT_URL', 'QDRANT_API_KEY', 'GROQ_API_KEY', 'APP_PASSWORD'];
const OPTIONAL = ['MONGODB_DB', 'QDRANT_COLLECTION', 'STORAGE_BACKEND', 'LLM_MODELS', 'LLM_FAST_MODELS', 'VLM_MODELS',
  'EXTRACTION_ENGINE', 'DOCLING_OCR_LANGS', 'TRANSLATE_BLOCK_PAGES'];

if (!existsSync('.env')) fail('No .env file. Copy .env.example to .env and fill it in.');
const env = {};
for (const line of readFileSync('.env', 'utf8').split(/\r?\n/)) {
  const m = /^\s*([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*$/.exec(line);
  if (m) env[m[1]] = m[2].replace(/^(["'])(.*)\1$/, '$2');
}
const bad = SECRETS.filter((k) => !env[k] || /^<.*>$/.test(env[k]) || env[k].includes('<'));
if (bad.length) fail(`Fill these in .env first: ${bad.join(', ')}`);
if (env.APP_PASSWORD.length < 12) fail('APP_PASSWORD must have at least 12 characters: it protects a public website.');
// local disk is wiped whenever the container sleeps
if ((env.STORAGE_BACKEND || 'gridfs').toLowerCase() === 'local') fail('Set STORAGE_BACKEND=gridfs: files on local disk would be lost on Cloudflare.');
if (spawnSync('docker', ['info'], { stdio: 'ignore' }).status !== 0) fail('Docker is not running. Start Docker Desktop and try again.');

const pkg = createRequire(import.meta.url).resolve('wrangler/package.json');
const bin = join(dirname(pkg), JSON.parse(readFileSync(pkg, 'utf8')).bin.wrangler);
const wrangler = (args, input) => {
  const r = spawnSync(process.execPath, [bin, ...args], { stdio: [input === undefined ? 'inherit' : 'pipe', 'inherit', 'inherit'], input });
  if (r.status !== 0) fail(`wrangler ${args[0]} failed (see above).`);
};

console.log('1/2  Building the image and deploying (the first time takes a while)…');
wrangler(['deploy']);
console.log('2/2  Uploading secrets…');
const secrets = Object.fromEntries([...SECRETS, ...OPTIONAL].filter((k) => env[k]).map((k) => [k, env[k]]));
wrangler(['secret', 'bulk'], JSON.stringify(secrets)); // via stdin, so nothing is written to disk
console.log('\n✔ Deployed. Open the workers.dev address above, leave the user name empty or type anything, and use APP_PASSWORD.');
console.log('  The very first start can take several minutes while Cloudflare prepares the container.');
