// Cloudflare Worker: password gate in front of the app container.
import { DurableObject } from 'cloudflare:workers';

const PORT = 8080;
const INSTANCE = 'standard-3'; // 2 vCPU, 8 GiB RAM, 16 GB disk
const IDLE_MS = 20 * 60 * 1000; // sleeps (and stops billing) after this long without requests
const SECRETS = ['MONGODB_URI', 'QDRANT_URL', 'QDRANT_API_KEY', 'GROQ_API_KEY'];
const OPTIONAL = ['MONGODB_DB', 'QDRANT_COLLECTION', 'STORAGE_BACKEND', 'LLM_MODELS', 'LLM_FAST_MODELS', 'VLM_MODELS',
  'EXTRACTION_ENGINE', 'DOCLING_OCR_LANGS', 'TRANSLATE_BLOCK_PAGES'];

const text = (body, status, headers = {}) => new Response(body, { status, headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store', ...headers } });

async function passwordOk(request, password) {
  const m = /^Basic (.+)$/i.exec(request.headers.get('Authorization') || '');
  if (!m) return false;
  let given;
  try {
    const raw = new TextDecoder().decode(Uint8Array.from(atob(m[1]), (c) => c.charCodeAt(0)));
    given = raw.slice(raw.indexOf(':') + 1);
  } catch {
    return false;
  }
  const digest = (s) => crypto.subtle.digest('SHA-256', new TextEncoder().encode(s));
  const [a, b] = await Promise.all([digest(given), digest(password)]);
  return crypto.subtle.timingSafeEqual(a, b);
}

export default {
  async fetch(request, env) {
    // fail closed: never expose the app without a password
    if (!env.APP_PASSWORD) return text('APP_PASSWORD is not set. Run the deploy command again.', 503);
    if (!(await passwordOk(request, env.APP_PASSWORD))) {
      return text('Password required', 401, { 'WWW-Authenticate': 'Basic realm="CiteLens", charset="UTF-8"' });
    }
    // browsers attach the saved password to requests from other sites too, so refuse those
    const site = request.headers.get('Sec-Fetch-Site');
    const opening = request.method === 'GET' && request.headers.get('Sec-Fetch-Mode') === 'navigate';
    if ((site === 'cross-site' || site === 'same-site') && !opening) return text('Cross-site request refused', 403);
    const missing = SECRETS.filter((k) => !env[k]);
    if (missing.length) return text(`Missing secrets: ${missing.join(', ')}. Run the deploy command again.`, 503);

    const url = new URL(request.url);
    url.protocol = 'http:';
    url.host = 'container';
    const headers = new Headers(request.headers);
    headers.delete('host');
    headers.delete('Authorization'); // the app does not need the password
    const res = await env.APP.getByName('main').fetch(new Request(new Request(url, request), { headers }));
    if (res.status === 503 && res.headers.get('X-Waking') && opening) return wakingPage();
    return res;
  },
};

function wakingPage() {
  return new Response(`<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><meta http-equiv="refresh" content="4"><title>Starting…</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;font:16px system-ui;background:#0b0d16;color:#e8eaf2;text-align:center}i{display:block;width:38px;height:38px;margin:0 auto 18px;border-radius:50%;border:4px solid #2a2f45;border-top-color:#8b5cf6;animation:s 1s linear infinite}@keyframes s{to{transform:rotate(1turn)}}p{color:#8b90a3}</style>
<div><i></i><b>Waking up</b><p>The app was asleep. This can take a minute or two.</p></div>`, { status: 503, headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'Retry-After': '4' } });
}

export class AppContainer extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    if (ctx.container?.running) {
      ctx.blockConcurrencyWhile(() => ctx.container.setInactivityTimeout(IDLE_MS));
      this.watch();
    }
  }

  async fetch(request) {
    this.starting ??= this.ensureReady().finally(() => { this.starting = undefined; });
    try {
      // page loads get the "waking up" page quickly; API calls wait for the app
      const patience = request.headers.get('Sec-Fetch-Mode') === 'navigate' ? 6000 : 110000;
      await Promise.race([this.starting, scheduler.wait(patience).then(() => { throw new Error('still starting'); })]);
    } catch (e) {
      console.log('not ready:', e.message);
      return text('The app is starting, try again in a moment.', 503, { 'X-Waking': '1', 'Retry-After': '5' });
    }
    return this.ctx.container.getTcpPort(PORT).fetch(request);
  }

  async ensureReady() {
    const c = this.ctx.container;
    if (this.ready && c.running) return;
    this.ready = false;
    if (c.running) {
      // after a new deploy, replace a container that still runs the previous image
      const info = await c.inspect();
      if (info?.image && info.image !== c.images.base) await c.destroy();
    }
    if (!c.running) {
      const env = { REQUIRE_PASSWORD: 'false' }; // this Worker already checks the password
      for (const k of [...SECRETS, ...OPTIONAL]) if (this.env[k]) env[k] = String(this.env[k]);
      c.start({ image: c.images.base, instance: INSTANCE, enableInternet: true, env });
    }
    this.watch();
    await c.setInactivityTimeout(IDLE_MS);
    const port = c.getTcpPort(PORT);
    for (let i = 0; i < 240; i++) {
      try {
        const r = await port.fetch('http://container/livez', { signal: AbortSignal.timeout(2000) });
        await r.body?.cancel();
        if (r.ok) { this.ready = true; return; }
      } catch { /* not listening yet */ }
      await scheduler.wait(500);
    }
    throw new Error('container did not become ready');
  }

  watch() {
    this.monitoring ??= this.ctx.container.monitor()
      .catch((e) => console.error('container failed:', e))
      .finally(() => { this.monitoring = undefined; this.ready = false; });
    this.ctx.waitUntil(this.monitoring);
  }
}
