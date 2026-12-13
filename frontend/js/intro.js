// Opening animation: loose pages fly in and become the logo, which then moves to its place in the sidebar
// while the app opens behind it. Plays once per tab; click, press a key, or click the logo to skip or replay.
// A plain script (not a module), so it covers the page before anything else is drawn.
(() => {
  const KEY = 'askai.intro';
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ease = (x) => 1 - (1 - x) ** 4;
  const part = (t, a, b) => Math.min(1, Math.max(0, (t - a) / (b - a)));
  let appReady = false;
  addEventListener('askai:ready', () => { appReady = true; }, { once: true });

  // points along the strokes of the "A" in the logo (32 × 32 units)
  const along = (x1, y1, x2, y2, n) => Array.from({ length: n }, (_, i) => [x1 + ((x2 - x1) * i) / (n - 1), y1 + ((y2 - y1) * i) / (n - 1)]);
  const GLYPH = [...along(10, 22, 16, 9, 30), ...along(16, 9, 22, 22, 30), ...along(12.5, 17, 19.5, 17, 16)];

  function play() {
    if (document.getElementById('intro')) return;
    const root = document.createElement('div');
    root.id = 'intro';
    root.setAttribute('aria-hidden', 'true');
    root.innerHTML = `<canvas></canvas>
      <div class="in-mark"><svg viewBox="0 0 32 32"><defs><linearGradient id="inG" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#2563eb"/><stop offset="1" stop-color="#7c3aed"/></linearGradient></defs>
        <rect width="32" height="32" rx="8" fill="url(#inG)"/><path d="M10 22l6-13 6 13M12.5 17h7" stroke="#fff" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
      <div class="in-word">${[...'ASK AI'].map((c, i) => `<span style="--i:${i}">${c === ' ' ? '&nbsp;' : c}</span>`).join('')}</div>
      <p class="in-tag">Answers you can check</p>`;
    document.body.prepend(root);
    document.documentElement.classList.add('intro-on');

    const canvas = root.querySelector('canvas');
    const mark = root.querySelector('.in-mark');
    const g = canvas.getContext('2d');
    const dpr = Math.min(2, devicePixelRatio || 1);
    let W; let H;
    const size = () => { W = innerWidth; H = innerHeight; canvas.width = W * dpr; canvas.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0); };
    size();
    addEventListener('resize', size);
    const unit = () => mark.offsetWidth / 32;

    // every page starts somewhere out in the dark, at its own depth, and is heading for one point of the "A"
    const pages = GLYPH.map(([x, y], i) => {
      const a = Math.random() * Math.PI * 2;
      const far = 0.55 + Math.random() * 0.75;
      return { x, y, sx: Math.cos(a) * far, sy: Math.sin(a) * far, z: 1.4 + Math.random() * 3.6, spin: (Math.random() - 0.5) * 5, turn: (Math.random() - 0.5) * 1.6,
        start: 0.05 + Math.random() * 0.42, hue: i / GLYPH.length, lines: 2 + (i % 3) };
    });

    const draw = (t) => {
      g.clearRect(0, 0, W, H);
      const box = mark.getBoundingClientRect();
      const u = unit();
      const cx = box.left + box.width / 2;
      const cy = box.top + box.height / 2;
      const glow = part(t, 0.5, 1.5) * (1 - part(t, 2.6, 3.1));
      if (glow > 0) {
        const r = Math.max(W, H) * 0.42;
        const rg = g.createRadialGradient(cx, cy, 0, cx, cy, r);
        rg.addColorStop(0, `rgba(99, 70, 237, ${0.3 * glow})`);
        rg.addColorStop(0.45, `rgba(37, 99, 235, ${0.1 * glow})`);
        rg.addColorStop(1, 'rgba(0, 0, 0, 0)');
        g.fillStyle = rg;
        g.fillRect(cx - r, cy - r, r * 2, r * 2);
      }
      for (const p of pages) {
        const k = ease(part(t, p.start, p.start + 1.15));
        const gone = part(t, 1.45, 1.75); // by now they have become the strokes of the letter
        if (k <= 0 || gone >= 1) continue;
        const tx = cx + (p.x - 16) * u;
        const ty = cy + (p.y - 16) * u;
        const swirl = (1 - k) * p.turn;
        const ox = p.sx * W * (1 - k);
        const oy = p.sy * H * (1 - k);
        const x = tx + ox * Math.cos(swirl) - oy * Math.sin(swirl);
        const y = ty + ox * Math.sin(swirl) + oy * Math.cos(swirl);
        const dot = part(k, 0.93, 1); // stays a sheet of paper until just before it lands
        const s = u * 2.3 * (1 + (1 - k) * p.z * 4 + 0.5 * (1 - dot));
        const w = s * Math.abs(Math.cos((1 - k) * p.spin)) + 1; // turning in the air
        const h = s * (1.36 - 0.36 * dot);
        g.save();
        g.globalAlpha = Math.min(1, part(t, p.start, p.start + 0.25)) * (1 - gone);
        g.translate(x, y);
        g.rotate((1 - k) * p.spin * 0.6);
        g.fillStyle = p.hue < 0.4 ? '#ffffff' : p.hue < 0.72 ? '#dbe6ff' : '#e9dfff';
        g.beginPath();
        g.roundRect(-w / 2, -h / 2, w, h, Math.max(1, s * (0.06 + 0.44 * dot)));
        g.fill();
        if (s > 14 && w > 8) { // close enough to see it is a page of text
          g.fillStyle = p.hue < 0.5 ? 'rgba(37, 99, 235, .55)' : 'rgba(124, 58, 237, .55)';
          for (let l = 0; l < p.lines; l++) g.fillRect(-w * 0.32, -h * 0.26 + l * h * 0.2, w * (l ? 0.64 : 0.4), Math.max(1, h * 0.055));
        }
        g.restore();
      }
    };

    let t0 = null;
    let leaving = false;
    let over = false;
    const tick = (now) => {
      if (over) return;
      t0 ??= now;
      const t = (now - t0) / 1000;
      draw(t);
      root.classList.toggle('built', t > 1.42);
      root.classList.toggle('named', t > 1.62);
      if (!leaving && t > 2.55 && (appReady || t > 4.5)) leave();
      requestAnimationFrame(tick);
    };

    function end() {
      if (over) return;
      over = true;
      removeEventListener('resize', size);
      removeEventListener('keydown', leave, true);
      document.documentElement.classList.remove('intro-on', 'intro-out');
      root.remove();
    }

    /** The logo glides to the sidebar while the dark cover opens around it. */
    function leave() {
      if (leaving) return;
      leaving = true;
      root.classList.add('built', 'named', 'out');
      document.documentElement.classList.add('intro-out');
      const from = mark.getBoundingClientRect();
      const to = document.querySelector('.logo svg')?.getBoundingClientRect();
      const seen = to && to.width && to.right > 0;
      const x = seen ? to.left + to.width / 2 : from.left + from.width / 2;
      const y = seen ? to.top + to.height / 2 : from.top + from.height / 2;
      root.style.setProperty('--x', `${x}px`);
      root.style.setProperty('--y', `${y}px`);
      mark.style.transform = seen ? `translate(${x - from.left - from.width / 2}px, ${y - from.top - from.height / 2}px) scale(${to.width / from.width})` : 'scale(1.4)';
      if (!seen) mark.style.opacity = 0;
      setTimeout(end, 950);
    }

    root.addEventListener('click', leave);
    addEventListener('keydown', leave, true);
    requestAnimationFrame(tick);
    setTimeout(() => { if (!over && !leaving) leave(); }, 7000); // never stands in the way, even in a background tab
  }

  window.playIntro = () => { if (!calm) play(); };
  let seen = calm;
  try { seen = seen || sessionStorage.getItem(KEY); sessionStorage.setItem(KEY, '1'); } catch { /* storage is blocked: just play it */ }
  if (!seen) play();
})();
