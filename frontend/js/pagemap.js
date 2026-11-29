// Page map: every dot is a real page, grouped by document. Hover previews a page, click opens it,
// clusters can be dragged. Pauses when off screen and stays still for reduced-motion users.
import { api } from './api.js';
import { el } from './ui.js';

const GOLDEN = 2.399963;
const MAX_DOCS = 14;
const MAX_DOTS = 90; // longer documents are sampled evenly
const calm = matchMedia('(prefers-reduced-motion: reduce)');

export class PageMap {
  constructor(host, { onOpen }) {
    this.host = host;
    this.onOpen = onOpen;
    this.clusters = new Map();
    this.mouse = null;
    this.hot = null;
    this.visible = true;
    this.canvas = el('canvas', { 'aria-label': 'Map of your pages. Each dot is a page; the document cards below give the same access.', role: 'img' });
    this.tip = el('div', { class: 'pmap-tip' });
    this.tip.innerHTML = '<div class="pmap-img"><img alt=""></div><b></b><span></span>';
    this.note = el('div', { class: 'pmap-note' });
    host.append(this.canvas, this.tip, this.note);
    this.g = this.canvas.getContext('2d');
    this.bind();
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.io = new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; });
    this.io.observe(host);
    this.resize();
    this.last = performance.now();
    this.frame = (t) => {
      if (!host.isConnected) { this.ro.disconnect(); this.io.disconnect(); return; }
      if (this.visible) this.draw(t);
      requestAnimationFrame(this.frame);
    };
    requestAnimationFrame(this.frame);
  }

  setDocs(docs, colorOf) {
    const ready = docs.filter((d) => d.status === 'ready' && d.page_count).slice(0, MAX_DOCS);
    const sig = ready.map((d) => `${d.id}:${d.page_count}:${colorOf(d)}`).join();
    if (sig === this.sig) return;
    this.sig = sig;
    const keep = new Set(ready.map((d) => d.id));
    for (const id of this.clusters.keys()) if (!keep.has(id)) this.clusters.delete(id);
    for (const d of ready) {
      const n = Math.min(MAX_DOTS, d.page_count);
      const old = this.clusters.get(d.id);
      if (old && old.dots.length === n) { Object.assign(old, { doc: d, cssVar: colorOf(d) }); continue; }
      // new pages fly in from outside the map and settle into place
      const dots = Array.from({ length: n }, (_, k) => {
        const a = Math.random() * 6.283;
        const far = calm.matches ? 0 : Math.max(this.w, this.h) * (0.5 + Math.random() * 0.3);
        return { page: 1 + Math.round((k * (d.page_count - 1)) / Math.max(1, n - 1)), x: this.w / 2 + Math.cos(a) * far, y: this.h / 2 + Math.sin(a) * far, vx: 0, vy: 0, s: 1 };
      });
      this.clusters.set(d.id, { doc: d, cssVar: colorOf(d), dots, rot: Math.random() * 6.283, cx: this.w / 2, cy: this.h / 2 });
    }
    const hidden = docs.filter((d) => d.status === 'ready').length - ready.length;
    this.note.textContent = !ready.length ? 'Upload a document and its pages will appear here'
      : `Each dot is a page${hidden > 0 ? ` · ${hidden} more document${hidden > 1 ? 's' : ''} not shown` : ''}`;
    this.layout();
  }

  resize() {
    const r = this.host.getBoundingClientRect();
    if (!r.width) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    this.w = r.width;
    this.h = r.height;
    this.canvas.width = r.width * dpr;
    this.canvas.height = r.height * dpr;
    this.g.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.layout();
  }

  layout() {
    const list = [...this.clusters.values()].sort((a, b) => b.dots.length - a.dots.length);
    if (!list.length || !this.w) return;
    const total = list.reduce((n, c) => n + c.dots.length + 4, 0);
    // names need room: with many documents the hover card names them instead
    this.labels = list.length <= (this.w > 450 ? 5 : 3);
    this.gap = Math.max(5, Math.min(24, Math.sqrt(((this.labels ? 0.34 : 0.27) * this.w * (this.h - 40)) / (Math.PI * total))));
    this.gap = Math.min(this.gap, (Math.min(this.w, this.h - 60) / 2 - 12) / Math.sqrt(list[0].dots.length));
    list.forEach((c, i) => {
      c.r = Math.max(this.labels ? 20 : 13, this.gap * Math.sqrt(c.dots.length) + 7);
      // footprint includes the name under the circle, so labels never sit on another cluster
      c.hw = this.labels ? Math.max(c.r, Math.min(66, c.doc.filename.length * 3.4)) + 9 : c.r + 5;
      c.hh = this.labels ? c.r + 17 : c.r + 5;
      const a = i * GOLDEN;
      const d = i ? 40 * Math.sqrt(i) : 0;
      c.cx = this.w / 2 + Math.cos(a) * d;
      c.cy = this.h / 2 + Math.sin(a) * d;
    });
    for (let n = 0; n < 320; n++) {
      list.forEach((c) => { c.cx += (this.w / 2 - c.cx) * 0.006; c.cy += (this.h / 2 - 14 - c.cy) * 0.01; });
      for (let i = 0; i < list.length; i++) {
        for (let k = i + 1; k < list.length; k++) {
          const [a, b] = [list[i], list[k]];
          const dx = b.cx - a.cx;
          const dy = b.cy - a.cy;
          const ox = a.hw + b.hw - Math.abs(dx);
          const oy = a.hh + b.hh - Math.abs(dy);
          if (!this.labels) {
            const dist = Math.hypot(dx, dy) || 0.01;
            const over = (a.hw + b.hw - dist) / dist / 2;
            if (over > 0) { a.cx -= dx * over; a.cy -= dy * over; b.cx += dx * over; b.cy += dy * over; }
            continue;
          }
          if (ox <= 0 || oy <= 0) continue;
          if (ox / this.w < oy / this.h) { const m = (ox / 2) * (dx < 0 ? -1 : 1); a.cx -= m; b.cx += m; } else { const m = (oy / 2) * (dy < 0 ? -1 : 1); a.cy -= m; b.cy += m; }
        }
      }
      list.forEach((c) => this.clamp(c));
    }
    // centre the whole group
    const mid = (lo, hi) => (Math.min(...list.map(lo)) + Math.max(...list.map(hi))) / 2;
    const sx = this.w / 2 - mid((c) => c.cx - c.hw, (c) => c.cx + c.hw);
    const sy = (this.h - 20) / 2 - mid((c) => c.cy - c.r, (c) => c.cy + c.r + 24);
    list.forEach((c) => { c.cx += sx; c.cy += sy; this.clamp(c); });
  }

  clamp(c) {
    c.cx = Math.max(c.r + 4, Math.min(this.w - c.r - 4, c.cx));
    c.cy = Math.max(c.r + 4, Math.min(this.h - c.r - 38, c.cy));
  }

  bind() {
    const at = (e) => { const r = this.canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    this.canvas.addEventListener('pointermove', (e) => {
      this.mouse = at(e);
      if (this.drag) {
        this.drag.moved = this.drag.moved || Math.hypot(this.mouse.x - this.drag.x, this.mouse.y - this.drag.y) > 5;
        if (this.drag.moved) {
          this.drag.c.cx = this.mouse.x - this.drag.ox;
          this.drag.c.cy = this.mouse.y - this.drag.oy;
          this.clamp(this.drag.c);
        }
      }
    });
    this.canvas.addEventListener('pointerleave', () => { if (!this.drag) this.mouse = null; });
    this.canvas.addEventListener('pointerdown', (e) => {
      this.mouse = at(e);
      this.pick();
      if (!this.hot) return;
      const c = this.hot.c;
      this.drag = { c, dot: this.hot.dot, x: this.mouse.x, y: this.mouse.y, ox: this.mouse.x - c.cx, oy: this.mouse.y - c.cy, moved: false };
      if (e.pointerType === 'mouse') this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener('pointerup', () => {
      const d = this.drag;
      this.drag = null;
      if (d && !d.moved) this.onOpen(d.c.doc.id, d.dot.page);
    });
    this.canvas.addEventListener('pointercancel', () => { this.drag = null; this.mouse = null; });
  }

  pick() {
    this.hot = null;
    if (!this.mouse) return;
    for (const c of this.clusters.values()) {
      if (Math.hypot(this.mouse.x - c.cx, this.mouse.y - c.cy) > c.r + 8) continue;
      let best = null;
      let bd = 1e9;
      for (const d of c.dots) {
        const k = Math.hypot(this.mouse.x - d.x, this.mouse.y - d.y);
        if (k < bd) { bd = k; best = d; }
      }
      this.hot = { c, dot: best };
      return;
    }
  }

  draw(t) {
    const { g } = this;
    const dt = Math.min(0.05, (t - this.last) / 1000);
    this.last = t;
    g.clearRect(0, 0, this.w, this.h);
    if (!this.drag) this.pick();
    const css = getComputedStyle(document.documentElement);
    const text = css.getPropertyValue('--text').trim();
    const muted = css.getPropertyValue('--muted').trim();
    for (const c of this.clusters.values()) {
      const on = this.hot?.c === c;
      const color = css.getPropertyValue(c.cssVar).trim() || '#8b5cf6';
      if (!on && !calm.matches) c.rot += dt * 0.05;
      g.globalAlpha = on ? 0.16 : 0.07;
      g.fillStyle = color;
      g.beginPath();
      g.arc(c.cx, c.cy, c.r + (on ? 7 : 3), 0, 6.2832);
      g.fill();
      c.dots.forEach((d, k) => {
        const rad = this.gap * Math.sqrt(k + 0.5);
        const tx = c.cx + Math.cos(c.rot + k * GOLDEN) * rad;
        const ty = c.cy + Math.sin(c.rot + k * GOLDEN) * rad;
        if (calm.matches) { d.x = tx; d.y = ty; } else {
          d.vx = (d.vx + (tx - d.x) * 34 * dt) * 0.86;
          d.vy = (d.vy + (ty - d.y) * 34 * dt) * 0.86;
          d.x += d.vx * dt * 14;
          d.y += d.vy * dt * 14;
        }
        const near = this.mouse ? Math.max(0, 1 - Math.hypot(this.mouse.x - d.x, this.mouse.y - d.y) / 70) : 0;
        const hot = on && this.hot.dot === d;
        d.s += ((hot ? 2.3 : 1 + near * 0.8) - d.s) * 0.25;
        g.globalAlpha = hot ? 1 : on ? 0.9 : this.hot ? 0.35 : 0.72;
        g.fillStyle = hot ? text : color;
        g.beginPath();
        g.arc(d.x, d.y, Math.max(2.2, this.gap * 0.25) * d.s, 0, 6.2832);
        g.fill();
      });
      if (!this.labels) continue;
      const name = c.doc.filename.replace(/\.[^.]+$/, '');
      g.globalAlpha = on ? 1 : 0.85;
      g.fillStyle = on ? text : muted;
      g.font = `600 11.5px ${css.getPropertyValue('--font')}`;
      g.textAlign = 'center';
      g.fillText(name.length > 20 ? `${name.slice(0, 19)}…` : name, c.cx, c.cy + c.r + 19);
    }
    g.globalAlpha = 1;
    this.canvas.style.cursor = this.drag?.moved ? 'grabbing' : this.hot ? 'pointer' : 'default';
    this.tooltip();
  }

  tooltip() {
    const h = this.hot;
    const show = h && !this.drag?.moved;
    this.tip.classList.toggle('show', !!show);
    if (!show) { this.tipKey = null; clearTimeout(this.tipTimer); return; }
    const key = `${h.c.doc.id}:${h.dot.page}`;
    if (key !== this.tipKey) {
      this.tipKey = key;
      this.tip.querySelector('b').textContent = h.c.doc.filename;
      this.tip.querySelector('span').textContent = `Page ${h.dot.page} of ${h.c.doc.page_count}`;
      const img = this.tip.querySelector('img');
      img.classList.remove('in');
      clearTimeout(this.tipTimer);
      this.tipTimer = setTimeout(() => {
        img.onload = () => { if (this.tipKey === key) img.classList.add('in'); };
        img.src = api.pageImageUrl(h.c.doc.id, h.dot.page);
      }, 110);
    }
    const x = h.dot.x > this.w / 2 ? h.dot.x - 176 : h.dot.x + 22;
    this.tip.style.transform = `translate(${Math.max(0, Math.min(this.w - 154, x))}px, ${Math.max(0, Math.min(this.h - 236, h.dot.y - 110))}px)`;
  }
}
