// Document viewer side panel: page renders with bbox highlights, chunk map overlay,
// extracted text, embedded images and document info / TOC.
import { api } from './api.js';
import { clock, copyText, docIcon, docLength, el, esc, icon, isRecording, modal, toast } from './ui.js';

/** How far the search through the pictures of a video is. */
function visualState(d) {
  const v = d.visuals;
  if (d.kind === 'video' && d.screen_text?.state === 'reading') return ` · reading text on screen${d.screen_text.total ? ` ${d.screen_text.done} of ${d.screen_text.total}` : '…'}`;
  if (d.kind !== 'video' || !v) return '';
  return { finding: ' · looking for pictures…', describing: ` · describing pictures ${v.done} of ${v.total}`, waiting: ` · pictures ${v.done} of ${v.total}, waiting for the Groq limit`, paused: ` · ${v.done} of ${v.total} pictures described` }[v.state] || '';
}

const TABS = [
  ['page', 'Page', 'eye'],
  ['text', 'Text', 'text'],
  ['images', 'Images', 'image'],
  ['info', 'Info', 'info'],
];

export class Viewer {
  constructor(root) {
    this.root = root;
    this.cache = new Map();
    this.tab = 'page';
    this.highlights = [];
    this.showChunks = false;
    this.docId = null;
    root.innerHTML = `
      <div class="viewer-inner">
        <div class="viewer-head">
          <div class="vt-icon">${icon('file', 18)}</div>
          <div class="vt-text"><div class="vt-name"></div><div class="vt-meta"></div></div>
          <a class="icon-btn" data-act="download" title="Open original" target="_blank" rel="noopener">${icon('upload')}</a>
          <button class="icon-btn" data-act="close" title="Close (Esc)">${icon('x')}</button>
        </div>
        <div class="tabs viewer-tabs">${TABS.map(([k, l, ic]) => `<button data-vtab="${k}">${icon(ic, 14)}<span>${l}</span></button>`).join('')}<span class="tab-ink"></span></div>
        <div class="viewer-body"></div>
        <div class="viewer-foot">
          <button class="icon-btn" data-act="prev" title="Previous page (←)">${icon('chevL')}</button>
          <div class="pager"><input type="number" min="1" class="page-input" aria-label="Page"><span class="page-total"></span></div>
          <button class="icon-btn" data-act="next" title="Next page (→)">${icon('chevR')}</button>
          <div class="hl-jump"></div>
          <label class="switch" title="Show how the page was chunked"><input type="checkbox" data-act="chunks"><span class="track"><span class="knob"></span></span><span>Chunks</span></label>
        </div>
      </div>`;
    this.body = root.querySelector('.viewer-body');
    this.pageInput = root.querySelector('.page-input');
    root.addEventListener('click', (e) => this.onClick(e));
    this.pageInput.addEventListener('change', () => this.go(+this.pageInput.value));
    root.querySelector('[data-act="chunks"]').addEventListener('change', (e) => { this.showChunks = e.target.checked; this.renderTab(); });
    document.addEventListener('keydown', (e) => {
      if (!document.body.classList.contains('viewer-open')) return;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      if (document.querySelector('.modal-backdrop')) return;
      if (e.key === 'ArrowLeft') this.go(this.page - 1);
      else if (e.key === 'ArrowRight') this.go(this.page + 1);
      else if (e.key === 'Escape') this.close();
    });
  }

  get isOpen() { return document.body.classList.contains('viewer-open'); }

  /** time: for recordings, the second to play from */
  async open(docId, page = 1, highlights = [], tab = 'page', question = '', time = null) {
    const token = (this.token = (this.token || 0) + 1);
    this.question = question;
    document.body.classList.add('viewer-open');
    if (docId !== this.docId || !this.doc) {
      this.docId = docId;
      this.doc = null;
      this.stop();
      this.body.innerHTML = '<div class="v-loading"><div class="skeleton page-skel"></div></div>';
      try {
        const doc = await api.getDoc(docId);
        if (token !== this.token) return; // another document was opened meanwhile
        this.doc = doc;
      } catch (e) {
        if (token !== this.token) return;
        this.body.innerHTML = `<div class="empty small">${icon('alert', 28)}<p>${esc(e.message)}</p></div>`;
        return;
      }
    }
    this.highlights = (highlights || []).filter((h) => h && h.bbox && h.page);
    this.tab = tab;
    this.renderHead();
    if (isRecording(this.doc)) { await this.openRecording(time); return; }
    await this.go(page || this.highlights[0]?.page || 1, true);
  }

  close() { this.player?.pause(); document.body.classList.remove('viewer-open'); }

  /** Let go of the player, so a closed recording stops loading. */
  stop() {
    if (!this.player) return;
    this.player.pause();
    this.player.removeAttribute('src');
    this.player.load();
    this.player = null;
  }

  // ── recordings ──────────────────────────────────────────────
  async openRecording(time) {
    if (!this.player) {
      const video = this.doc.kind === 'video';
      const player = el(video ? 'video' : 'audio', { controls: true, preload: 'metadata', playsinline: true, src: api.mediaUrl(this.docId) });
      const lines = el('div', { class: 'said', html: '<div class="skeleton text-skel"></div>'.repeat(5) });
      const search = el('input', { type: 'search', placeholder: 'Search the transcript', 'aria-label': 'Search the transcript' });
      this.player = player;
      this.lines = lines;
      this.said = [];
      this.body.replaceChildren(el('div', { class: `rec ${this.doc.kind}` }, el('div', { class: 'rec-top' }, player, el('label', { class: 'search', html: icon('search', 14) }, search)), lines));
      player.addEventListener('timeupdate', () => { if (this.player === player) this.follow(); });
      player.addEventListener('seeked', () => { if (this.player === player) this.follow(true); });
      player.addEventListener('error', () => { if (this.player === player && player.error) toast('This recording could not be played', 'err'); });
      lines.addEventListener('click', (e) => { const b = e.target.closest('[data-i]'); if (b && !getSelection().toString()) this.playFrom(this.said[+b.dataset.i].start); });
      search.addEventListener('input', () => {
        const q = search.value.trim().toLowerCase();
        this.said.forEach((s) => s.node.classList.toggle('hidden', !!q && !s.text.toLowerCase().includes(q)));
      });
      api.transcript(this.docId).then((r) => {
        if (this.player !== player) return;
        const shown = (r.visuals || []).map((v) => ({ ...v, seen: true, text: [v.description, v.text].filter(Boolean).join(' ') }));
        for (const x of r.screen_text || []) { // texts that appear together become one row
          const p = shown.findLast((v) => v.words && Math.abs(v.start - x.start) < 0.6);
          if (p) p.text += ` · ${x.text}`; else shown.push({ start: x.start, end: x.end, seen: true, words: true, text: x.text });
        }
        this.said = [...r.segments, ...shown].sort((a, b) => a.start - b.start || (b.seen ? 1 : -1)).map((s, i) => ({ ...s,
          node: s.words ? el('button', { class: 'seen words', dataset: { i }, title: 'Text on screen' }, el('time', { text: clock(s.start) }), el('span', { text: s.text }))
            : s.seen ? el('button', { class: 'seen', dataset: { i }, title: 'Shown on screen' }, el('time', { text: clock(s.start) }), el('img', { src: api.imageUrl(s.image_id), loading: 'lazy', alt: '' }), el('span', { text: s.description || s.text }))
            : el('button', { dataset: { i } }, el('time', { text: clock(s.start) }), el('span', { text: s.text })) }));
        lines.replaceChildren(...this.said.map((s) => s.node));
        this.follow(true);
      }).catch((e) => { if (this.player === player) lines.innerHTML = `<div class="empty small"><p>${esc(e.message)}</p></div>`; });
    }
    if (Number.isFinite(time)) this.playFrom(time);
  }

  playFrom(time) {
    const p = this.player;
    const start = () => {
      if (this.player !== p) return;
      p.currentTime = Math.max(0, time);
      p.play().catch((e) => { if (e.name === 'NotAllowedError') toast(`Ready at ${clock(time)} — press play`, 'info'); });
    };
    if (p.readyState >= 1) start(); else p.addEventListener('loadedmetadata', start, { once: true });
  }

  /** Mark the line being said, and keep it in view while playing. */
  follow(jump = false) {
    const t = this.player.currentTime + 0.05;
    const now = this.said.findLast((s) => !s.seen && s.start <= t);
    if (now === this.now && !jump) return;
    this.now?.node.classList.remove('now');
    this.now = now;
    if (!now) return;
    now.node.classList.add('now');
    if (jump || !this.player.paused) {
      const box = this.lines;
      box.scrollTo({ top: now.node.offsetTop - box.offsetTop - box.clientHeight / 3, behavior: jump ? 'auto' : 'smooth' });
    }
  }

  renderHead() {
    const d = this.doc;
    const rec = isRecording(d);
    this.root.classList.toggle('recording', rec);
    this.root.querySelector('.vt-icon').innerHTML = icon(docIcon(d), 18);
    this.root.querySelector('.vt-name').textContent = d.filename;
    this.root.querySelector('.vt-meta').textContent = rec ? `${docLength(d)}${visualState(d)}` : [`${d.page_count ?? '?'} pages`, `${d.chunk_count ?? 0} chunks`, `${d.image_count ?? 0} images`].join(' · ');
    this.root.querySelector('[data-act="download"]').href = api.fileUrl(d.id);
    this.root.querySelector('.page-total').textContent = `/ ${d.page_count || 1}`;
    this.pageInput.max = d.page_count || 1;
    const pages = [...new Set(this.highlights.map((h) => h.page))].sort((a, b) => a - b);
    this.root.querySelector('.hl-jump').innerHTML = pages.length > 1
      ? pages.slice(0, 8).map((p) => `<button class="chip tiny" data-goto="${p}">p.${p}</button>`).join('')
      : '';
  }

  async go(n, force = false) {
    if (!this.doc || isRecording(this.doc)) return;
    const total = this.doc.page_count || 1;
    n = Math.max(1, Math.min(total, Math.round(n) || 1));
    if (n === this.page && !force) return;
    const dir = n >= (this.page || 0) ? 1 : -1;
    this.page = n;
    this.pageInput.value = n;
    this.root.querySelectorAll('[data-goto]').forEach((b) => b.classList.toggle('active', +b.dataset.goto === n));
    this.detail = null;
    this.chunks = null;
    this.renderTab(dir);
    try {
      this.detail = await this.loadPage(n);
      if (this.page === n) this.renderTab(dir);
    } catch (e) {
      toast(e.message, 'err');
    }
  }

  async loadPage(n) {
    const key = `${this.docId}:${n}`;
    if (!this.cache.has(key)) this.cache.set(key, api.getPage(this.docId, n).catch((e) => { this.cache.delete(key); throw e; }));
    return this.cache.get(key);
  }

  setTab(t) {
    this.tab = t;
    this.renderTab();
  }

  renderTab(dir = 0) {
    this.root.querySelectorAll('[data-vtab]').forEach((b) => b.classList.toggle('active', b.dataset.vtab === this.tab));
    moveInk(this.root.querySelector('.viewer-tabs'));
    const body = this.body;
    body.classList.remove('slide-l', 'slide-r');
    void body.offsetWidth;
    if (dir) body.classList.add(dir > 0 ? 'slide-l' : 'slide-r');
    if (this.tab === 'page') return this.renderPage();
    if (this.tab === 'text') return this.renderText();
    if (this.tab === 'images') return this.renderImages();
    return this.renderInfo();
  }

  renderPage() {
    const d = this.detail;
    const w = d?.width || 612;
    const h = d?.height || 792;
    const n = this.page;
    const stage = el('div', { class: 'page-stage' });
    const frame = el('div', { class: 'page-frame loading', style: { aspectRatio: `${w} / ${h}` } });
    const img = el('img', { alt: `Page ${n}`, draggable: 'false' });
    img.onload = () => frame.classList.remove('loading');
    img.onerror = () => { frame.classList.remove('loading'); frame.classList.add('broken'); };
    img.src = api.pageImageUrl(this.docId, n);
    const overlay = el('div', { class: 'overlay' });
    frame.append(img, overlay);
    stage.append(frame);
    const pct = (b) => ({ left: `${(b[0] / w) * 100}%`, top: `${(b[1] / h) * 100}%`, width: `${((b[2] - b[0]) / w) * 100}%`, height: `${((b[3] - b[1]) / h) * 100}%` });

    // a box around the whole page marks nothing, so leave it out
    const hl = this.highlights.filter((x) => x.page === n && !((x.bbox[2] - x.bbox[0]) > w * 0.97 && (x.bbox[3] - x.bbox[1]) > h * 0.97));
    hl.forEach((x, i) => {
      const has = Number.isFinite(x.confidence);
      const box = el('div', { class: `hl${x.bbox[1] < h * 0.03 ? ' low' : ''}`, style: { ...pct(x.bbox), animationDelay: `${i * 60}ms` } });
      if (has) box.append(el('span', { class: 'hl-tag', text: `Confidence ${x.confidence}%`, title: 'How closely this chunk matches your question' }));
      overlay.append(box);
    });

    const card = el('div', { class: 'chunk-card hidden' });
    if (this.showChunks && d) {
      const draw = (chunks) => {
        chunks.forEach((c) => {
          const hue = (c.chunk_index * 47) % 360;
          (c.rects?.length ? c.rects : c.bboxes || []).filter((r) => r.page === n).forEach((r) => {
            const box = el('div', {
              class: `chunk-box ${c.type === 'table' ? 'table' : ''}`,
              style: { ...pct(r.bbox), '--h': hue },
              title: `Chunk #${c.chunk_index} · ${c.token_count} tokens`,
            });
            box.addEventListener('click', (e) => {
              e.stopPropagation();
              overlay.querySelectorAll('.chunk-box.sel').forEach((x) => x.classList.remove('sel'));
              overlay.querySelectorAll('.chunk-box').forEach((x) => { if (x.style.getPropertyValue('--h') == hue) x.classList.add('sel'); });
              card.classList.remove('hidden');
              card.style.setProperty('--h', hue);
              card.innerHTML = `<div class="cc-head"><span class="cc-dot"></span><b>Chunk #${c.chunk_index}</b><span class="muted">${c.type} · ${c.token_count} tokens · pages ${c.pages.join(', ')}</span></div>
                ${c.section_path?.length ? `<div class="cc-sec">${c.section_path.map(esc).join(' › ')}</div>` : ''}
                <div class="cc-text">${esc(c.text)}</div>`;
            });
            overlay.append(box);
          });
        });
      };
      if (this.chunks) draw(this.chunks);
      else api.pageChunks(this.docId, n).then((r) => { if (this.page === n) { this.chunks = r.items; draw(r.items); } }).catch((e) => toast(e.message, 'err'));
    }

    const info = el('div', { class: 'page-caption' });
    if (d) {
      const bits = [`Page ${n}`, `${d.char_count.toLocaleString()} chars`];
      if (d.image_ids?.length) bits.push(`${d.image_ids.length} image${d.image_ids.length > 1 ? 's' : ''}`);
      if (d.ocr) bits.push(`OCR: ${d.ocr}${d.extraction?.ocr_confidence ? ` ${d.extraction.ocr_confidence}%` : ''}`);
      if (d.extraction?.engine) bits.push(`extracted with ${d.extraction.engine === 'docling' ? 'Docling' : 'PyMuPDF'}`);
      if (hl.length) bits.push(`${hl.length} matched chunk${hl.length > 1 ? 's' : ''}`);
      info.textContent = bits.join(' · ');
      if (hl.length && this.question) {
        info.append(el('a', { class: 'anno-dl', href: api.annotatedUrl(this.docId, n, this.question, [...new Set(hl.map((x) => x.chunk_id).filter(Boolean))]), target: '_blank', rel: 'noopener', text: 'Open annotated image' }));
      }
    }
    this.body.replaceChildren(stage, info, card);
    if (hl.length) setTimeout(() => overlay.querySelector('.hl')?.scrollIntoView({ block: 'center', behavior: 'smooth' }), 350);
  }

  renderText() {
    const d = this.detail;
    if (!d) { this.body.innerHTML = '<div class="skeleton text-skel"></div>'.repeat(6); return; }
    const wrap = el('div', { class: 'text-view' });
    const bar = el('div', { class: 'text-bar' },
      el('span', { class: 'muted', text: `${d.char_count.toLocaleString()} characters extracted` }),
      el('button', { class: 'btn ghost sm', html: `${icon('copy', 14)} Copy`, onclick: () => copyText(d.text).then(() => toast('Page text copied', 'ok')) }));
    const blocks = el('div', { class: 'blocks' });
    const list = (d.blocks && d.blocks.length) ? d.blocks : [{ type: 'text', text: d.text || '' }];
    list.forEach((b, i) => {
      const node = el('div', { class: `block ${b.type}`, style: { animationDelay: `${Math.min(i, 20) * 25}ms` } });
      if (b.type === 'table') node.innerHTML = `<span class="block-tag">table</span><pre>${esc(b.text)}</pre>`;
      else node.textContent = b.text;
      blocks.append(node);
    });
    if (!d.text) blocks.innerHTML = `<div class="empty small">${icon('text', 28)}<p>No extractable text on this page.</p></div>`;
    wrap.append(bar, blocks);
    this.body.replaceChildren(wrap);
  }

  renderImages() {
    const d = this.detail;
    if (!d) { this.body.innerHTML = '<div class="img-grid">' + '<div class="skeleton thumb-skel"></div>'.repeat(4) + '</div>'; return; }
    if (!d.images?.length) {
      this.body.innerHTML = `<div class="empty small">${icon('image', 30)}<p>No embedded images on page ${this.page}.</p><p class="muted">Ask about the page anyway — the vision model can read the full page render.</p></div>`;
      return;
    }
    const grid = el('div', { class: 'img-grid' });
    d.images.forEach((im, i) => {
      const b = el('button', { class: 'thumb', style: { animationDelay: `${i * 50}ms` }, title: `${im.width}×${im.height}` },
        el('img', { src: api.imageUrl(im.id), loading: 'lazy', alt: `Image ${i + 1}` }),
        el('span', { class: 'thumb-label', text: `#${i + 1} · ${im.width}×${im.height}` }));
      b.onclick = () => modal({ title: `Page ${this.page} — image ${i + 1}`, wide: true, actions: [],
        content: el('div', { class: 'lightbox' }, el('img', { src: api.imageUrl(im.id), alt: '' })) });
      grid.append(b);
    });
    this.body.replaceChildren(grid);
  }

  renderInfo() {
    const d = this.doc;
    const p = d.profile || {};
    const wrap = el('div', { class: 'info-view' });
    const stats = [['Pages', d.page_count], ['Chunks', d.chunk_count], ['Images', d.image_count], ['OCR pages', d.ocr_pages || 0]];
    wrap.innerHTML = `
      ${p.title ? `<h3 class="info-title">${esc(p.title)}</h3>` : ''}
      <div class="stat-row">${stats.map(([k, v]) => `<div class="stat"><b>${v ?? '–'}</b><span>${k}</span></div>`).join('')}</div>
      ${p.summary ? `<p class="info-summary">${esc(p.summary)}</p>` : ''}
      <div class="kv">
        ${p.doc_type ? `<div><span>Type</span><b>${esc(p.doc_type)}</b></div>` : ''}
        ${p.language ? `<div><span>Language</span><b>${esc(p.language)}</b></div>` : ''}
        ${d.metadata?.author ? `<div><span>Author</span><b>${esc(d.metadata.author)}</b></div>` : ''}
      </div>
      ${p.topics?.length ? `<div class="topic-row">${p.topics.map((t) => `<span class="chip tiny">${esc(t)}</span>`).join('')}</div>` : ''}
      ${d.toc?.length ? `<h4>Contents</h4><div class="toc">${d.toc.slice(0, 200).map((t) => `<button class="toc-item" data-goto="${t.page}" style="--lvl:${t.level - 1}"><span>${esc(t.title)}</span><em>${t.page}</em></button>`).join('')}</div>` : ''}`;
    this.body.replaceChildren(wrap);
  }

  onClick(e) {
    const t = e.target.closest('[data-act], [data-vtab], [data-goto]');
    if (!t) return;
    if (t.dataset.vtab) return this.setTab(t.dataset.vtab);
    if (t.dataset.goto) { this.tab = 'page'; return this.go(+t.dataset.goto, true); }
    const a = t.dataset.act;
    if (a === 'close') this.close();
    else if (a === 'prev') this.go(this.page - 1);
    else if (a === 'next') this.go(this.page + 1);
  }
}

export function moveInk(tabs) {
  const ink = tabs?.querySelector('.tab-ink');
  const active = tabs?.querySelector('.active');
  if (!ink || !active) return;
  ink.style.width = `${active.offsetWidth}px`;
  ink.style.transform = `translateX(${active.offsetLeft}px)`;
}
