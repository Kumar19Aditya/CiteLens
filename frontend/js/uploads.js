// Upload manager: a centred progress dialog with "Run in background" and "Cancel upload",
// plus a small pill that stays visible while uploads continue in the background.
import { api } from './api.js';
import { clock, docLength, el, fmtBytes, icon, toast } from './ui.js';

// share of the overall bar each phase takes, so the bar only ever moves forward
const STAGES = { queued: [30, 30], reading: [30, 32], transcribing: [32, 70], waiting: [32, 70], converting: [70, 73], extracting: [30, 42], docling: [42, 70], ocr: [70, 74], chunking: [74, 75], embedding: [75, 96], profiling: [96, 98], done: [100, 100] };
const STAGE_TEXT = {
  queued: 'Waiting to be processed', extracting: 'Rendering pages', docling: 'Reading text and tables with Docling', ocr: 'Reading scanned pages',
  reading: 'Reading the recording', transcribing: 'Writing down what is said', waiting: 'Waiting for the transcription limit to reset', converting: 'Preparing it for playback',
  chunking: 'Splitting into chunks', embedding: 'Building the search index', profiling: 'Summarising the document',
};
const ACTIVE = ['uploading', 'processing'];

export class UploadManager {
  constructor({ onChange, onUploaded }) {
    this.onChange = onChange;
    this.onUploaded = onUploaded;
    this.items = [];
    this.seq = 0;
    this.visible = false;
    this.build();
    window.addEventListener('beforeunload', (e) => {
      if (this.items.some((i) => i.phase === 'uploading')) e.preventDefault();
    });
  }

  get active() { return this.items.filter((i) => ACTIVE.includes(i.phase)); }
  get processing() { return this.items.some((i) => i.phase === 'processing'); }

  build() {
    this.root = el('div', { class: 'up-backdrop hidden' });
    this.root.innerHTML = `
      <div class="up-dialog" role="dialog" aria-modal="true" aria-label="Upload progress">
        <div class="up-top">
          <div class="up-ring"><svg viewBox="0 0 80 80"><circle cx="40" cy="40" r="34"/><circle class="val" cx="40" cy="40" r="34"/></svg><b></b></div>
          <div><h3></h3><p class="muted"></p></div>
        </div>
        <div class="up-total"><span></span></div>
        <div class="up-list"></div>
        <div class="up-foot"></div>
      </div>`;
    this.q = (s) => this.root.querySelector(s);
    this.cancelBtn = el('button', { class: 'btn ghost up-cancel', html: `${icon('x', 15)}<span>Cancel upload</span>`, onclick: () => this.cancelAll() });
    this.bgBtn = el('button', { class: 'btn primary', html: `${icon('chevD', 15)}<span>Run in background</span>`, onclick: () => this.hide() });
    this.closeBtn = el('button', { class: 'btn primary', text: 'Done', onclick: () => this.finish() });
    this.q('.up-foot').append(this.cancelBtn, this.bgBtn, this.closeBtn);
    this.pill = el('button', { class: 'up-pill hidden', title: 'Show upload progress', onclick: () => this.show() });
    this.pill.innerHTML = '<span class="up-pill-ic"></span><span class="up-pill-text"><b></b><i><em></em></i></span>';
    document.body.append(this.root, this.pill);
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && this.visible) (this.active.length ? this.hide() : this.finish()); });
  }

  start(files, { projectId = null, destLabel = 'Global library', sessionId = null } = {}) {
    if (!this.active.length) this.clear(); // a new batch replaces a finished one
    for (const file of files) {
      const item = { id: ++this.seq, file, projectId, destLabel, sessionId, phase: 'uploading', pct: 0, overall: 0, docId: null, seen: false };
      this.items.push(item);
      this.q('.up-list').append(this.row(item));
      this.send(item);
    }
    this.show();
  }

  row(item) {
    const r = el('div', { class: 'up-row' });
    r.innerHTML = `<div class="up-file">${icon('file', 17)}</div><div class="up-main"><div class="up-line"><b></b><em></em></div><div class="up-bar"><span></span></div><small></small></div>`;
    r.querySelector('b').textContent = item.file.name;
    item.x = el('button', { class: 'icon-btn sm', title: 'Cancel this file', html: icon('x', 14), onclick: () => this.cancel(item) });
    r.append(item.x);
    item.node = r;
    return r;
  }

  async send(item) {
    const job = api.upload(item.file, { projectId: item.projectId, onProgress: (p) => { item.pct = p; this.paint(); } });
    item.abort = job.abort;
    try {
      const doc = await job.promise;
      item.docId = doc.id;
      item.duplicate = !!doc.duplicate;
      if (item.phase === 'cancelled') { // cancelled while the server was saving the file
        if (!item.duplicate) await api.deleteDoc(doc.id).catch(() => {});
        return this.onChange();
      }
      item.phase = doc.status === 'ready' ? 'ready' : 'processing';
      this.applyDoc(item, doc);
      await this.onUploaded(item);
    } catch (e) {
      if (item.phase === 'cancelled') return;
      item.phase = 'failed';
      item.error = e.message;
    }
    this.paint();
    this.onChange();
  }

  /** Feed fresh document states from the server. */
  sync(docMap) {
    for (const it of this.items) {
      if (it.phase !== 'processing') continue;
      const d = docMap.get(it.docId);
      if (d) { it.seen = true; this.applyDoc(it, d); } else if (it.seen) it.phase = 'cancelled';
    }
    this.paint();
  }

  applyDoc(it, d) {
    it.doc = d;
    if (d.status === 'ready') it.phase = 'ready';
    else if (d.status === 'failed') { it.phase = 'failed'; it.error = d.error || 'Processing failed'; }
  }

  async cancel(item) {
    if (!ACTIVE.includes(item.phase)) return;
    const wasUploading = item.phase === 'uploading';
    item.phase = 'cancelled';
    this.paint();
    if (wasUploading) { if (item.pct < 1) item.abort(); return; } // fully sent: send() discards it on reply
    if (item.duplicate) return; // the file was already in the library, so leave it there
    try {
      await api.cancelDoc(item.docId);
    } catch (e) {
      toast(`${item.file.name}: ${e.message}`, 'warn');
      item.phase = 'processing';
      item.seen = false;
    }
    this.paint();
    this.onChange();
  }

  async cancelAll() {
    const n = this.active.length;
    await Promise.all(this.active.map((i) => this.cancel(i)));
    if (!this.active.length) { toast(n > 1 ? `${n} uploads cancelled` : 'Upload cancelled', 'info'); this.finish(); }
  }

  overall(it) {
    let v = it.overall;
    if (it.phase === 'uploading') v = it.pct * 30;
    else if (it.phase === 'processing') {
      const p = it.doc?.progress || {};
      const [a, b] = STAGES[p.stage] || STAGES.queued;
      v = a + (b - a) * ((p.percent || 0) / 100);
    } else if (it.phase === 'ready') v = 100;
    it.overall = it.phase === 'cancelled' ? it.overall : Math.max(it.overall, v);
    return it.overall;
  }

  describe(it) {
    if (it.phase === 'uploading') return it.pct < 1 ? `Uploading ${fmtBytes(it.file.size * it.pct)} of ${fmtBytes(it.file.size)}` : 'Saving file…';
    if (it.phase === 'ready') return it.duplicate ? 'Already in your library, reusing it' : `Ready · ${docLength(it.doc || {})}`;
    if (it.phase === 'failed') return it.error;
    if (it.phase === 'cancelled') return 'Cancelled';
    const p = it.doc?.progress || {};
    return `${STAGE_TEXT[p.stage] || 'Processing'}${['transcribing', 'waiting'].includes(p.stage) ? ` (${clock(p.done)} of ${clock(p.total)})` : p.total > 1 ? ` (${p.done} of ${p.total})` : ''}`;
  }

  // Updates existing nodes only, never rebuilds them, so nothing flickers.
  paint() {
    if (!this.items.length) return;
    const counted = this.items.filter((i) => !['cancelled', 'failed'].includes(i.phase));
    const total = counted.length ? counted.reduce((s, i) => s + this.overall(i), 0) / counted.length : 0;
    const active = this.active;
    const failed = this.items.filter((i) => i.phase === 'failed').length;
    const ready = this.items.filter((i) => i.phase === 'ready').length;
    for (const it of this.items) {
      const n = it.node;
      n.className = `up-row ${it.phase}`;
      n.querySelector('em').textContent = it.phase === 'cancelled' ? '' : it.phase === 'failed' ? 'Failed' : `${Math.round(this.overall(it))}%`;
      n.querySelector('.up-bar span').style.width = `${it.overall}%`;
      const label = this.describe(it);
      n.querySelector('small').textContent = label;
      n.querySelector('small').title = label;
      it.x.style.visibility = ACTIVE.includes(it.phase) && this.items.length > 1 ? 'visible' : 'hidden';
    }
    const pct = Math.round(total);
    const single = this.items.length === 1;
    const title = active.length
      ? (active.some((i) => i.phase === 'uploading') ? 'Uploading' : 'Processing') + (single ? ' document' : ` ${active.length} document${active.length > 1 ? 's' : ''}`)
      : failed ? (ready ? 'Finished with problems' : 'Upload failed') : ready ? 'All done' : 'Cancelled';
    this.q('h3').textContent = title;
    this.q('.up-top p').textContent = `Saving to ${[...new Set(this.items.map((i) => i.destLabel))].join(', ')}`;
    this.q('.up-ring b').textContent = `${pct}%`;
    this.q('.up-ring .val').style.strokeDashoffset = `${213.6 * (1 - total / 100)}`;
    this.q('.up-total span').style.width = `${total}%`;
    this.root.classList.toggle('done', !active.length);
    this.cancelBtn.classList.toggle('hidden', !active.length);
    this.bgBtn.classList.toggle('hidden', !active.length);
    this.closeBtn.classList.toggle('hidden', !!active.length);
    this.pill.querySelector('b').textContent = active.length ? `${title} · ${pct}%` : title;
    this.pill.querySelector('em').style.width = `${total}%`;
    this.pill.classList.toggle('done', !active.length);
    if (!this.visible && !active.length && !this.hideTimer) this.hideTimer = setTimeout(() => this.finish(), failed ? 15000 : 4000);
  }

  show() {
    clearTimeout(this.hideTimer);
    this.hideTimer = null;
    this.visible = true;
    this.root.classList.remove('hidden');
    this.pill.classList.add('hidden');
    this.paint();
    (this.active.length ? this.bgBtn : this.closeBtn).focus({ preventScroll: true });
  }

  hide() {
    this.visible = false;
    this.root.classList.add('hidden');
    this.pill.classList.remove('hidden');
    this.paint();
  }

  finish() {
    this.visible = false;
    this.root.classList.add('hidden');
    this.pill.classList.add('hidden');
    if (!this.active.length) this.clear();
  }

  clear() {
    clearTimeout(this.hideTimer);
    this.hideTimer = null;
    this.items = [];
    this.q('.up-list').replaceChildren();
  }
}
