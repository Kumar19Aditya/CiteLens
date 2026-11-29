// Command palette (Ctrl+K): jump to anything, run actions, or ask a question straight away.
import { el, esc, icon } from './ui.js';

/** Subsequence match; higher is better, -1 is no match. */
function score(q, text) {
  const t = text.toLowerCase();
  const at = t.indexOf(q);
  if (at >= 0) return 1000 - at - t.length * 0.1;
  let i = 0;
  let gaps = 0;
  for (let j = 0; j < t.length && i < q.length; j++) { if (t[j] === q[i]) i++; else if (i) gaps++; }
  return i === q.length ? 300 - gaps : -1;
}

export class Palette {
  /** source(): [{group, label, hint, icon, run}], onAsk(question) */
  constructor({ source, onAsk }) {
    this.source = source;
    this.onAsk = onAsk;
    this.root = el('div', { class: 'pal-backdrop hidden' });
    this.root.innerHTML = `<div class="pal" role="dialog" aria-modal="true" aria-label="Quick search">
      <div class="pal-top">${icon('search', 18)}<input placeholder="Search, run a command, or ask a question…" role="combobox" aria-expanded="true" aria-controls="palList"><kbd>Esc</kbd></div>
      <div class="pal-list" id="palList" role="listbox"></div></div>`;
    document.body.append(this.root);
    this.input = this.root.querySelector('input');
    this.list = this.root.querySelector('.pal-list');
    this.input.addEventListener('input', () => this.render());
    this.root.addEventListener('mousedown', (e) => { if (e.target === this.root) this.close(); });
    this.list.addEventListener('mousemove', (e) => { const n = e.target.closest('[data-i]'); if (n && +n.dataset.i !== this.sel) this.select(+n.dataset.i, false); });
    this.list.addEventListener('click', (e) => { const n = e.target.closest('[data-i]'); if (n) this.run(+n.dataset.i); });
    this.root.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); this.close(); } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        this.select((this.sel + (e.key === 'ArrowDown' ? 1 : -1) + this.items.length) % Math.max(1, this.items.length));
      } else if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); this.run(this.sel); } else if (e.key === 'Tab') e.preventDefault();
    });
  }

  get isOpen() { return !this.root.classList.contains('hidden'); }

  toggle() { if (this.isOpen) this.close(); else this.open(); }

  open() {
    if (document.querySelector('.modal-backdrop:not(.closing), .up-backdrop:not(.hidden)')) return;
    this.back = document.activeElement;
    this.all = this.source();
    this.input.value = '';
    this.root.classList.remove('hidden');
    this.render();
    this.input.focus();
  }

  close() {
    this.root.classList.add('hidden');
    this.back?.focus?.({ preventScroll: true });
  }

  render() {
    const q = this.input.value.trim().toLowerCase();
    const perGroup = {};
    let items = this.all;
    if (q) items = items.map((it) => ({ it, s: score(q, it.label) })).filter((x) => x.s >= 0).sort((a, b) => b.s - a.s).slice(0, 14).map((x) => x.it);
    else items = items.filter((it) => (perGroup[it.group] = (perGroup[it.group] || 0) + 1) <= 5);
    if (q.length > 2) items = [...items, { group: 'Ask', label: `Ask: ${this.input.value.trim()}`, hint: 'New session on your global documents', icon: 'sparkle', run: () => this.onAsk(this.input.value.trim()) }];
    this.items = items;
    let group = null;
    this.list.innerHTML = items.length ? items.map((it, i) => {
      const head = !q && it.group !== group ? `<div class="pal-group">${esc(it.group)}</div>` : '';
      group = it.group;
      return `${head}<div class="pal-item" role="option" id="pal-${i}" data-i="${i}"><span class="pal-ic">${icon(it.icon, 16)}</span><b>${esc(it.label)}</b><em>${esc(it.hint || it.group)}</em></div>`;
    }).join('') : '<div class="pal-none">Nothing found. Type a little more to ask it as a question.</div>';
    this.select(0);
  }

  select(i, scroll = true) {
    this.sel = i;
    this.list.querySelectorAll('[data-i]').forEach((n) => {
      const on = +n.dataset.i === i;
      n.classList.toggle('sel', on);
      n.setAttribute('aria-selected', on);
      if (on && scroll) n.scrollIntoView({ block: 'nearest' });
    });
    this.input.setAttribute('aria-activedescendant', `pal-${i}`);
  }

  run(i) {
    const it = this.items[i];
    if (!it) return;
    this.close();
    it.run();
  }
}
