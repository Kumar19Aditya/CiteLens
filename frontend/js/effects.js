// Pointer-driven interactions: card spotlight and tilt, page scrubbing on document cards,
// and citation previews. Everything is delegated, so it works for cards added later.
import { api } from './api.js';
import { clock, el, esc, icon } from './ui.js';

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const CARDS = '.dcard, .pcard, .scard, .tile, .sugg';

export function initCardEffects(root) {
  let queued = null;
  root.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch') return;
    const first = !queued;
    queued = e;
    if (first) requestAnimationFrame(() => { const ev = queued; queued = null; apply(ev); });
  });
  function apply(e) {
    const card = e.target.closest?.(CARDS);
    if (!card) return;
    const r = card.getBoundingClientRect();
    card.style.setProperty('--mx', `${e.clientX - r.left}px`);
    card.style.setProperty('--my', `${e.clientY - r.top}px`);
    if (card.matches('.pcard') && !calm.matches) {
      card.style.setProperty('--ry', `${((e.clientX - r.left) / r.width - 0.5) * 9}deg`);
      card.style.setProperty('--rx', `${(0.5 - (e.clientY - r.top) / r.height) * 9}deg`);
    }
  }
  root.addEventListener('pointerout', (e) => {
    const card = e.target.closest?.('.pcard');
    if (card && !card.contains(e.relatedTarget)) { card.style.setProperty('--rx', '0deg'); card.style.setProperty('--ry', '0deg'); }
  });
}

/** Move the pointer across a card's preview to flip through the document's pages. */
export function initScrub(root, docOf) {
  let cur = null;
  const stop = () => {
    if (!cur) return;
    clearTimeout(cur.timer);
    cur.thumb.classList.remove('scrub');
    const img = cur.thumb.querySelector('img');
    if (img) img.src = api.pageImageUrl(cur.doc.id, 1);
    cur = null;
  };
  root.addEventListener('pointermove', (e) => {
    const thumb = e.pointerType === 'touch' ? null : e.target.closest?.('.dcard.ready .dcard-thumb');
    if (!thumb || (cur && cur.thumb !== thumb)) stop();
    if (!thumb) return;
    if (!cur) {
      const doc = docOf(thumb.closest('[data-doc]').dataset.doc);
      if (!doc || doc.page_count < 2 || !thumb.querySelector('img')) return;
      let bar = thumb.querySelector('.scrub-bar');
      if (!bar) { bar = el('div', { class: 'scrub-bar', html: '<span></span><b></b>' }); thumb.append(bar); }
      cur = { thumb, doc, page: 0, bar };
      thumb.classList.add('scrub');
    }
    const me = cur;
    const r = thumb.getBoundingClientRect();
    const frac = Math.min(0.999, Math.max(0, (e.clientX - r.left) / r.width));
    const page = 1 + Math.floor(frac * me.doc.page_count);
    if (page === me.page) return;
    me.page = page;
    me.bar.querySelector('span').style.width = `${(page / me.doc.page_count) * 100}%`;
    me.bar.querySelector('b').textContent = `${page} / ${me.doc.page_count}`;
    clearTimeout(me.timer);
    // wait for a tiny pause, then swap only once the page has loaded
    me.timer = setTimeout(() => {
      const pre = new Image();
      pre.onload = () => { const img = thumb.querySelector('img'); if (cur === me && me.page === page && img) img.src = pre.src; };
      pre.src = api.pageImageUrl(me.doc.id, page);
    }, 70);
  });
  root.addEventListener('pointerleave', stop);
  /** Page currently shown on that card, so a click opens the page being looked at. */
  return (docId) => (cur && cur.doc.id === docId && cur.page) || 1;
}

/** Hover or focus a citation to see the passage it points to. */
export function initCitationPreview(root) {
  const pop = el('div', { class: 'cite-pop', role: 'tooltip' });
  document.body.append(pop);
  const sizes = new Map();
  let timer = null;
  let active = null;
  const hide = () => { clearTimeout(timer); active = null; pop.classList.remove('show'); };

  async function show(node) {
    const c = node.closest('.msg')?._result?.citations.find((x) => x.label === node.dataset.cite);
    if (!c?.doc_id) return;
    if (Number.isFinite(c.time)) { // a recording: show what is said there
      pop.innerHTML = `<div class="cite-cap"><b>${icon('play', 11)} ${clock(c.time)} · ${esc(c.filename || '')}</b></div><div class="cite-said">${esc(c.snippet || '')}</div>`;
      place(node, 340, 90);
      return;
    }
    const boxes = (c.bboxes || []).filter((b) => b?.bbox);
    const page = boxes[0]?.page || c.pages?.[0];
    if (!page) return;
    const key = `${c.doc_id}:${page}`;
    if (!sizes.has(key)) sizes.set(key, api.getPage(c.doc_id, page).catch(() => { sizes.delete(key); return null; }));
    const p = await sizes.get(key);
    if (active !== node || !node.isConnected || !p?.width) return;
    const W = 340;
    const H = 190;
    const k = W / p.width;
    const here = boxes.filter((b) => b.page === page);
    const whole = !here.length || here[0].bbox[3] - here[0].bbox[1] > p.height * 0.9; // page-level citation
    const mid = whole ? 0 : ((here[0].bbox[1] + here[0].bbox[3]) / 2) * k;
    const top = Math.max(0, Math.min(Math.max(0, p.height * k - H), mid - H / 2));
    pop.innerHTML = `<div class="cite-win"><div class="cite-page" style="height:${p.height * k}px;transform:translateY(${-top}px)"><img alt="" src="${api.pageImageUrl(c.doc_id, page)}">
      ${whole ? '' : here.map((b) => `<i style="left:${b.bbox[0] * k - 2}px;top:${b.bbox[1] * k - 1}px;width:${(b.bbox[2] - b.bbox[0]) * k + 4}px;height:${(b.bbox[3] - b.bbox[1]) * k + 2}px">${Number.isFinite(b.confidence) ? `<span>${b.confidence}%</span>` : ''}</i>`).join('')}</div></div>
      <div class="cite-cap"><b>${esc(c.filename || '')}</b><span>Page ${page}${Number.isFinite(c.confidence) ? ` · <strong>${c.confidence}% match</strong>` : ''}</span></div>`;
    place(node, W, H);
  }
  function place(node, W, H) {
    const r = node.getBoundingClientRect();
    const above = r.top > H + 80;
    pop.style.left = `${Math.max(10, Math.min(innerWidth - W - 12, r.left + r.width / 2 - W / 2))}px`;
    pop.style.top = above ? 'auto' : `${r.bottom + 10}px`;
    pop.style.bottom = above ? `${innerHeight - r.top + 10}px` : 'auto';
    pop.classList.add('show');
  }
  const enter = (e) => {
    const node = e.target.closest?.('[data-cite]');
    if (!node || node === active) return;
    hide();
    active = node;
    timer = setTimeout(() => show(node), 160);
  };
  root.addEventListener('mouseover', enter);
  root.addEventListener('focusin', (e) => { if (e.target.matches?.('[data-cite]:focus-visible')) enter(e); });
  root.addEventListener('mouseout', (e) => { if (active && !active.contains(e.relatedTarget)) hide(); });
  root.addEventListener('focusout', hide);
  root.addEventListener('click', hide);
  window.addEventListener('scroll', hide, true);
}
