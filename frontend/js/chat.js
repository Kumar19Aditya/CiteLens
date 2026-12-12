// Chat thread: history rendering, streaming agent timeline, answers with citations,
// interactive proofreading results.
import { api } from './api.js';
import { md } from './markdown.js';
import { clock, copyText, el, esc, icon, isRecording, timeAgo, toast } from './ui.js';

export const INTENTS = {
  page_content: { label: 'Page lookup', icon: 'file', color: '#60a5fa' },
  contextual: { label: 'Document search', icon: 'search', color: '#a78bfa' },
  summary: { label: 'Summary', icon: 'layers', color: '#34d399' },
  translation: { label: 'Translation', icon: 'globe', color: '#22d3ee' },
  chat_history: { label: 'Chat memory', icon: 'history', color: '#f472b6' },
  image_qa: { label: 'Vision', icon: 'image', color: '#fb923c' },
  fact_check: { label: 'Fact check', icon: 'shield', color: '#facc15' }, // only in older sessions
  proofread: { label: 'Proofread', icon: 'type', color: '#4ade80' },
  clarify: { label: 'Which one?', icon: 'help', color: '#fbbf24' },
  smalltalk: { label: 'Assistant', icon: 'msg', color: '#94a3b8' },
  out_of_context: { label: 'Out of scope', icon: 'ban', color: '#f87171' },
};

function stepText(name, d) {
  switch (d.step || name) {
    case 'routing': return ['Understanding your question', 'Router agent picks the right specialist'];
    case 'retrieving': return ['Searching the document', (d.queries || []).slice(0, 3).map((q) => `“${q}”`).join(' · ')];
    case 'retrieved': return [`Found ${d.hits} relevant passages`, `best match ${(d.best_score * 100).toFixed(0)}%`];
    case 'answering': return ['Writing a grounded answer', d.sources ? `${d.sources} sources in context` : 'from the page text'];
    case 'verifying': return ['Verifying every claim', 'checking the answer against the sources'];
    case 'locating': return ['Finding the exact moment', 'checking which words in the recording back the answer'];
    case 'correcting': return ['Removing unsupported claims', `${(d.unsupported || []).length} claim(s) flagged`];
    case 'loaded_pages': return ['Loaded pages from the database', `pages ${(d.pages || []).join(', ')}`];
    case 'map': return [`Reading ${d.doc}`, `${d.batches} sections processed in parallel`];
    case 'reduce': return ['Merging section summaries', d.doc];
    case 'final': return ['Composing the final summary', ''];
    case 'translating': return [`Translating ${d.doc}`, `${d.blocks || 1} call(s) in parallel, each shown when it finishes`];
    case 'vision': return ['Looking at the images', `${d.images} image(s) sent to the vision model`];
    case 'proofreading': return [`Proofreading ${d.doc}`, `${d.batches} part(s) in parallel`];
    default: return [String(d.step || name).replace(/_/g, ' '), ''];
  }
}

function normalize(m) {
  // history message or live result → common shape
  if (m.answer !== undefined) {
    return { id: m.message_id, answer: m.answer, intent: m.intent, citations: m.citations || [], grounded: m.grounded,
      warnings: m.warnings || [], models: m.models || [], elapsed: m.elapsed_s, route: m.route, data: m.data || {},
      stored: m.response_stored, live: true };
  }
  const meta = m.meta || {};
  return { id: m.id, answer: m.content, intent: m.intent, citations: m.citations || [], grounded: meta.grounded,
    warnings: meta.warnings || [], models: meta.models || [], elapsed: meta.elapsed_s, route: meta.route, data: { clarify: meta.clarify },
    stored: m.response_stored !== false, created: m.created_at, replyTo: m.reply_to };
}

/** Times in an answer about one recording ("at 4:14") become buttons that play from there. */
function linkTimes(root, citations) {
  const docs = [...new Set(citations.filter((c) => Number.isFinite(c.time)).map((c) => c.doc_id))];
  if (docs.length !== 1 || citations.some((c) => c.doc_id !== docs[0])) return;
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walk.nextNode()) if (!walk.currentNode.parentElement.closest('button, a, code')) nodes.push(walk.currentNode);
  for (const n of nodes) {
    const parts = n.data.split(/(?<![\d:])((?:\d{1,2}:)?\d{1,3}:[0-5]\d)(?![\d:])/);
    if (parts.length < 3) continue;
    n.replaceWith(...parts.map((t, i) => (i % 2 ? el('button', { class: 'time-link', title: `Play from ${t}`, dataset: { time: t.split(':').reduce((a, x) => a * 60 + +x, 0), doc: docs[0] }, text: t }) : t)));
  }
}

export class Chat {
  constructor({ container, scroller, viewer, getSession, getDocs, onAsk, onSent }) {
    Object.assign(this, { container, scroller, viewer, getSession, getDocs, onAsk, onSent });
    this.busy = false;
    this.messages = [];
    container.addEventListener('click', (e) => this.onClick(e));
  }

  async load(sessionId) {
    this.sessionId = sessionId;
    this.container.innerHTML = '<div class="thread-skel">' + '<div class="skeleton bubble-skel"></div>'.repeat(3) + '</div>';
    try {
      const r = await api.messages(sessionId);
      if (this.sessionId !== sessionId) return;
      this.messages = r.items;
      this.render();
    } catch (e) {
      this.container.innerHTML = `<div class="empty">${icon('alert', 32)}<p>${esc(e.message)}</p></div>`;
    }
  }

  /** True when the thread shows no messages (the empty-state view may be re-rendered). */
  isEmpty() { return !this.container.querySelector('.msg'); }

  render() {
    this.container.replaceChildren();
    if (!this.messages.length) return this.renderEmpty();
    const byId = new Map(this.messages.map((m) => [m.id, m]));
    for (const m of this.messages) {
      if (m.role === 'user') this.container.append(this.userNode(m.content, m.created_at, false));
      else {
        const q = byId.get(m.reply_to)?.content;
        this.container.append(this.answerNode(normalize(m), { question: q, animate: false }));
      }
    }
    this.scrollBottom(false);
  }

  renderEmpty() {
    const docs = this.getDocs();
    const ready = docs.filter((d) => d.status === 'ready');
    const first = ready[0];
    const sugg = [];
    if (first) {
      const rec = isRecording(first);
      sugg.push(['layers', rec ? `Summarize this ${first.kind}` : 'Summarize the whole document', 'Parallel map-reduce over every page']);
      if (rec) sugg.push(['play', 'What is said at 1:00?', 'Jumps to that moment and plays it'], ['search', 'What are the main points, and when are they mentioned?', 'Answers with times you can play']);
      else sugg.push(['file', 'What is on page 1?', 'Straight from the page text, no search']);
      if (!rec) sugg.push(['search', 'What are the key figures and dates mentioned?', 'Hybrid search with cited sources']);
      if (!rec) sugg.push(['image', 'Describe the images on page 1', 'Vision model reads the page']);
      if (!rec) sugg.push(['globe', 'Translate page 1 into Hindi', 'Faithful page-wise translation']);
      if (!rec) sugg.push(['type', 'Check the document for spelling and grammar mistakes', 'Proofreading with locations']);
    }
    const wrap = el('div', { class: 'empty-session' });
    wrap.innerHTML = `
      <div class="orb big"><span></span></div>
      <h2>${first ? 'What would you like to know?' : 'Add a document to get started'}</h2>
      <p class="muted">${first
        ? `Ask anything about ${ready.length > 1 ? `your ${ready.length} documents` : `<b>${esc(first.filename)}</b>`}. Every answer is grounded in the text and cites its sources.`
        : docs.length ? 'Your documents are still processing — you can ask as soon as they are ready.' : 'Upload or attach a PDF, then ask questions about it.'}</p>
      ${first ? '' : `<button class="btn primary" data-act="attach">${icon('clip')} Attach a document</button>`}
      <div class="sugg-grid">${sugg.map(([ic, q, sub], i) => `
        <button class="sugg" data-ask="${esc(q)}" style="animation-delay:${80 + i * 60}ms">
          <span class="sugg-ic">${icon(ic, 18)}</span><span><b>${esc(q)}</b><small>${esc(sub)}</small></span>
        </button>`).join('')}</div>`;
    this.container.append(wrap);
  }

  userNode(text, when, animate = true) {
    const n = el('div', { class: `msg user${animate ? ' enter' : ''}` });
    n.innerHTML = `<div class="bubble"></div>${when ? `<div class="msg-time">${timeAgo(when)}</div>` : ''}`;
    n.querySelector('.bubble').textContent = text;
    return n;
  }

  answerNode(r, { question, animate = true } = {}) {
    const meta = INTENTS[r.intent] || INTENTS.smalltalk;
    const n = el('div', { class: `msg ai${animate ? ' enter' : ''}`, style: { '--ic': meta.color } });
    n._result = r;
    n._question = question;
    const badges = [`<span class="intent-badge">${icon(meta.icon, 13)}${meta.label}</span>`];
    if (r.grounded === true && !['smalltalk', 'out_of_context', 'chat_history'].includes(r.intent)) badges.push(`<span class="badge ok" title="Every claim was checked against the document">${icon('check', 12)}Verified</span>`);
    if (r.grounded === false) badges.push(`<span class="badge warn" title="Some statements could not be verified">${icon('alert', 12)}Partially verified</span>`);
    if (r.route?.pages?.length && r.intent !== 'contextual') badges.push(`<span class="badge">pages ${esc(r.route.pages.slice(0, 6).join(', '))}${r.route.pages.length > 6 ? '…' : ''}</span>`);
    const right = [r.elapsed ? `${r.elapsed}s` : '', r.created ? timeAgo(r.created) : ''].filter(Boolean).join(' · ');

    n.innerHTML = `
      <div class="avatar"><div class="orb"><span></span></div></div>
      <div class="card">
        <div class="card-head">${badges.join('')}<span class="spacer"></span><span class="muted small">${right}</span></div>
        <div class="answer md"></div>
        <div class="extras"></div>
        <div class="sources"></div>
        <div class="card-foot">
          <button class="icon-btn sm" data-act="copy" title="Copy answer">${icon('copy', 14)}</button>
          ${question ? `<button class="icon-btn sm" data-act="retry" title="Ask again">${icon('refresh', 14)}</button>` : ''}
          <button class="icon-btn sm" data-act="trace" title="How this was answered">${icon('zap', 14)}</button>
          <span class="muted small models">${esc((r.models || []).join(', '))}</span>
        </div>
        <div class="trace hidden"></div>
      </div>`;
    const ans = n.querySelector('.answer');
    if (r.answer === null || r.answer === undefined) {
      ans.innerHTML = `<div class="not-stored">${icon('info', 16)}<div><b>${meta.label} not kept in memory</b><span>Long ${meta.label.toLowerCase()} results aren't stored, to keep the session memory small. ${question ? 'Run it again to regenerate (cached parts come back instantly).' : ''}</span></div>${question ? `<button class="btn ghost sm" data-act="retry">${icon('refresh', 14)} Regenerate</button>` : ''}</div>`;
      n.querySelector('[data-act="copy"]').remove();
    } else {
      // the interactive proofread view replaces the markdown table: keep only the headline
      const interactive = r.intent === 'proofread' && r.data?.issues?.length;
      ans.innerHTML = md(interactive || r.data?.clarify ? r.answer.split(/\n\s*\n/)[0] : r.answer);
      linkTimes(ans, r.citations || []);
      if (animate) {
        [...ans.children].forEach((c, i) => { c.classList.add('reveal'); c.style.animationDelay = `${Math.min(i, 24) * 55}ms`; });
      }
    }
    if (r.warnings?.length) {
      n.querySelector('.extras').append(el('div', { class: 'warning', html: `${icon('alert', 15)}<div>${r.warnings.map(esc).join('<br>')}</div>` }));
    }
    if (r.data?.clarify) {
      n.querySelector('.extras').append(el('div', { class: 'choices' }, r.data.clarify.options.map((o) => el('button', { class: 'choice', dataset: { choice: o.question }, text: o.label }))));
    }
    if (r.intent === 'proofread' && r.data?.issues?.length) n.querySelector('.extras').append(this.proofView(r.data.issues));
    this.renderSources(n.querySelector('.sources'), r.citations || []);
    return n;
  }

  renderSources(box, cites) {
    const usable = cites.filter((c) => c.doc_id && c.pages?.length);
    if (!usable.length) { box.remove(); return; }
    box.innerHTML = `<div class="sources-label">${icon('book', 13)} Sources</div>`;
    const row = el('div', { class: 'source-row' });
    usable.slice(0, 24).forEach((c, i) => {
      const timed = Number.isFinite(c.time);
      const pg = timed ? clock(c.time) : c.pages.length > 1 ? `pp. ${c.pages[0]}–${c.pages[c.pages.length - 1]}` : `p. ${c.pages[0]}`;
      const chip = el('button', { class: 'source-chip', dataset: { cite: c.label }, style: { animationDelay: `${300 + i * 40}ms` } });
      const tag = /^(S|E)\d|^p\d|^img\d/.test(c.label || '') ? c.label : String(i + 1);
      chip.classList.toggle('timed', timed);
      if (timed) chip.title = `Play from ${clock(c.time)}`;
      chip.innerHTML = `<b>${timed ? icon('play', 10) : esc(tag)}</b><span>${esc(c.filename || '')}</span><em>${pg}</em>${Number.isFinite(c.confidence) ? `<i class="conf" title="How closely this source matches your question">${c.confidence}%</i>` : ''}`;
      row.append(chip);
    });
    box.append(row);
  }

  proofView(issues) {
    const wrap = el('div', { class: 'proof' });
    wrap.innerHTML = issues.slice(0, 200).map((it, i) => `
      <button class="proof-item" data-proof="${i}" style="animation-delay:${i * 25}ms">
        <span class="p-type ${esc(it.type || '')}">${esc(it.type || 'issue')}</span>
        <span class="p-diff"><del>${esc(it.original)}</del>${icon('chevR', 12)}<ins>${esc(it.suggestion)}</ins></span>
        <em>p.${it.page}</em>
      </button>`).join('');
    wrap._issues = issues;
    return wrap;
  }

  // ── sending ────────────────────────────────────────────────
  async send(body) {
    const session = this.getSession();
    if (!session || this.busy) return;
    this.busy = true;
    this.detached = false;
    this.container.querySelector('.empty-session')?.remove();
    this.container.append(this.userNode(body.question, null));
    const pending = el('div', { class: 'msg ai pending enter' });
    pending.innerHTML = `
      <div class="avatar"><div class="orb spin"><span></span></div></div>
      <div class="card"><div class="card-head"><span class="intent-badge ghost">${icon('sparkle', 13)}Thinking</span></div>
      <ol class="steps"></ol><div class="typing"><i></i><i></i><i></i></div></div>`;
    this.container.append(pending);
    this.scrollBottom();
    const steps = pending.querySelector('.steps');
    let progressEl = null;
    const addStep = (title, sub) => {
      steps.querySelectorAll('li.active').forEach((li) => { li.classList.remove('active'); li.classList.add('done'); });
      const li = el('li', { class: 'active' });
      li.innerHTML = `<span class="dot"></span><div><b></b><small></small></div>`;
      li.querySelector('b').textContent = title;
      li.querySelector('small').textContent = sub || '';
      steps.append(li);
      progressEl = null;
      if (!stream) this.scrollBottom();
      return li;
    };
    this.onAsk?.();
    let result = null;
    let stream = null; // holds blocks shown before the whole answer is finished
    let shown = 0;
    const addPlan = (d) => {
      stream = el('div', { class: 'answer md streaming' });
      for (const b of d.blocks) {
        stream.append(el('div', { class: 'stream-block waiting', dataset: { block: b.id } },
          el('div', { class: 'wait-head' }, el('i'), el('b', { text: b.label }), el('span', { text: 'translating…' })),
          el('div', { class: 'skeleton' })));
      }
      pending.querySelector('.typing').before(stream);
      pending.querySelector('.typing').remove();
    };
    const addPartial = (d) => {
      const block = stream?.querySelector(`[data-block="${d.id}"]`);
      if (!block) return;
      block.classList.remove('waiting');
      block.classList.add('reveal');
      block.innerHTML = md(d.text);
      // bring the first finished result into view, then leave the scroll alone while the user reads
      if (shown++ === 0) requestAnimationFrame(() => block.scrollIntoView({ block: 'start', behavior: 'smooth' }));
    };
    try {
      await api.chatStream(session.id, body, (ev, d) => {
        if (ev === 'step') addStep(...stepText(ev, d));
        else if (ev === 'route') {
          if (d.override) { addStep('Re-routed to document search', d.reason); return; }
          const meta = INTENTS[d.intent] || INTENTS.contextual;
          const badge = pending.querySelector('.intent-badge');
          badge.classList.remove('ghost');
          badge.innerHTML = `${icon(meta.icon, 13)}${meta.label}`;
          pending.style.setProperty('--ic', meta.color);
          const pages = d.pages?.length ? ` · pages ${d.pages.slice(0, 8).join(', ')}` : '';
          addStep(`Routed to ${meta.label} agent`, `${d.routed_by === 'llm' ? 'LLM router' : d.routed_by === 'client' ? 'chosen mode' : 'rule router'}${pages}`);
        } else if (ev === 'progress') {
          const li = steps.querySelector('li.active');
          if (!li) return;
          if (!progressEl) { progressEl = el('div', { class: 'progress' }, el('span')); li.querySelector('div').append(progressEl); }
          progressEl.firstChild.style.width = `${Math.round((d.done / d.total) * 100)}%`;
          li.querySelector('small').textContent = `${d.doc ? `${d.doc} · ` : ''}${d.done} / ${d.total}`;
        } else if (ev === 'plan') addPlan(d);
        else if (ev === 'partial') addPartial(d);
        else if (ev === 'final') result = d;
        else if (ev === 'error') throw new Error(d.detail || 'Server error');
      });
      if (!result) throw new Error('The connection closed before an answer arrived.');
      steps.querySelectorAll('li.active').forEach((li) => { li.classList.remove('active'); li.classList.add('done'); });
      this.detached = !pending.isConnected; // the user opened another session meanwhile
      const node = this.answerNode(normalize(result), { question: body.question, animate: !stream });
      node._body = body;
      if (stream) {
        // swap in the finished card without moving the text the user is reading
        const before = stream.getBoundingClientRect().top;
        pending.replaceWith(node);
        const shift = node.querySelector('.answer').getBoundingClientRect().top - before;
        this.scroller.scrollTo({ top: this.scroller.scrollTop + shift, behavior: 'instant' });
      } else {
        pending.classList.add('resolving');
        await new Promise((r) => setTimeout(r, 180));
        pending.replaceWith(node);
        this.scrollBottom();
      }
      this.onSent?.(result);
      // the answer is in a recording: go to that moment and play it
      const first = (result.answer || '').match(/\[(S\d+)\]/)?.[1];
      const source = result.citations?.find((c) => c.label === first) || (first ? null : result.citations?.[0]);
      if (!this.detached && source?.time_checked && Number.isFinite(source.time)) this.openCitation(source, body.question);
    } catch (e) {
      const err = el('div', { class: 'msg ai error enter' });
      err.innerHTML = `<div class="avatar"><div class="orb err"><span></span></div></div>
        <div class="card"><div class="warning">${icon('alert', 15)}<div><b>Couldn't get an answer.</b><br>${esc(e.message)}</div></div>
        <div class="card-foot"><button class="btn ghost sm" data-act="retry">${icon('refresh', 14)} Try again</button></div></div>`;
      err._question = body.question;
      err._body = body;
      if (stream) { // keep the pages that already arrived
        stream.querySelectorAll('.waiting').forEach((b) => b.remove());
        pending.querySelector('.orb').classList.remove('spin');
        pending.classList.remove('pending');
        pending.after(err);
      } else pending.replaceWith(err);
      this.scrollBottom();
    } finally {
      this.busy = false;
      this.onSent?.(null);
    }
  }

  scrollBottom(smooth = true) {
    requestAnimationFrame(() => this.scroller.scrollTo({ top: this.scroller.scrollHeight, behavior: smooth ? 'smooth' : 'auto' }));
  }

  openCitation(c, question = '') {
    if (!c?.doc_id) return toast('That source is not available', 'warn');
    const boxes = (c.bboxes || []).filter((b) => b && b.bbox);
    this.viewer.open(c.doc_id, boxes[0]?.page || c.pages?.[0] || 1, boxes, 'page', question, c.time);
  }

  onClick(e) {
    const t = e.target;
    const ask = t.closest('[data-ask]');
    if (ask) return this.onSuggestion?.(ask.dataset.ask);
    if (t.closest('[data-act="attach"]')) return this.onAttach?.();
    const msg = t.closest('.msg');
    const r = msg?._result;

    const at = t.closest('.time-link');
    if (at) return this.viewer.open(at.dataset.doc, 1, [], 'page', '', +at.dataset.time);
    const choice = t.closest('[data-choice]');
    if (choice) return this.onChoice?.(choice.dataset.choice);
    const cite = t.closest('[data-cite]');
    if (cite && r) {
      const c = r.citations.find((x) => x.label === cite.dataset.cite);
      return this.openCitation(c, r.route?.standalone_query || msg._question || '');
    }
    const act = t.closest('[data-act]')?.dataset.act;
    if (act === 'copy' && r) return copyText(r.answer || '').then(() => toast('Answer copied', 'ok'));
    if (act === 'retry') {
      const body = msg._body || { question: msg._question };
      if (body.question) return this.onRetry?.(body);
    }
    if (act === 'trace' && r) {
      const tr = msg.querySelector('.trace');
      if (tr.classList.toggle('hidden')) return;
      const route = r.route || {};
      const rows = [
        ['Intent', (INTENTS[r.intent] || {}).label || r.intent],
        ['Routed by', route.routed_by],
        ['Standalone query', route.standalone_query],
        ['Search queries', (route.search_queries || []).join(' · ')],
        ['Pages', (route.pages || []).join(', ')],
        ['Language', route.target_language],
        ['Reason', route.reason],
        ['Models', (r.models || []).join(', ')],
        ['Stored in memory', r.stored === false ? 'no' : 'yes'],
      ].filter(([, v]) => v);
      tr.innerHTML = `<div class="kv">${rows.map(([k, v]) => `<div><span>${k}</span><b>${esc(v)}</b></div>`).join('')}</div>`;
      return;
    }
    const pr = t.closest('[data-proof]');
    if (pr) {
      const it = pr.closest('.proof')._issues[+pr.dataset.proof];
      return this.viewer.open(it.doc_id, it.page, it.bbox ? [{ page: it.page, bbox: it.bbox }] : []);
    }
  }
}
