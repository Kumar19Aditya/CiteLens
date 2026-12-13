// Chat thread: history, live drafts that are confirmed once checked, answers with citations,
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
      corrected: m.corrected, stopped: m.stopped, stored: m.response_stored, live: true };
  }
  const meta = m.meta || {};
  return { id: m.id, answer: m.content, intent: m.intent, citations: m.citations || [], grounded: meta.grounded,
    warnings: meta.warnings || [], models: meta.models || [], elapsed: meta.elapsed_s, route: meta.route, data: { clarify: meta.clarify },
    corrected: meta.corrected, stopped: meta.stopped, stored: m.response_stored !== false, created: m.created_at, replyTo: m.reply_to };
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
        this.container.append(this.answerNode(normalize(m), { question: q }));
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
      if (rec) sugg.push(['play', 'What is said at 1:00?', 'Jumps to that moment and plays it'], ...(first.kind === 'video' ? [['image', 'What is shown on screen at 1:00?', 'Looks at the picture']] : []), ['search', 'What are the main points, and when are they mentioned?', 'Answers with times you can play']);
      else sugg.push(['file', 'What is on page 1?', 'Straight from the page text, no search']);
      if (!rec) sugg.push(['search', 'What are the key figures and dates mentioned?', 'Hybrid search with cited sources']);
      if (!rec) sugg.push(['image', 'Describe the images on page 1', 'Vision model reads the page']);
      if (!rec) sugg.push(['globe', 'Translate page 1 into Hindi', 'Faithful page-wise translation']);
      if (!rec) sugg.push(['type', 'Check the document for spelling and grammar mistakes', 'Proofreading with locations']);
    }
    const wrap = el('div', { class: 'empty-session' });
    wrap.innerHTML = `
      <h2>${first ? 'What would you like to know?' : 'Add a document to get started'}</h2>
      ${first ? '' : `<p class="muted">${docs.length ? 'Your documents are still processing. You can ask as soon as they are ready.' : 'Upload or attach a file, then ask questions about it.'}</p>
        <button class="btn primary" data-act="attach">${icon('clip')} Add a document</button>`}
      <div class="sugg-list">${sugg.slice(0, 4).map(([ic, q]) => `<button class="sugg" data-ask="${esc(q)}">${icon(ic, 16)}<span>${esc(q)}</span></button>`).join('')}</div>`;
    this.container.append(wrap);
  }

  userNode(text, when, animate = true) {
    const n = el('div', { class: `msg user${animate ? ' enter' : ''}` });
    n.innerHTML = `<div class="bubble"></div>${when ? `<div class="msg-time">${timeAgo(when)}</div>` : ''}`;
    n.querySelector('.bubble').textContent = text;
    return n;
  }

  answerNode(r, { question } = {}) {
    const meta = INTENTS[r.intent] || INTENTS.smalltalk;
    const n = el('div', { class: 'msg ai' });
    n._result = r;
    n._question = question;
    const factual = !['smalltalk', 'out_of_context', 'chat_history', 'clarify'].includes(r.intent);
    const status = r.stopped ? ['warn', 'ban', 'Stopped, not checked', 'You stopped this answer before it was checked against the document']
      : !factual ? null : r.grounded === true && r.citations?.length ? ['ok', 'check', 'Verified', 'Every claim was checked against the document']
        : r.grounded === false ? ['warn', 'alert', 'Partly verified', 'Some statements could not be verified'] : null;
    n.innerHTML = `
      <div class="card">
        <div class="answer md"></div>
        <div class="extras"></div>
        <div class="sources"></div>
        <div class="card-foot">
          ${status ? `<span class="status-tag ${status[0]}" title="${status[3]}">${icon(status[1], 13)}${status[2]}</span>` : ''}
          <span class="foot-acts">
            <button class="icon-btn sm" data-act="copy" title="Copy answer">${icon('copy', 15)}</button>
            ${question ? `<button class="icon-btn sm" data-act="retry" title="Ask again">${icon('refresh', 15)}</button>` : ''}
            <button class="icon-btn sm" data-act="trace" title="How this was answered">${icon('info', 15)}</button>
          </span>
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
      ans.innerHTML = md(r.stopped && !r.answer ? '_No text was written yet._' : interactive || r.data?.clarify ? r.answer.split(/\n\s*\n/)[0] : r.answer);
      linkTimes(ans, r.citations || []);
    }
    if (r.corrected) n.querySelector('.extras').append(el('p', { class: 'corrected', html: `${icon('edit', 14)} Corrected while checking: ${r.corrected} statement${r.corrected === 1 ? '' : 's'} your documents don’t support ${r.corrected === 1 ? 'was' : 'were'} removed.` }));
    if (r.warnings?.length) {
      n.querySelector('.extras').append(el('div', { class: 'warning', html: `${icon('alert', 15)}<div>${r.warnings.map(esc).join('<br>')}</div>` }));
    }
    if (r.data?.clarify) {
      n.querySelector('.extras').append(el('div', { class: 'choices' }, r.data.clarify.options.map((o) => el('button', { class: 'choice', dataset: { choice: o.question }, text: o.label }))));
    }
    if (r.intent === 'proofread' && r.data?.issues?.length) n.querySelector('.extras').append(this.proofView(r.data.issues));
    this.renderSources(n.querySelector('.sources'), r.intent === 'proofread' ? [] : r.citations || []); // every issue already links to its place
    return n;
  }

  renderSources(box, cites) {
    const usable = cites.filter((c) => c.doc_id && c.pages?.length);
    if (!usable.length) { box.remove(); return; }
    box.innerHTML = '';
    const row = el('div', { class: 'source-row' });
    const few = 6;
    usable.slice(0, 40).forEach((c, i) => {
      const timed = Number.isFinite(c.time);
      const pg = timed ? clock(c.time) : c.pages.length > 1 ? `pp. ${c.pages[0]}–${c.pages[c.pages.length - 1]}` : `p. ${c.pages[0]}`;
      const chip = el('button', { class: 'source-chip', dataset: { cite: c.label }});
      const tag = /^(S|E)\d|^p\d|^img\d/.test(c.label || '') ? c.label : String(i + 1);
      chip.classList.toggle('timed', timed);
      if (timed) chip.title = `Play from ${clock(c.time)}`;
      chip.innerHTML = `<b>${timed ? icon('play', 10) : esc(tag)}</b><span>${esc(c.filename || '')}</span><em>${pg}</em>${Number.isFinite(c.confidence) ? `<i class="conf" title="How closely this source matches your question">${c.confidence}%</i>` : ''}`;
      if (i >= few) chip.hidden = true;
      row.append(chip);
    });
    if (usable.length > few) row.append(el('button', { class: 'chip add', text: `+${Math.min(usable.length, 40) - few} more`, onclick: (e) => { row.querySelectorAll('[hidden]').forEach((n) => { n.hidden = false; }); e.currentTarget.remove(); } }));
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
    this.busyIn = session.id;
    this.stopping = false;
    this.detached = false;
    this.container.querySelector('.empty-session')?.remove();
    this.container.append(this.userNode(body.question, null));
    const pending = el('div', { class: 'msg ai pending' });
    pending.innerHTML = '<div class="card"><div class="answer md live"></div><div class="working" role="status"><svg viewBox="0 0 32 32" width="20" height="20" aria-hidden="true"><path pathLength="100" d="M10 24l6-15 6 15"/><path pathLength="100" d="M12.5 18.5h7"/></svg><span></span></div></div>';
    this.container.append(pending);
    this.scrollBottom();
    const live = pending.querySelector('.live');
    const say = (text, detail = '') => { pending.querySelector('.working span').textContent = text; pending.querySelector('.working').title = detail; };
    say('Reading your question');
    this.onAsk?.();
    let result = null;
    let blocks = false; // a translation, shown part by part
    const addPlan = (d) => {
      blocks = true;
      live.replaceChildren(...d.blocks.map((b) => el('div', { class: 'stream-block waiting', dataset: { block: b.id } },
        el('div', { class: 'wait-head' }, el('b', { text: b.label })), el('div', { class: 'skeleton' }))));
    };
    const addPartial = (d) => {
      const block = live.querySelector(`[data-block="${d.id}"]`);
      if (!block) return;
      block.classList.remove('waiting');
      block.innerHTML = md(d.text);
    };
    try {
      await api.chatStream(session.id, body, (ev, d) => {
        if (this.stopping && ev !== 'final' && ev !== 'error') return;
        const follow = this.nearBottom();
        if (ev === 'step') {
          const [title, detail] = stepText(ev, d);
          // unchecked text is on screen from here until the check is done, so say so
          say(live.textContent && !blocks ? { verifying: 'Checking against your documents…', correcting: 'Correcting…', locating: 'Checking the exact moment…' }[d.step] || title : title, detail);
        } else if (ev === 'progress') say(`${d.doc ? `Reading ${d.doc}` : 'Working'} · ${d.done} of ${d.total}`);
        else if (ev === 'plan') addPlan(d);
        else if (ev === 'partial') addPartial(d);
        else if (ev === 'draft') {
          if (d.text) say('Checking…', 'This text has not been checked against your documents yet');
          live.innerHTML = d.text ? md(d.text) : '';
        } else if (ev === 'final') result = d;
        else if (ev === 'error') throw new Error(d.detail || 'Server error');
        if (follow) this.scrollBottom(false);
      });
      if (!result) throw new Error('The connection closed before an answer arrived.');
      this.detached = !pending.isConnected; // the user opened another session meanwhile
      const node = this.answerNode(normalize(result), { question: body.question });
      node._body = body;
      const follow = this.nearBottom();
      pending.replaceWith(node); // same place and same text, so nothing jumps
      if (follow) this.scrollBottom();
      this.onSent?.(result);
      // the answer is in a recording: go to that moment and play it
      const first = (result.answer || '').match(/\[(S\d+)\]/)?.[1];
      let source = result.citations?.find((c) => c.label === first) || (first ? null : result.citations?.[0]);
      // "does it mention X?" is answered by the first time it comes up
      if (source && /^\s*(is|are|was|were|do|does|did|has|have)\b/i.test(body.question)) {
        source = result.citations.filter((c) => c.time_checked && c.doc_id === source.doc_id).sort((a, b) => a.time - b.time)[0] || source;
      }
      if (!this.detached && source?.time_checked && Number.isFinite(source.time)) this.openCitation(source, body.question);
    } catch (e) {
      const note = this.stopping ? 'Stopped.' : e.message;
      const err = el('div', { class: 'msg ai error' });
      err.innerHTML = `<div class="card"><div class="warning">${icon(this.stopping ? 'ban' : 'alert', 15)}<div>${this.stopping ? esc(note) : `<b>Couldn't get an answer.</b><br>${esc(note)}`}</div></div>
        <div><button class="btn ghost sm" data-act="retry">${icon('refresh', 14)} Try again</button></div></div>`;
      err._question = body.question;
      err._body = body;
      if (blocks && live.querySelector('.stream-block:not(.waiting)')) { // keep the parts that already arrived
        live.querySelectorAll('.waiting').forEach((b) => b.remove());
        pending.querySelector('.working').remove();
        pending.classList.remove('pending');
        pending.after(err);
      } else pending.replaceWith(err);
      this.scrollBottom();
    } finally {
      this.busy = false;
      this.onSent?.(null);
    }
  }

  /** Stop the answer being written. The server keeps the text so far, marked as unchecked. */
  async stop() {
    if (!this.busy || this.stopping) return;
    this.stopping = true;
    const w = this.container.querySelector('.pending .working span');
    if (w) w.textContent = 'Stopping…';
    try { await api.stopChat(this.busyIn); } catch (e) { this.stopping = false; toast(e.message, 'err'); }
  }

  nearBottom() { const s = this.scroller; return s.scrollHeight - s.scrollTop - s.clientHeight < 120; }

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
        ['Time', r.elapsed ? `${r.elapsed} s` : ''],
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
