// ASK AI frontend — shell: routing, data loading, projects, sessions, uploads, composer.
import { api } from './api.js';
import { Chat } from './chat.js';
import { initCardEffects, initCitationPreview, initScrub } from './effects.js';
import { pages, syncList } from './pages.js';
import { Palette } from './palette.js';
import { confirmDialog, debounce, el, esc, icon, modal, timeAgo, toast } from './ui.js';
import { UploadManager } from './uploads.js';
import { moveInk, Viewer } from './viewer.js';

const $ = (s, r = document) => r.querySelector(s);
const state = {
  projects: [], sessions: [], docs: [], docMap: new Map(),
  session: null, sessionId: null,
  mode: 'auto', filter: '', prevStatus: new Map(),
  route: { name: 'home', id: null }, page: null,
};
const ctx = { state, project: (id) => state.projects.find((p) => p.id === id), openDoc: (id, page) => viewer.open(id, page), typeHint };
let pollTimer = null;
let docsReq = 0;
let emptySig = '';
let topbarSig = '';
let pickTarget = null;
let pendingAsk = null; // question typed outside a session, sent once its session opens

const MODES = [
  ['auto', 'Auto', 'sparkle', 'Router picks the best agent'],
  ['summary', 'Summarize', 'layers', 'Whole document or a page range'],
  ['translation', 'Translate', 'globe', 'Page-wise translation'],
  ['image_qa', 'Images', 'image', 'Ask the vision model'],
  ['fact_check', 'Fact-check', 'shield', 'Verify against a reference document'],
  ['proofread', 'Proofread', 'type', 'Spelling & grammar'],
];
const PLACEHOLDER = {
  auto: 'Ask anything about your documents…',
  summary: 'e.g. Summarize the whole document in 10 bullet points',
  translation: 'e.g. Translate pages 1-3',
  image_qa: 'e.g. What does the chart on page 4 show?',
  fact_check: 'e.g. Check the figures in this report',
  proofread: 'e.g. Check pages 1-5 for spelling mistakes',
};

// ── bootstrap ─────────────────────────────────────────────────
const viewer = new Viewer($('#viewer'));
const uploads = new UploadManager({
  onChange: () => loadDocs(),
  onUploaded: async (item) => {
    state.prevStatus.set(item.docId, item.phase === 'ready' ? 'ready' : 'queued');
    if (!item.sessionId) return;
    try {
      const s = await api.addDocs(item.sessionId, [item.docId]);
      if (state.session?.id === item.sessionId) state.session = { ...state.session, ...s };
      refreshSoon();
    } catch (e) { toast(e.message, 'err'); }
  },
});
const chat = new Chat({
  container: $('#messages'), scroller: $('#chat'), viewer,
  getSession: () => state.session,
  getDocs: () => sessionDocs(),
  onAsk: () => setBusy(true),
  onSent: (res) => {
    if (res === null) { setBusy(false); return; }
    // the answer finished after its thread was replaced on screen: show the saved copy
    if (res.session_id === state.sessionId && chat.detached) chat.load(state.sessionId);
    refreshSoon();
  },
});
const refreshSoon = debounce(() => { loadSessions(); loadProjects(); }, 400);
const palette = new Palette({ source: paletteItems, onAsk: (q) => quickAsk(q, 'global') });
initCardEffects(document.body);
const scrubbedPage = initScrub($('#page'), (id) => state.docMap.get(id));
initCitationPreview($('#messages'));
chat.onSuggestion = (q) => ask(q);
chat.onAttach = () => attachDocsFlow();
chat.onRetry = (body) => chat.send(body);

applyTheme(localStorage.getItem('askai.theme') || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
buildComposer();
bindShell();
init();

async function init() {
  checkHealth();
  setInterval(checkHealth, 30000);
  await Promise.all([loadDocs(), loadSessions(), loadProjects()]);
  window.addEventListener('hashchange', navigate);
  await navigate();
}

// ── routing ───────────────────────────────────────────────────
function parseHash() {
  const [name, id] = location.hash.replace(/^#\/?/, '').split('/');
  return { name: name || 'home', id: id || null };
}

async function navigate() {
  const r = parseHash();
  state.route = r;
  document.body.classList.remove('sidebar-open');
  closeMenus();
  if (r.name === 'session' && r.id) return selectSession(r.id);
  if (!pages[r.name] || (r.name === 'project' && !ctx.project(r.id))) {
    if (r.name === 'project') toast('That project no longer exists', 'warn');
    location.replace('#/home');
    return undefined;
  }
  state.session = null;
  state.sessionId = null;
  viewer.close();
  swapPage(r);
  return undefined;
}

/** Cross-fade between pages where the browser supports it. */
function swapPage(r) {
  const run = () => { if (state.route === r) showPage(r); };
  if (document.startViewTransition && !matchMedia('(prefers-reduced-motion: reduce)').matches && $('#page').firstChild) {
    const t = document.startViewTransition(run);
    for (const p of [t.ready, t.finished, t.updateCallbackDone]) p.catch(() => {}); // skipped when navigating fast
  } else run();
}

function showPage(r) {
  document.body.classList.add('no-session');
  const page = pages[r.name](ctx, r.id);
  state.page = page;
  const root = $('#page');
  root.style.removeProperty('--pc');
  root.innerHTML = `<div class="page-inner page-${r.name}">${page.html}</div>`;
  root.scrollTop = 0;
  setTitle(`<span class="tb-page">${esc(r.name === 'project' ? ctx.project(r.id).name : page.title)}</span>`);
  $('#topbar .tb-docs').innerHTML = '';
  topbarSig = '';
  refreshView();
  renderSessions();
}

function refreshView() {
  markNav();
  if (state.page && state.route.name !== 'session') state.page.update($('#page'));
}

function markNav() {
  const active = state.route.name === 'session' ? (state.session?.project_id ? 'projects' : '') : state.route.name === 'project' ? 'projects' : state.route.name;
  document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('active', a.dataset.nav === active));
  for (const [sel, n] of [['#navDocs', state.docs.length], ['#navProjects', state.projects.length]]) {
    const t = n ? String(n) : '';
    if ($(sel).textContent !== t) $(sel).textContent = t;
  }
}

// ── data ──────────────────────────────────────────────────────
async function checkHealth() {
  const dot = $('#healthDot');
  const txt = $('#healthText');
  try {
    const h = await api.health();
    const down = ['mongodb', 'qdrant'].filter((k) => !h[k]);
    if (!h.llm?.configured) down.push('LLM key');
    const cooling = Object.keys(h.llm?.cooling_down || {}).length;
    dot.className = `health-dot ${down.length ? 'warn' : 'ok'}`;
    txt.textContent = down.length ? `Degraded: ${down.join(', ')}` : cooling ? `Online · ${cooling} model(s) cooling down` : 'All systems online';
  } catch {
    dot.className = 'health-dot err';
    txt.textContent = 'Server unreachable';
  }
}

async function loadDocs() {
  const token = ++docsReq;
  clearTimeout(pollTimer);
  try {
    const r = await api.listDocs();
    if (token !== docsReq) return; // a newer request is on its way
    state.docs = r.items;
    state.docMap = new Map(r.items.map((d) => [d.id, d]));
  } catch (e) {
    if (token !== docsReq) return;
    toast(e.message, 'err');
    if (uploads.processing) pollTimer = setTimeout(loadDocs, 5000);
    return;
  }
  for (const d of state.docs) {
    const prev = state.prevStatus.get(d.id);
    if (prev && prev !== d.status && !uploads.visible) {
      if (d.status === 'ready') toast(`${d.filename} is ready — ${d.page_count} pages`, 'ok', 5000);
      if (d.status === 'failed') toast(`${d.filename} failed: ${d.error || 'unknown error'}`, 'err', 7000);
    }
    state.prevStatus.set(d.id, d.status);
  }
  uploads.sync(state.docMap);
  refreshView();
  renderTopbarDocs();
  refreshEmptyChat();
  if (uploads.processing || state.docs.some((d) => d.status === 'queued' || d.status === 'processing')) pollTimer = setTimeout(loadDocs, 1800);
}

async function loadSessions() {
  try { state.sessions = (await api.listSessions()).items; } catch (e) { toast(e.message, 'err'); }
  renderSessions();
  refreshView();
}

async function loadProjects() {
  try { state.projects = (await api.listProjects()).items; } catch (e) { toast(e.message, 'err'); }
  renderSessions();
  refreshView();
}

function sessionDocs() { return (state.session?.doc_ids || []).map((id) => state.docMap.get(id)).filter(Boolean); }
/** Documents a session in this project may use: its own plus global ones. */
function availableDocs(projectId) { return state.docs.filter((d) => d.status !== 'failed' && (!d.project_id || d.project_id === projectId)); }
function docsSig() { return sessionDocs().map((d) => `${d.id}:${d.status}`).join(); }

/** Redraw the empty-chat suggestions only when its documents actually changed. */
function refreshEmptyChat() {
  if (!state.session || chat.busy || !chat.isEmpty() || !$('#messages .empty-session')) return;
  const sig = docsSig();
  if (sig === emptySig) return;
  emptySig = sig;
  chat.render();
}

// ── sidebar sessions ──────────────────────────────────────────
function renderSessions() {
  const f = state.filter.toLowerCase();
  const items = state.sessions.filter((s) => !f || s.name.toLowerCase().includes(f));
  const box = $('#sessionList');
  if (box._f !== !!f) { box._f = !!f; box.querySelector('.list-empty')?.remove(); }
  syncList(box, items, {
    empty: `${icon('msg', 24)}<p>${f ? 'No matches.' : 'No sessions yet.'}</p>`,
    build: (s) => {
      const li = el('li', { class: 'session', dataset: { session: s.id } });
      li.innerHTML = `<div class="s-ic">${icon('msg', 15)}</div><div class="s-main"><div class="s-name"></div><div class="s-meta"></div></div><button class="icon-btn sm danger" data-sact="delete" title="Delete session">${icon('trash', 14)}</button>`;
      return li;
    },
    patch: (li, s) => {
      li.classList.toggle('active', s.id === state.sessionId);
      const p = s.project_id ? ctx.project(s.project_id) : null;
      const meta = [p?.name, `${s.doc_ids.length} doc${s.doc_ids.length === 1 ? '' : 's'}`, timeAgo(s.updated_at)].filter(Boolean).join(' · ');
      const [n, m] = [$('.s-name', li), $('.s-meta', li)];
      if (n.textContent !== s.name) n.textContent = s.name;
      if (m.textContent !== meta) m.textContent = meta;
    },
  });
}

async function selectSession(id) {
  try {
    const s = await api.getSession(id);
    if (state.route.name !== 'session' || state.route.id !== id) return; // user moved on meanwhile
    state.session = s;
    state.sessionId = id;
    document.body.classList.remove('no-session');
    renderSessions();
    renderTopbar();
    markNav();
    setMode('auto');
    if (!(chat.busy && chat.sessionId === id)) await chat.load(id); // keep an answer that is still streaming
    emptySig = docsSig();
    $('#input').focus();
    if (pendingAsk?.id === id) {
      const { q } = pendingAsk;
      pendingAsk = null;
      ask(q);
    }
  } catch (e) {
    toast(e.message, 'err');
    location.replace('#/home');
  }
}

async function deleteSession(id) {
  const s = state.sessions.find((x) => x.id === id);
  if (!(await confirmDialog('Delete session?', `“${s?.name}” and its whole conversation memory will be deleted. Documents are kept.`))) return;
  try {
    await api.deleteSession(id);
    toast('Session deleted', 'ok');
    if (state.sessionId === id) location.hash = s?.project_id ? `#/project/${s.project_id}` : '#/home';
    refreshSoon();
  } catch (e) { toast(e.message, 'err'); }
}

// ── create / edit dialogs ─────────────────────────────────────
function docChecklist(docs, checked = []) {
  if (!docs.length) return `<div class="empty small">${icon('book', 22)}<p>No documents available yet.</p></div>`;
  const row = (d) => `<label class="check-item"><input type="checkbox" value="${d.id}" ${checked.includes(d.id) ? 'checked' : ''}>
    <span class="box">${icon('check', 12)}</span><span class="ci-main"><b>${esc(d.filename)}</b><small>${d.status === 'ready' ? `${d.page_count} pages` : esc(d.status)}</small></span></label>`;
  const own = docs.filter((d) => d.project_id);
  const global = docs.filter((d) => !d.project_id);
  return `<div class="checklist">${own.length ? `<div class="ck-head">Project documents</div>${own.map(row).join('')}` : ''}${global.length ? `<div class="ck-head">Global documents</div>${global.map(row).join('')}` : ''}</div>`;
}

async function createSessionFlow(projectId = null, preselect = []) {
  const now = new Date();
  const name = `Session ${now.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })} ${now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  const body = el('div', { class: 'form' });
  body.innerHTML = `<label class="field"><span>Session name</span><input type="text" name="name" maxlength="200" placeholder="${esc(name)}"></label>
    <label class="field"><span>Project</span><select name="project"><option value="">None (standalone)</option>${state.projects.map((p) => `<option value="${p.id}" ${p.id === projectId ? 'selected' : ''}>${esc(p.name)}</option>`).join('')}</select></label>
    <div class="field"><span>Documents <em class="muted">(optional, you can add more later)</em></span><div data-docs></div></div>`;
  const draw = (checked) => { $('[data-docs]', body).innerHTML = docChecklist(availableDocs($('[name=project]', body).value || null), checked); };
  const picked = () => [...body.querySelectorAll('input:checked')].map((x) => x.value);
  draw(preselect);
  $('[name=project]', body).onchange = () => draw(picked());
  const res = await modal({
    title: 'New session', content: body,
    actions: [{ label: 'Cancel', value: null }, {
      label: 'Create session', kind: 'primary',
      onClick: () => api.createSession($('[name=name]', body).value.trim() || name, picked(), $('[name=project]', body).value || null),
    }],
  });
  if (!res?.id) return;
  await loadSessions();
  loadProjects();
  location.hash = `#/session/${res.id}`;
}

async function projectDialog(existing = null) {
  const body = el('div', { class: 'form' });
  body.innerHTML = `<label class="field"><span>Project name</span><input type="text" name="name" maxlength="120" value="${esc(existing?.name || '')}" placeholder="e.g. Immunology course"></label>
    <label class="field"><span>Description <em class="muted">(optional)</em></span><textarea name="desc" rows="3" maxlength="600">${esc(existing?.description || '')}</textarea></label>
    <div class="field"><span>Colour</span><div class="swatches">${[0, 1, 2, 3, 4, 5, 6, 7].map((i) => `<label style="--pc:var(--pc${i})"><input type="radio" name="color" value="${i}" aria-label="Colour ${i + 1}" ${i === (existing?.color ?? 0) ? 'checked' : ''}><i></i></label>`).join('')}</div></div>`;
  const res = await modal({
    title: existing ? 'Edit project' : 'New project', content: body,
    actions: [{ label: 'Cancel', value: null }, {
      label: existing ? 'Save' : 'Create project', kind: 'primary',
      onClick: async () => {
        const data = { name: $('[name=name]', body).value.trim(), description: $('[name=desc]', body).value, color: +$('[name=color]:checked', body).value };
        if (!data.name) { toast('Give the project a name', 'warn'); return false; }
        return existing ? api.updateProject(existing.id, data) : api.createProject(data);
      },
    }],
  });
  if (!res?.id) return;
  await loadProjects();
  if (existing) setTitle(`<span class="tb-page">${esc(res.name)}</span>`);
  else location.hash = `#/project/${res.id}`;
}

async function deleteProjectFlow(id) {
  const p = ctx.project(id);
  const body = el('div', { class: 'form' });
  body.innerHTML = `<p class="muted">“${esc(p.name)}” has ${p.session_count} session(s) and ${p.document_count} document(s). By default they are kept and become global.</p>
    <label class="check-item"><input type="checkbox" name="all"><span class="box">${icon('check', 12)}</span><span class="ci-main"><b>Also delete its sessions and documents</b><small>This cannot be undone</small></span></label>`;
  const res = await modal({ title: 'Delete project?', content: body, actions: [{ label: 'Cancel', value: null },
    { label: 'Delete project', kind: 'danger', onClick: () => api.deleteProject(id, $('[name=all]', body).checked) }] });
  if (!res) return;
  toast('Project deleted', 'ok');
  location.hash = '#/projects';
  await Promise.all([loadProjects(), loadSessions(), loadDocs()]);
}

async function moveDocFlow(d) {
  const body = el('div', { class: 'form' });
  body.innerHTML = `<label class="field"><span>Where should “${esc(d.filename)}” live?</span><select name="to"><option value="">Global (usable everywhere)</option>${state.projects.map((p) => `<option value="${p.id}" ${p.id === d.project_id ? 'selected' : ''}>${esc(p.name)} only</option>`).join('')}</select></label>`;
  const res = await modal({ title: 'Move document', content: body, actions: [{ label: 'Cancel', value: null },
    { label: 'Move', kind: 'primary', onClick: () => api.moveDoc(d.id, $('[name=to]', body).value || null) }] });
  if (res?.id) { toast('Document moved', 'ok'); loadDocs(); loadProjects(); }
}

async function attachDocsFlow() {
  const s = state.session;
  if (!s) return;
  const available = availableDocs(s.project_id).filter((d) => !s.doc_ids.includes(d.id));
  const body = el('div', { class: 'form' });
  body.innerHTML = `${available.length ? docChecklist(available) : '<p class="muted">All available documents are already in this session.</p>'}
    <button class="dropzone mini" data-up type="button">${icon('upload', 18)}<span>Upload new file(s) into this session</span></button>`;
  $('[data-up]', body).onclick = () => { pickFiles(uploadTarget()); $('[data-x]', body.closest('.modal')).click(); };
  const ids = await modal({ title: `Add documents to “${s.name}”`, content: body, actions: available.length ? [{ label: 'Cancel', value: null },
    { label: 'Add selected', kind: 'primary', onClick: () => [...body.querySelectorAll('input:checked')].map((x) => x.value) }] : [] });
  if (!ids?.length) return;
  try {
    const upd = await api.addDocs(s.id, ids);
    toast(`Added ${ids.length} document${ids.length > 1 ? 's' : ''}`, 'ok');
    if (state.session?.id === s.id) { state.session = { ...state.session, ...upd }; renderTopbarDocs(); refreshEmptyChat(); }
    refreshSoon();
  } catch (e) { toast(e.message, 'err'); }
}

async function onDocAction(id, act) {
  const d = state.docMap.get(id);
  if (!d) return;
  try {
    if (act === 'view') viewer.open(id, 1);
    else if (act === 'ask') createSessionFlow(d.project_id || (state.route.name === 'project' ? state.route.id : null), [id]);
    else if (act === 'move') moveDocFlow(d);
    else if (act === 'reprocess') {
      await api.reprocess(id);
      toast(`Processing ${d.filename} again`, 'info');
      loadDocs();
    } else if (act === 'cancel') {
      await api.cancelDoc(id);
      toast(`Cancelled ${d.filename}`, 'info');
      loadDocs();
      refreshSoon();
    } else if (act === 'delete') {
      if (!(await confirmDialog('Delete document?', `“${d.filename}” and all its pages, chunks, vectors and images will be permanently removed.`))) return;
      await api.deleteDoc(id);
      toast('Document deleted', 'ok');
      await loadDocs();
      refreshSoon();
    }
  } catch (e) { toast(e.message, 'err'); }
}

// ── ask from anywhere ─────────────────────────────────────────
/** scope: "global", "p:<project id>" or "d:<document id>" */
async function quickAsk(q, scope) {
  if (chat.busy) { toast('Still answering the previous question', 'info'); return; }
  const ready = state.docs.filter((d) => d.status === 'ready');
  const [kind, id] = scope.split(':');
  const docs = kind === 'd' ? ready.filter((d) => d.id === id) : kind === 'p' ? ready.filter((d) => d.project_id === id) : ready.filter((d) => !d.project_id);
  if (!docs.length) { toast('Upload a document first, then ask about it', 'warn'); return; }
  const project = kind === 'p' ? id : kind === 'd' ? docs[0].project_id : null;
  try {
    const s = await api.createSession(q.length > 60 ? `${q.slice(0, 57)}…` : q, docs.map((d) => d.id), project);
    pendingAsk = { id: s.id, q };
    await loadSessions();
    loadProjects();
    location.hash = `#/session/${s.id}`;
  } catch (e) { toast(e.message, 'err'); }
}

let hintTimer = null;
/** Types example questions about the user's own documents into an empty ask bar. */
function typeHint(input, titles) {
  const sig = titles.join();
  if (input._sig === sig) return;
  input._sig = sig;
  clearTimeout(hintTimer);
  const t = titles.slice(0, 4).map((x) => (x.length > 34 ? `${x.slice(0, 33)}…` : x));
  const hints = t.length ? t.flatMap((x, i) => [[`Summarize ${x}`, `What are the key points in ${x}?`][i % 2]]).concat('What is on page 1?') : ['Upload a document to start asking'];
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { input.placeholder = hints[0]; return; }
  let n = 0;
  let k = 0;
  let dir = 1;
  const tick = () => {
    if (!input.isConnected) return;
    const h = hints[n % hints.length];
    k += dir;
    input.placeholder = h.slice(0, k) + (dir > 0 && k < h.length ? '|' : '');
    let wait = dir > 0 ? 42 : 16;
    if (k >= h.length) { dir = -1; wait = 2200; } else if (k <= 0) { dir = 1; n++; wait = 350; }
    hintTimer = setTimeout(tick, wait);
  };
  tick();
}

function paletteItems() {
  const go = (h) => () => { location.hash = h; };
  return [
    { group: 'Actions', label: 'New session', icon: 'plus', hint: 'Action', run: () => createSessionFlow(state.route.name === 'project' ? state.route.id : null) },
    { group: 'Actions', label: 'New project', icon: 'layers', hint: 'Action', run: () => projectDialog() },
    { group: 'Actions', label: 'Upload documents', icon: 'upload', hint: 'Action', run: () => pickFiles(uploadTarget()) },
    { group: 'Actions', label: 'Switch light / dark theme', icon: 'sun', hint: 'Action', run: () => $('#themeBtn').click() },
    { group: 'Go to', label: 'Home', icon: 'grid', hint: 'Page', run: go('#/home') },
    { group: 'Go to', label: 'Projects', icon: 'layers', hint: 'Page', run: go('#/projects') },
    { group: 'Go to', label: 'Documents', icon: 'book', hint: 'Page', run: go('#/documents') },
    ...state.sessions.map((s) => ({ group: 'Sessions', label: s.name, icon: 'msg', hint: s.project_id ? ctx.project(s.project_id)?.name : 'Session', run: go(`#/session/${s.id}`) })),
    ...state.projects.map((p) => ({ group: 'Projects', label: p.name, icon: 'layers', hint: 'Project', run: go(`#/project/${p.id}`) })),
    ...state.docs.filter((d) => d.status === 'ready').map((d) => ({ group: 'Documents', label: d.filename, icon: 'file', hint: `${d.page_count} pages`, run: () => viewer.open(d.id, 1) })),
  ];
}

// ── uploads ───────────────────────────────────────────────────
/** Where files go, based on what the user is looking at. */
function uploadTarget(forceGlobal = false) {
  let projectId = null;
  let sessionId = null;
  if (!forceGlobal) {
    if (state.route.name === 'project') projectId = state.route.id;
    else if (state.route.name === 'documents') projectId = $('#page [data-dest]')?.value || null;
    else if (state.session) { projectId = state.session.project_id; sessionId = state.session.id; }
  }
  return { projectId, sessionId, destLabel: projectId ? `project “${ctx.project(projectId)?.name || ''}”` : 'the global library' };
}

function pickFiles(target) { pickTarget = target; $('#fileInput').click(); }
function startUpload(files, target) {
  const list = [...files];
  if (list.length) uploads.start(list, target);
}

// ── topbar ────────────────────────────────────────────────────
function setTitle(html) { $('#topbar .tb-title').innerHTML = html; }

function renderTopbar() {
  const s = state.session;
  const p = s.project_id ? ctx.project(s.project_id) : null;
  setTitle(`${p ? `<a class="crumb" href="#/project/${p.id}">${esc(p.name)}</a><span class="crumb-sep">/</span>` : ''}<button class="tb-name" title="Rename">${esc(s.name)}<span>${icon('edit', 13)}</span></button>`);
  $('#topbar .tb-name').onclick = startRename;
  topbarSig = '';
  renderTopbarDocs();
}

function renderTopbarDocs() {
  if (!state.session) return;
  const docs = sessionDocs();
  const sig = `${state.session.id}|${docsSig()}`;
  if (sig === topbarSig) return; // unchanged: leave the chips alone
  topbarSig = sig;
  $('#topbar .tb-docs').innerHTML = docs.map((d) => `<span class="doc-chip ${d.status}" data-chip="${d.id}" title="${esc(d.filename)} — ${d.project_id ? 'project document' : 'global document'}">
      <i class="sdot"></i><button class="dc-name" data-chipact="view">${esc(d.filename)}</button><button class="dc-x" data-chipact="detach" title="Remove from session">${icon('x', 11)}</button></span>`).join('')
    + `<button class="chip add" data-chipact="add">${icon('plus', 13)}${docs.length ? 'Add' : 'Add document'}</button>`;
  updateComposerExtras();
}

function startRename() {
  const s = state.session;
  const input = el('input', { class: 'tb-rename', value: s.name, maxlength: 200 });
  $('#topbar .tb-title').replaceChildren(input);
  input.focus();
  input.select();
  let done = false;
  const finish = async (save) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    if (save && name && name !== s.name) {
      try {
        const upd = await api.updateSession(s.id, { name });
        if (state.session?.id === s.id) state.session = { ...state.session, ...upd };
        refreshSoon();
      } catch (e) { toast(e.message, 'err'); }
    }
    if (state.session?.id === s.id) renderTopbar();
  };
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); });
  input.addEventListener('blur', () => finish(true));
}

function sessionMenu(anchor) {
  const s = state.session;
  if (!s) return;
  closeMenus();
  const menu = el('div', { class: 'menu' });
  menu.innerHTML = `<button data-m="rename">${icon('edit', 14)} Rename</button><button data-m="add">${icon('plus', 14)} Add documents</button>
    <button data-m="clear">${icon('history', 14)} Clear memory</button><hr><button data-m="delete" class="danger">${icon('trash', 14)} Delete session</button>`;
  document.body.append(menu);
  const r = anchor.getBoundingClientRect();
  menu.style.top = `${r.bottom + 6}px`;
  menu.style.right = `${window.innerWidth - r.right}px`;
  menu.addEventListener('click', async (e) => {
    const m = e.target.closest('[data-m]')?.dataset.m;
    if (!m) return;
    closeMenus();
    if (m === 'rename') startRename();
    if (m === 'add') attachDocsFlow();
    if (m === 'delete') deleteSession(s.id);
    if (m === 'clear') {
      if (!(await confirmDialog('Clear memory?', 'All questions and answers in this session will be deleted. The session and its documents stay.', { ok: 'Clear memory' }))) return;
      try {
        await api.clearMessages(s.id);
        toast('Memory cleared', 'ok');
        if (state.session?.id === s.id) { chat.messages = []; chat.render(); }
        refreshSoon();
      } catch (err) { toast(err.message, 'err'); }
    }
  });
  setTimeout(() => document.addEventListener('click', closeMenus, { once: true }), 0);
}
function closeMenus() { document.querySelectorAll('.menu').forEach((m) => m.remove()); }

// ── composer ──────────────────────────────────────────────────
function buildComposer() {
  $('#modes').innerHTML = MODES.map(([k, l, ic, tip]) => `<button class="mode" data-mode="${k}" title="${tip}">${icon(ic, 13)}<span>${l}</span></button>`).join('');
  const input = $('#input');
  input.addEventListener('input', autoGrow);
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); } });
  $('#sendBtn').addEventListener('click', submit);
  $('#modes').addEventListener('click', (e) => {
    const m = e.target.closest('[data-mode]');
    if (m) setMode(m.dataset.mode === state.mode ? 'auto' : m.dataset.mode);
  });
  setMode('auto');
}

function autoGrow() {
  const t = $('#input');
  t.style.height = 'auto';
  t.style.height = `${Math.min(220, t.scrollHeight)}px`;
  $('#sendBtn').classList.toggle('ready', !!t.value.trim());
}

function setMode(m) {
  state.mode = m;
  document.querySelectorAll('[data-mode]').forEach((b) => b.classList.toggle('active', b.dataset.mode === m));
  $('#input').placeholder = PLACEHOLDER[m];
  updateComposerExtras();
}

function updateComposerExtras() {
  const box = $('#extras');
  const docs = sessionDocs().filter((d) => d.status === 'ready');
  let html = '';
  if (state.mode === 'translation') {
    const langs = ['Hindi', 'English', 'Spanish', 'French', 'German', 'Arabic', 'Chinese', 'Japanese', 'Bengali', 'Tamil', 'Marathi', 'Portuguese', 'Russian'];
    const cur = localStorage.getItem('askai.lang') || 'Hindi';
    html = `<label class="extra">${icon('globe', 13)}<span>into</span><select id="langSel">${langs.map((l) => `<option ${l === cur ? 'selected' : ''}>${l}</option>`).join('')}</select></label>`;
  } else if (state.mode === 'fact_check') {
    html = docs.length < 2 ? `<span class="extra warn">${icon('alert', 13)}Add a second (reference) document to this session</span>`
      : `<label class="extra">${icon('book', 13)}<span>reference</span><select id="refSel">${docs.map((d, i) => `<option value="${d.id}" ${i === docs.length - 1 ? 'selected' : ''}>${esc(d.filename)}</option>`).join('')}</select></label>`;
  }
  if (box._html === html) return; // keep the user's selection
  box._html = html;
  box.innerHTML = html;
  box.classList.toggle('show', !!html);
  $('#langSel')?.addEventListener('change', (e) => localStorage.setItem('askai.lang', e.target.value));
}

function setBusy(b) {
  document.body.classList.toggle('busy', b);
  $('#sendBtn').disabled = b;
}

function submit() {
  const q = $('#input').value.trim();
  if (!q) { $('#composer').classList.add('shake'); setTimeout(() => $('#composer').classList.remove('shake'), 400); return; }
  ask(q);
}

function ask(question) {
  if (!state.session) { toast('Create or select a session first', 'warn'); return; }
  if (chat.busy) { toast('Still answering the previous question', 'info'); return; }
  const body = { question };
  if (state.mode !== 'auto') body.intent = state.mode;
  if (state.mode === 'translation') body.target_language = $('#langSel')?.value || 'Hindi';
  if (state.mode === 'fact_check' && $('#refSel')) body.reference_doc_id = $('#refSel').value;
  $('#input').value = '';
  autoGrow();
  chat.send(body);
}

// ── shell & events ────────────────────────────────────────────
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem('askai.theme', t);
  $('#themeBtn').innerHTML = icon(t === 'dark' ? 'sun' : 'moon', 16);
}

function bindShell() {
  $('#themeBtn').onclick = () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  $('#paletteBtn').onclick = () => palette.open();
  $('#newSessionBtn').onclick = () => createSessionFlow(state.route.name === 'project' ? state.route.id : state.session?.project_id || null);
  $('#menuBtn').onclick = () => document.body.classList.toggle('sidebar-open');
  $('#scrim').onclick = () => document.body.classList.remove('sidebar-open');
  $('#sessionMenuBtn').onclick = (e) => { e.stopPropagation(); sessionMenu(e.currentTarget); };
  $('#viewerToggle').onclick = () => {
    if (viewer.isOpen) { viewer.close(); return; }
    const d = sessionDocs().find((x) => x.status === 'ready');
    if (d) viewer.open(d.id, viewer.docId === d.id ? viewer.page : 1); else toast('No processed document in this session yet', 'info');
  };
  window.addEventListener('resize', debounce(() => moveInk($('.viewer-tabs')), 100));
  $('#sessionSearch').addEventListener('input', (e) => { state.filter = e.target.value; renderSessions(); });
  $('#sessionList').addEventListener('click', (e) => {
    const li = e.target.closest('[data-session]');
    if (!li) return;
    if (e.target.closest('[data-sact]')) deleteSession(li.dataset.session);
    else { location.hash = `#/session/${li.dataset.session}`; document.body.classList.remove('sidebar-open'); }
  });
  $('#topbar').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-chipact]');
    if (!b || !state.session) return;
    const id = b.closest('[data-chip]')?.dataset.chip;
    if (b.dataset.chipact === 'add') attachDocsFlow();
    else if (b.dataset.chipact === 'view') {
      const d = state.docMap.get(id);
      if (d?.status === 'ready') viewer.open(id, 1); else toast(`${d?.filename} is still ${d?.status}`, 'info');
    } else {
      try {
        const sid = state.session.id;
        const upd = await api.removeDoc(sid, id);
        if (state.session?.id === sid) { state.session = { ...state.session, ...upd }; renderTopbarDocs(); refreshEmptyChat(); }
        refreshSoon();
      } catch (err) { toast(err.message, 'err'); }
    }
  });

  // pages
  const page = $('#page');
  page.addEventListener('click', (e) => {
    const del = e.target.closest('[data-sact="delete"]');
    if (del) { e.preventDefault(); deleteSession(del.dataset.sid); return; }
    const view = e.target.closest('[data-docview]');
    if (view) { state.docView = view.dataset.docview; refreshView(); return; }
    const go = e.target.closest('[data-go]')?.dataset.go;
    const pid = state.route.name === 'project' ? state.route.id : null;
    if (go === 'new-session') createSessionFlow(pid);
    else if (go === 'new-project') projectDialog();
    else if (go === 'edit-project') projectDialog(ctx.project(pid));
    else if (go === 'delete-project') deleteProjectFlow(pid);
    else if (go === 'upload') pickFiles(uploadTarget());
    else if (go === 'upload-global') pickFiles(uploadTarget(true));
    else if (e.target.closest('[data-drop]')) pickFiles(uploadTarget());
    else {
      const card = e.target.closest('[data-doc]');
      if (!card) return;
      const act = e.target.closest('[data-dact]')?.dataset.dact;
      if (act) onDocAction(card.dataset.doc, act);
      else if (state.docMap.get(card.dataset.doc)?.status === 'ready') viewer.open(card.dataset.doc, scrubbedPage(card.dataset.doc));
    }
  });
  page.addEventListener('submit', (e) => {
    e.preventDefault();
    const f = e.target.closest('[data-askbar]');
    const q = f?.q.value.trim();
    if (q) quickAsk(q, f.scope.value || 'global');
    else f?.q.focus();
  });
  page.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('[data-drop], [data-doc]')) { e.preventDefault(); e.target.click(); }
  });
  page.addEventListener('input', (e) => { if (e.target.matches('[data-search], [data-filter]')) refreshView(); });

  // uploads
  $('#fileInput').addEventListener('change', (e) => { startUpload(e.target.files, pickTarget || uploadTarget()); e.target.value = ''; });
  $('#attachBtn').onclick = () => attachDocsFlow();
  const hasFiles = (e) => e.dataTransfer?.types?.includes('Files');
  window.addEventListener('dragenter', (e) => { if (hasFiles(e)) document.body.classList.add('dragging'); });
  // relatedTarget is null only when the pointer really leaves the window, so the overlay doesn't flicker
  window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('drop', (e) => {
    document.body.classList.remove('dragging');
    if (!hasFiles(e)) return;
    e.preventDefault();
    startUpload(e.dataTransfer.files, uploadTarget());
  });
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); palette.toggle(); }
  });
}
