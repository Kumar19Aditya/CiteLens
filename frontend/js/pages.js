// Home, Projects, Project and Documents pages. Pages are drawn once; data changes update
// the existing cards in place (see syncList), so polling never makes them blink.
import { api } from './api.js';
import { PageMap } from './pagemap.js';
import { clock, docIcon, docLength, el, esc, fmtBytes, icon, isRecording, timeAgo } from './ui.js';

const setText = (n, v) => { if (n && n.textContent !== v) n.textContent = v; };
const setHTML = (n, v) => { if (n && n._html !== v) { n._html = v; n.innerHTML = v; } };
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

/** Keyed list update: reuses nodes, adds/removes/moves only what changed. */
export function syncList(box, items, { key = (x) => x.id, build, patch, empty = '' }) {
  const have = new Map([...box.children].filter((n) => n.dataset.key).map((n) => [n.dataset.key, n]));
  if (items.length) box.querySelector(':scope > .list-empty')?.remove();
  let prev = null;
  for (const it of items) {
    const k = String(key(it));
    let node = have.get(k);
    if (node) have.delete(k);
    else {
      node = build(it);
      node.dataset.key = k;
      node.classList.add('enter-card');
      node.addEventListener('animationend', (e) => { if (e.target === node) node.classList.remove('enter-card'); });
    }
    patch(node, it);
    const ref = prev ? prev.nextSibling : box.firstChild;
    if (ref !== node) box.insertBefore(node, ref);
    prev = node;
  }
  have.forEach((n) => n.remove());
  if (!items.length && !box.querySelector(':scope > .list-empty')) box.append(el('div', { class: 'list-empty', html: empty }));
}

const isBusy = (d) => d.status === 'queued' || d.status === 'processing';

// ── cards ─────────────────────────────────────────────────────
export function docCards(box, docs, ctx, empty) {
  syncList(box, docs, {
    empty,
    build: (d) => {
      const n = el('article', { class: 'dcard', dataset: { doc: d.id }, tabindex: 0 });
      n.innerHTML = `
        <div class="dcard-thumb"><div class="dcard-ph">${icon('file', 34)}</div>
          <div class="dcard-ring"><svg viewBox="0 0 80 80"><circle cx="40" cy="40" r="34"/><circle class="val" cx="40" cy="40" r="34"/></svg><b></b></div>
          <span class="dcard-scope"></span></div>
        <div class="dcard-body"><h4></h4><p class="dcard-meta"></p><p class="dcard-sub"></p></div>
        <div class="dcard-actions">
          <button class="btn ghost sm" data-dact="ask">${icon('msg', 13)} Ask</button>
          <button class="btn ghost sm" data-dact="view">${icon('eye', 13)} View</button>
          <button class="btn ghost sm" data-dact="cancel">${icon('x', 13)} Cancel</button>
          <span class="spacer"></span>
          <button class="icon-btn sm" data-dact="move" title="Move to a project or global">${icon('layers', 14)}</button>
          <button class="icon-btn sm" data-dact="reprocess" title="Process again">${icon('refresh', 14)}</button>
          <button class="icon-btn sm danger" data-dact="delete" title="Delete">${icon('trash', 14)}</button>
        </div>`;
      return n;
    },
    patch: (n, d) => {
      const busy = isBusy(d);
      n.classList.toggle('busy', busy);
      n.classList.toggle('failed', d.status === 'failed');
      n.classList.toggle('ready', d.status === 'ready');
      setText(n.querySelector('h4'), d.filename);
      n.querySelector('h4').title = d.filename;
      const proj = d.project_id ? ctx.project(d.project_id) : null;
      const scope = n.querySelector('.dcard-scope');
      setText(scope, d.project_id ? (proj?.name || 'Project') : 'Global');
      scope.className = `dcard-scope ${d.project_id ? `pc${proj?.color ?? 0}` : 'global'}`;
      const p = d.progress || {};
      const meta = d.status === 'ready' ? [docLength(d), d.image_count ? plural(d.image_count, 'image') : '', fmtBytes(d.size_bytes)].filter(Boolean).join(' · ')
        : busy ? `${p.stage || d.status}${['transcribing', 'waiting'].includes(p.stage) ? ` ${clock(p.done)}/${clock(p.total)}` : p.total > 1 ? ` ${p.done}/${p.total}` : ''}` : 'Processing failed';
      setText(n.querySelector('.dcard-meta'), meta);
      setText(n.querySelector('.dcard-sub'), d.status === 'failed' ? (d.error || 'Unknown error') : d.profile?.title && d.profile.title !== d.filename ? d.profile.title : `Added ${timeAgo(d.created_at)}`);
      setText(n.querySelector('.dcard-ring b'), `${Math.round(p.percent || 0)}%`);
      n.querySelector('.dcard-ring .val').style.strokeDashoffset = `${213.6 * (1 - (p.percent || 0) / 100)}`;
      const ph = n.querySelector('.dcard-ph');
      setHTML(ph, icon(docIcon(d), 34));
      if (d.status === 'ready' && d.kind !== 'audio' && !n.querySelector('.dcard-thumb img')) {
        const img = el('img', { src: api.pageImageUrl(d.id, 1), loading: 'lazy', alt: '', draggable: 'false' });
        img.onload = () => img.classList.add('in');
        img.onerror = () => img.remove();
        ph.after(img);
      }
    },
  });
}

export function projectCards(box, projects, empty) {
  syncList(box, projects, {
    empty,
    build: (p) => {
      const n = el('a', { class: 'pcard', href: `#/project/${p.id}` });
      n.innerHTML = `<div class="pcard-ic">${icon('layers', 20)}</div><h4></h4><p class="pcard-desc"></p><div class="pcard-foot"><span class="a"></span><span class="b"></span><em></em></div>`;
      return n;
    },
    patch: (n, p) => {
      n.style.setProperty('--pc', `var(--pc${p.color})`);
      setText(n.querySelector('h4'), p.name);
      setText(n.querySelector('.pcard-desc'), p.description || 'No description');
      setText(n.querySelector('.a'), plural(p.session_count, 'session'));
      setText(n.querySelector('.b'), plural(p.document_count, 'document'));
      setText(n.querySelector('em'), timeAgo(p.updated_at));
    },
  });
}

export function projectRows(box, projects, empty) {
  syncList(box, projects, {
    empty,
    build: (p) => el('a', { class: 'scard prow', href: `#/project/${p.id}`, html: `<div class="scard-ic">${icon('layers', 17)}</div><div class="scard-main"><h4></h4><p></p></div>` }),
    patch: (n, p) => {
      n.style.setProperty('--pc', `var(--pc${p.color})`);
      setText(n.querySelector('h4'), p.name);
      setText(n.querySelector('p'), `${plural(p.session_count, 'session')} · ${plural(p.document_count, 'document')}`);
    },
  });
}

export function sessionCards(box, sessions, ctx, empty) {
  syncList(box, sessions, {
    empty,
    build: (s) => {
      const n = el('a', { class: 'scard', href: `#/session/${s.id}` });
      n.innerHTML = `<div class="scard-ic">${icon('msg', 17)}</div><div class="scard-main"><h4></h4><p></p></div><button class="icon-btn sm danger" data-sact="delete" data-sid="${s.id}" title="Delete session">${icon('trash', 14)}</button>`;
      return n;
    },
    patch: (n, s) => {
      setText(n.querySelector('h4'), s.name);
      const proj = s.project_id ? ctx.project(s.project_id)?.name : null;
      setText(n.querySelector('p'), [ctx.hideProject ? '' : proj, plural(s.doc_ids.length, 'doc'), plural(Math.floor((s.message_count || 0) / 2), 'question'), timeAgo(s.updated_at)].filter(Boolean).join(' · '));
    },
  });
}

const dropBox = (id, text, sub) => `<div class="dropzone wide" data-drop="${id}" tabindex="0" role="button">
  <div class="dz-icon">${icon('upload', 22)}</div><div><b>${text}</b><span>${sub}</span></div></div>`;
const section = (title, body, action = '') => `<section class="psec"><div class="psec-head"><h2>${title}</h2><span class="spacer"></span>${action}</div>${body}</section>`;
const emptyMsg = (ic, t) => `${icon(ic, 26)}<p>${t}</p>`;

// ── pages: each returns {html, update(root)} ──────────────────
export const pages = {
  home(ctx) {
    const h = new Date().getHours();
    const hello = h < 12 ? 'Good morning' : h < 18 ? 'Good afternoon' : 'Good evening';
    const panel = (title, ic, list, more) => `<section class="panel"><header><span>${icon(ic, 16)}</span><h2>${title}</h2>${more ? `<a href="${more}">View all</a>` : ''}</header>${list}</section>`;
    return {
      title: 'Home',
      html: `
        <div class="home-top">
          <h1>${hello}</h1><p>Ask a question and get an answer from your documents, with the exact page it came from.</p>
          <form class="askbar" data-askbar>
            <div class="ask-row">${icon('sparkle', 19)}<input name="q" maxlength="2000" autocomplete="off" aria-label="Ask your documents"><button class="ask-send" title="Ask">${icon('send', 17)}</button></div>
            <label class="ask-scope">${icon('book', 13)} Ask in <select name="scope" aria-label="Where to look"></select></label>
          </form>
        </div>
        <div class="quick">
          <button data-go="upload"><span>${icon('upload', 18)}</span><b>Upload documents</b><em data-stat="docs"></em></button>
          <button data-go="new-project"><span>${icon('layers', 18)}</span><b>New project</b><em data-stat="projects"></em></button>
          <button data-go="new-session"><span>${icon('msg', 18)}</span><b>New session</b><em data-stat="sessions"></em></button>
        </div>
        <div class="home-cols">
          ${panel('Recent sessions', 'history', '<div class="rows" data-list="sessions"></div>')}
          ${panel('Projects', 'layers', '<div class="rows" data-list="projects"></div>', '#/projects')}
        </div>
        ${panel('Recent documents', 'book', '<div class="dcards four" data-list="docs"></div>', '#/documents')}`,
      update(root) {
        const s = ctx.state;
        const ready = s.docs.filter((d) => d.status === 'ready');
        const opt = (v, t) => `<option value="${v}">${esc(t)}</option>`;
        const global = ready.filter((d) => !d.project_id);
        const html = (global.length ? opt('global', `all global documents (${global.length})`) : '')
          + s.projects.filter((x) => ready.some((d) => d.project_id === x.id)).map((x) => opt(`p:${x.id}`, `project ${x.name}`)).join('')
          + (ready.length ? `<optgroup label="One document">${ready.map((d) => opt(`d:${d.id}`, d.filename)).join('')}</optgroup>` : '');
        const sel = root.querySelector('[name=scope]');
        const cur = sel.value;
        if (sel._html !== html) { setHTML(sel, html); if ([...sel.options].some((o) => o.value === cur)) sel.value = cur; }
        root.querySelector('.ask-scope').hidden = !ready.length;
        ctx.typeHint(root.querySelector('[name=q]'), ready.map((d) => d.profile?.title || d.filename.replace(/\.[^.]+$/, '')));
        const pagesN = ready.filter((d) => !isRecording(d)).reduce((a, d) => a + (d.page_count || 0), 0);
        setText(root.querySelector('[data-stat=docs]'), `${plural(s.docs.length, 'document')}, ${plural(pagesN, 'page')}`);
        setText(root.querySelector('[data-stat=projects]'), plural(s.projects.length, 'project'));
        setText(root.querySelector('[data-stat=sessions]'), plural(s.sessions.length, 'session'));
        sessionCards(root.querySelector('[data-list=sessions]'), s.sessions.slice(0, 5), ctx, emptyMsg('msg', 'Your conversations will appear here.'));
        projectRows(root.querySelector('[data-list=projects]'), s.projects.slice(0, 5), emptyMsg('layers', 'Group sessions and documents into a project.'));
        docCards(root.querySelector('[data-list=docs]'), s.docs.slice(0, 4), ctx, emptyMsg('book', 'Drop a file anywhere to upload it.'));
      },
    };
  },

  projects(ctx) {
    return {
      title: 'Projects',
      html: `<div class="page-head"><div><h1>Projects</h1><p class="muted">Each project has its own sessions and documents. Sessions inside it can also use global documents.</p></div>
        <button class="btn primary" data-go="new-project">${icon('plus')} New project</button></div><div class="pcards" data-list="projects"></div>`,
      update(root) { projectCards(root.querySelector('[data-list=projects]'), ctx.state.projects, emptyMsg('layers', 'No projects yet. Create one to get started.')); },
    };
  },

  project(ctx, id) {
    const pctx = { ...ctx, hideProject: true };
    return {
      title: 'Project',
      html: `
        <a class="back" href="#/projects">${icon('chevL', 14)} Projects</a>
        <div class="page-head project-head"><div class="pcard-ic big">${icon('layers', 26)}</div><div class="grow"><h1 data-f="name"></h1><p class="muted" data-f="desc"></p></div>
          <button class="icon-btn" data-go="edit-project" title="Edit project">${icon('edit', 16)}</button>
          <button class="icon-btn danger" data-go="delete-project" title="Delete project">${icon('trash', 16)}</button>
          <button class="btn primary" data-go="new-session">${icon('plus')} New session</button></div>
        ${section('Sessions <em data-f="ns"></em>', '<div class="scards" data-list="sessions"></div>')}
        ${section('Project documents <em data-f="nd"></em>', `${dropBox('project', 'Add documents to this project', 'Only sessions in this project can use them')}<div class="dcards" data-list="docs"></div>`)}
        ${section('Global documents <em data-f="ng"></em>', `<p class="muted note">Shared by every project. You can attach these to this project's sessions too.</p><div class="dcards" data-list="global"></div>`, `<button class="btn ghost sm" data-go="upload-global">${icon('upload', 13)} Upload to global</button>`)}`,
      update(root) {
        const p = ctx.project(id);
        if (!p) return;
        root.style.setProperty('--pc', `var(--pc${p.color})`);
        const s = ctx.state;
        const sessions = s.sessions.filter((x) => x.project_id === id);
        const docs = s.docs.filter((x) => x.project_id === id);
        const global = s.docs.filter((x) => !x.project_id);
        setText(root.querySelector('[data-f=name]'), p.name);
        setText(root.querySelector('[data-f=desc]'), p.description || 'No description');
        setText(root.querySelector('[data-f=ns]'), String(sessions.length));
        setText(root.querySelector('[data-f=nd]'), String(docs.length));
        setText(root.querySelector('[data-f=ng]'), String(global.length));
        sessionCards(root.querySelector('[data-list=sessions]'), sessions, pctx, emptyMsg('msg', 'No sessions in this project yet.'));
        docCards(root.querySelector('[data-list=docs]'), docs, ctx, emptyMsg('book', 'No project documents yet.'));
        docCards(root.querySelector('[data-list=global]'), global, ctx, emptyMsg('globe', 'No global documents.'));
      },
    };
  },

  documents(ctx) {
    return {
      title: 'Documents',
      html: `
        <div class="page-head"><div><h1>Documents</h1><p class="muted">Everything you have uploaded, global and per project.</p></div></div>
        <div class="doc-tools">
          <div class="search"><svg class="i" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg><input data-search placeholder="Search documents"></div>
          <label class="extra">Show <select data-filter></select></label>
          <label class="extra">Upload to <select data-dest></select></label></div>
        ${dropBox('documents', 'Drop files here or click to upload', 'PDF, EPUB, TXT, images up to 200 MB · video and audio up to 1 GB')}
        <div class="seg" role="group" aria-label="View"><button data-docview="cards">${icon('grid', 14)} Cards</button><button data-docview="map">${icon('layers', 14)} Page map</button></div>
        <div class="pmap hidden" data-map></div>
        <div class="dcards" data-list="docs"></div>`,
      update(root) {
        const s = ctx.state;
        const map = s.docView === 'map';
        root.querySelectorAll('[data-docview]').forEach((b) => b.classList.toggle('active', (b.dataset.docview === 'map') === map));
        const opts = s.projects.map((p) => `<option value="${p.id}">${esc(p.name)}</option>`).join('');
        for (const [sel, first] of [['[data-filter]', '<option value="all">All documents</option><option value="global">Global only</option>'], ['[data-dest]', '<option value="">Global library</option>']]) {
          const n = root.querySelector(sel);
          const cur = n.value;
          if (n._html !== first + opts) { setHTML(n, first + opts); if ([...n.options].some((o) => o.value === cur)) n.value = cur; }
        }
        const f = root.querySelector('[data-filter]').value;
        const q = root.querySelector('[data-search]').value.trim().toLowerCase();
        const docs = s.docs.filter((d) => (f === 'all' || (f === 'global' ? !d.project_id : d.project_id === f)) && (!q || d.filename.toLowerCase().includes(q)));
        const box = root.querySelector('[data-list=docs]');
        const host = root.querySelector('[data-map]');
        host.classList.toggle('hidden', !map);
        box.classList.toggle('hidden', map);
        if (map) {
          host._map = host._map || new PageMap(host, { onOpen: ctx.openDoc });
          // project documents share the project colour; each global document keeps a colour of its own
          host._map.setDocs(docs.filter((d) => d.kind !== 'audio'), (d) => `--pc${d.project_id ? ctx.project(d.project_id)?.color ?? 0 : (s.docs.length - 1 - s.docs.indexOf(d)) % 8}`);
        }
        const filtered = q || f !== 'all';
        if (box._f !== filtered) { box._f = filtered; box.querySelector('.list-empty')?.remove(); }
        docCards(box, docs, ctx, emptyMsg('book', filtered ? 'No documents match.' : 'No documents yet.'));
      },
    };
  },
};
