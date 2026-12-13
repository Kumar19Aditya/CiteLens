// REST + SSE client for the ASK AI backend.
const ROOT = (window.ASK_AI_API || '').replace(/\/$/, '');
const BASE = `${ROOT}/api/v1`;

async function req(method, path, body) {
  const opts = { method, headers: {} };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch(BASE + path, opts);
  } catch {
    throw new Error('Cannot reach the server. Is the backend running?');
  }
  if (!r.ok) {
    let detail;
    try { detail = (await r.json()).detail; } catch { /* not json */ }
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join('; ');
    throw new Error(detail || `${r.status} ${r.statusText}`);
  }
  return r.status === 204 ? null : r.json();
}

const q = (o) => {
  const s = new URLSearchParams(Object.entries(o).filter(([, v]) => v !== undefined && v !== null)).toString();
  return s ? `?${s}` : '';
};

export const api = {
  health: () => fetch(`${ROOT}/health`).then((r) => r.json()),

  // documents
  listDocs: () => req('GET', '/documents?limit=500'),
  getDoc: (id) => req('GET', `/documents/${id}`),
  deleteDoc: (id) => req('DELETE', `/documents/${id}`),
  reprocess: (id) => req('POST', `/documents/${id}/reprocess`),
  getPage: (id, n) => req('GET', `/documents/${id}/pages/${n}`),
  pageChunks: (id, n) => req('GET', `/documents/${id}/pages/${n}/chunks`),
  pageImageUrl: (id, n) => `${BASE}/documents/${id}/pages/${n}/image`,
  annotatedUrl: (id, n, question, chunkIds) => `${BASE}/documents/${id}/pages/${n}/annotated${q({ question, chunk_ids: chunkIds?.length ? chunkIds.join(',') : undefined })}`,
  imageUrl: (iid) => `${BASE}/images/${iid}`,
  mediaUrl: (id) => `${BASE}/documents/${id}/media`,
  transcript: (id) => req('GET', `/documents/${id}/transcript`),
  fileUrl: (id) => `${BASE}/documents/${id}/file`,

  cancelDoc: (id) => req('POST', `/documents/${id}/cancel`),
  moveDoc: (id, project_id) => req('PATCH', `/documents/${id}`, { project_id }),

  /** Returns {promise, abort} so an upload can be cancelled. */
  upload(file, { onProgress, projectId, force } = {}) {
    const xhr = new XMLHttpRequest();
    const promise = new Promise((resolve, reject) => {
      xhr.open('POST', `${BASE}/documents${q({ force: force || undefined, project_id: projectId || undefined })}`);
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      xhr.onload = () => {
        let data = null;
        try { data = JSON.parse(xhr.responseText); } catch { /* ignore */ }
        if (xhr.status >= 200 && xhr.status < 300) resolve(data);
        else reject(new Error((data && data.detail) || `Upload failed (${xhr.status})`));
      };
      xhr.onerror = () => reject(new Error('Upload failed: network error'));
      xhr.onabort = () => reject(new Error('Upload cancelled'));
      const fd = new FormData();
      fd.append('file', file);
      xhr.send(fd);
    });
    return { promise, abort: () => xhr.abort() };
  },

  // projects
  listProjects: () => req('GET', '/projects'),
  createProject: (body) => req('POST', '/projects', body),
  updateProject: (id, patch) => req('PATCH', `/projects/${id}`, patch),
  deleteProject: (id, deleteContents) => req('DELETE', `/projects/${id}?delete_contents=${!!deleteContents}`),

  // sessions
  listSessions: () => req('GET', '/sessions?limit=500'),
  createSession: (name, doc_ids = [], project_id = null) => req('POST', '/sessions', { name, doc_ids, project_id }),
  getSession: (id) => req('GET', `/sessions/${id}`),
  updateSession: (id, patch) => req('PATCH', `/sessions/${id}`, patch),
  addDocs: (id, doc_ids) => req('POST', `/sessions/${id}/documents`, { doc_ids }),
  removeDoc: (id, docId) => req('DELETE', `/sessions/${id}/documents/${docId}`),
  deleteSession: (id) => req('DELETE', `/sessions/${id}`),
  messages: (id) => req('GET', `/sessions/${id}/messages?limit=1000`),
  clearMessages: (id) => req('DELETE', `/sessions/${id}/messages`),

  stopChat: (id) => req('POST', `/sessions/${id}/chat/stop`),

  /** POST a question and stream agent events. onEvent(name, data) for step/route/progress/final/error. */
  async chatStream(sessionId, body, onEvent, signal) {
    let r;
    try {
      r = await fetch(`${BASE}/sessions/${sessionId}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify(body),
        signal,
      });
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      throw new Error('Cannot reach the server. Is the backend running?');
    }
    if (!r.ok || !r.body) {
      let detail;
      try { detail = (await r.json()).detail; } catch { /* ignore */ }
      throw new Error(detail || `Request failed (${r.status})`);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    const sep = /\r?\n\r?\n/;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let m;
      while ((m = sep.exec(buf))) {
        const raw = buf.slice(0, m.index);
        buf = buf.slice(m.index + m[0].length);
        let event = 'message';
        const data = [];
        for (const line of raw.split(/\r?\n/)) {
          if (!line || line.startsWith(':')) continue;
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
        }
        if (data.length) {
          let parsed;
          try { parsed = JSON.parse(data.join('\n')); } catch { parsed = { raw: data.join('\n') }; }
          onEvent(event, parsed);
        }
      }
    }
  },
};
