// Minimal, safe markdown renderer (input is escaped before any markup is added).
// Supports headings, paragraphs, bold/italic, inline code, code fences, lists (nested),
// blockquotes, tables, hr, links, plus ASK AI extras: [S1] citations and [Page N] markers.
import { esc } from './ui.js';

const LIST_RE = /^(\s*)([-*+•]|\d+[.)])\s+(.*)$/;
const FENCE_RE = /^\s*```/;
const HR_RE = /^\s*(-{3,}|\*{3,}|_{3,})\s*$/;
const TABLE_SEP_RE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

const indentOf = (l) => l.match(/^\s*/)[0].replace(/\t/g, '    ').length;

export function inline(s) {
  const codes = [];
  s = String(s).replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s);
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/__([^_]+?)__/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\w])\*(?!\s)([^*]+?)\*(?!\w)/g, '$1<em>$2</em>');
  s = s.replace(/(^|[^\w])_(?!\s)([^_]+?)_(?!\w)/g, '$1<em>$2</em>');
  s = s.replace(/~~([^~]+)~~/g, '<del>$1</del>');
  s = s.replace(/\[((?:S|E)\d+(?:\.\d+)?)\]/g, '<button class="cite" data-cite="$1" type="button">$1</button>');
  s = s.replace(/\[Page (\d+)\]/g, '<span class="page-mark">Page $1</span>');
  s = s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${esc(codes[+i])}</code>`);
  return s;
}

const splitRow = (l) => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());

function isBlockStart(line, next) {
  return FENCE_RE.test(line) || /^#{1,6}\s/.test(line) || LIST_RE.test(line) || /^\s*>/.test(line)
    || HR_RE.test(line) || (line.includes('|') && next !== undefined && TABLE_SEP_RE.test(next));
}

function parseList(lines, i, base) {
  const ordered = /\d/.test(lines[i].match(LIST_RE)[2]);
  const items = [];
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) {
      if (i + 1 < lines.length && LIST_RE.test(lines[i + 1]) && indentOf(lines[i + 1]) >= base) { i++; continue; }
      break;
    }
    const m = l.match(LIST_RE);
    const ind = indentOf(l);
    if (m && ind >= base && ind <= base + 1) { items.push({ text: m[3], children: '' }); i++; continue; }
    if (m && ind > base + 1 && items.length) {
      const [sub, ni] = parseList(lines, i, ind);
      items[items.length - 1].children += sub;
      i = ni;
      continue;
    }
    if (!m && ind > base && items.length) { items[items.length - 1].text += `\n${l.trim()}`; i++; continue; }
    break;
  }
  const tag = ordered ? 'ol' : 'ul';
  const html = `<${tag}>${items.map((it) => `<li>${it.text.split('\n').map(inline).join('<br>')}${it.children}</li>`).join('')}</${tag}>`;
  return [html, i];
}

export function md(src) {
  if (!src) return '';
  const lines = String(src).replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (FENCE_RE.test(l)) {
      const buf = [];
      i++;
      while (i < lines.length && !FENCE_RE.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push(`<pre><code>${esc(buf.join('\n'))}</code></pre>`);
      continue;
    }
    if (!l.trim()) { i++; continue; }
    let m;
    if ((m = l.match(/^\s*(#{1,6})\s+(.*?)\s*#*\s*$/))) {
      const n = Math.min(6, m[1].length + 1); // demote: h1 in an answer looks shouty
      out.push(`<h${n}>${inline(m[2])}</h${n}>`);
      i++;
      continue;
    }
    if (HR_RE.test(l)) { out.push('<hr>'); i++; continue; }
    if (l.includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1])) {
      const head = splitRow(l);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) rows.push(splitRow(lines[i++]));
      out.push(`<div class="table-wrap"><table><thead><tr>${head.map((h) => `<th>${inline(h)}</th>`).join('')}</tr></thead><tbody>${rows
        .map((r) => `<tr>${head.map((_, k) => `<td>${inline(r[k] ?? '')}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`);
      continue;
    }
    if (/^\s*>/.test(l)) {
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''));
      out.push(`<blockquote>${md(buf.join('\n'))}</blockquote>`);
      continue;
    }
    if (LIST_RE.test(l)) {
      const [html, ni] = parseList(lines, i, indentOf(l));
      out.push(html);
      i = ni;
      continue;
    }
    const buf = [];
    while (i < lines.length && lines[i].trim() && !(buf.length && isBlockStart(lines[i], lines[i + 1]))) buf.push(lines[i++]);
    out.push(`<p>${buf.map((b) => inline(b.trim())).join('<br>')}</p>`);
  }
  return out.join('\n');
}
