// Shared helpers for every mode: DOM, API calls (token, session, CSRF), sign-in, tabs, charts.
'use strict';
const $ = id => document.getElementById(id);
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; }

const RAG = { me: null, csrf: null, modes: {}, started: new Set() };

let token = '';
try { token = localStorage.getItem('rag_token') || ''; } catch {}

async function api(path, opts = {}) {
  opts.headers = {...(opts.headers || {}), ...(token ? {Authorization: 'Bearer ' + token} : {})};
  const write = opts.method && !['GET', 'HEAD'].includes(opts.method.toUpperCase());
  if (write && RAG.csrf) opts.headers['X-CSRF-Token'] = RAG.csrf;
  let res = await fetch(path, opts);
  if (res.status === 401) {
    let body = {};
    try { body = await res.clone().json(); } catch {}
    if (body.login) { showLogin(body.setup_needed); throw new Error('sign in first'); }
    token = prompt('Access token (auth_token in config.yaml):') || '';
    try { localStorage.setItem('rag_token', token); } catch {}
    opts.headers.Authorization = 'Bearer ' + token;
    res = await fetch(path, opts);
  }
  return res;
}
async function apiJson(path, opts = {}) {
  if (opts.body && typeof opts.body !== 'string' && !(opts.body instanceof FormData)) {
    opts.body = JSON.stringify(opts.body);
    opts.headers = {...(opts.headers || {}), 'Content-Type': 'application/json'};
  }
  const res = await api(path, opts);
  let data = null;
  try { data = await res.json(); } catch {}
  if (!res.ok) throw new Error((data && (data.error || data.detail)) || ('HTTP ' + res.status));
  return data;
}
// Read an NDJSON stream, calling onEvent(obj) for each line.
async function streamJson(path, body, onEvent) {
  const res = await api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!res.ok || !res.body) { let e = {}; try { e = await res.json(); } catch {} throw new Error(e.error || e.detail || ('HTTP ' + res.status)); }
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
      if (line) onEvent(JSON.parse(line));
    }
  }
  if (buf.trim()) onEvent(JSON.parse(buf));
}

// ---------- sign in ----------
function showLogin(setupNeeded) {
  $('login').hidden = false;
  $('loginNote').textContent = setupNeeded
    ? 'No users yet. Create the first admin on the server: python -m rag users add <name> --admin'
    : 'This knowledge base is access-controlled.';
  $('lUser').focus();
}
$('loginForm').onsubmit = async e => {
  e.preventDefault(); $('loginErr').textContent = '';
  try {
    const res = await fetch('/api/login', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({user: $('lUser').value, password: $('lPass').value})});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'sign-in failed');
    $('lPass').value = ''; $('login').hidden = true;
    await whoAmI(); location.reload();
  } catch (err) { $('loginErr').textContent = err.message; }
};
async function whoAmI() {
  try {
    const res = await fetch('/api/me', {headers: token ? {Authorization: 'Bearer ' + token} : {}});
    if (res.status === 401) { const b = await res.json().catch(() => ({})); if (b.login) showLogin(b.setup_needed); return null; }
    RAG.me = await res.json(); RAG.csrf = RAG.me.csrf;
    const who = $('who'); who.textContent = '';
    if (RAG.me.access_control) {
      who.append(el('span', '', RAG.me.user + (RAG.me.admin ? ' (admin)' : '') + (RAG.me.groups.length ? ' · ' + RAG.me.groups.join(', ') : '')));
      const out = el('button', '', 'Sign out'); out.type = 'button';
      out.onclick = async () => { await api('/api/logout', {method: 'POST'}); location.reload(); };
      who.append(out);
    }
    return RAG.me;
  } catch { return null; }
}

// ---------- tabs ----------
function registerMode(name, def) { RAG.modes[name] = def; }
function buildTabs() {
  const tabs = $('tabs'); tabs.textContent = '';
  const avail = new Set((RAG.me && RAG.me.modes) || ['ask']);
  for (const sec of document.querySelectorAll('section.mode')) {
    const name = sec.id.slice(5);
    if (!avail.has(name) || (name === 'admin' && !(RAG.me && RAG.me.admin))) continue;
    const b = el('button', '', sec.dataset.title); b.type = 'button'; b.dataset.mode = name;
    b.onclick = () => { location.hash = name; };
    tabs.append(b);
  }
  if (tabs.children.length <= 1) tabs.hidden = true;
}
function showMode() {
  let name = (location.hash || '#ask').slice(1);
  if (!document.querySelector(`#tabs button[data-mode="${name}"]`)) name = 'ask';
  for (const sec of document.querySelectorAll('section.mode')) sec.hidden = sec.id !== 'mode-' + name;
  for (const b of document.querySelectorAll('#tabs button')) b.classList.toggle('on', b.dataset.mode === name);
  const def = RAG.modes[name];
  if (def && !RAG.started.has(name)) { RAG.started.add(name); def.init($('mode-' + name)); }
  if (def && def.show) def.show();
}
window.addEventListener('hashchange', showMode);

// ---------- small renderers shared by modes ----------
function table(columns, rows, opts = {}) {
  const t = el('table', 'data'), head = el('tr');
  for (const c of columns) head.append(el('th', typeof c === 'object' && c.num ? 'num' : '', typeof c === 'object' ? c.label : c));
  t.append(el('thead')); t.tHead.append(head);
  const tb = el('tbody');
  rows.forEach((r, i) => {
    const tr = el('tr', opts.highlight && opts.highlight.has(i) ? 'hl' : '');
    r.forEach((v, j) => {
      const c = columns[j], td = el('td', typeof c === 'object' && c.num ? 'num' : '');
      if (v instanceof Node) td.append(v); else td.textContent = v == null ? '' : String(v);
      tr.append(td);
    });
    tb.append(tr);
  });
  t.append(tb);
  const wrap = el('div', 'scroll'); wrap.append(t); return wrap;
}
// Minimal SVG charts (no third-party code): bar for categories, line for ordered x.
function chart(spec) {
  const W = spec.width || 640, H = spec.height || 240, P = {l: 48, r: 12, t: 12, b: 42};
  const xs = spec.x, ys = spec.y.map(Number), max = Math.max(0, ...ys.filter(Number.isFinite)) || 1;
  const min = Math.min(0, ...ys.filter(Number.isFinite));
  const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('class', 'chart'); svg.setAttribute('width', '100%');
  svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', spec.title || 'chart');
  const add = (tag, attrs, text) => { const n = document.createElementNS(ns, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text != null) n.textContent = text; svg.append(n); return n; };
  const iw = W - P.l - P.r, ih = H - P.t - P.b, y = v => P.t + ih - (v - min) / (max - min || 1) * ih;
  add('line', {x1: P.l, y1: y(0), x2: W - P.r, y2: y(0), class: 'axis'});
  for (const f of [0, 0.5, 1]) { const v = min + (max - min) * f; add('text', {x: P.l - 6, y: y(v) + 4, 'text-anchor': 'end'}, Number(v.toPrecision(3)).toLocaleString()); }
  const n = xs.length, step = iw / Math.max(n, 1), every = Math.ceil(n / 12);
  if (spec.type === 'line') {
    const pts = ys.map((v, i) => `${P.l + step * (i + 0.5)},${y(Number.isFinite(v) ? v : 0)}`).join(' ');
    add('polyline', {points: pts, class: 'series'});
  } else {
    ys.forEach((v, i) => { const h = Math.abs(y(v) - y(0)); add('rect', {x: P.l + step * i + step * 0.15, y: Math.min(y(v), y(0)), width: step * 0.7, height: h, class: 'bar'}).append(Object.assign(document.createElementNS(ns, 'title'), {textContent: `${xs[i]}: ${v}`})); });
  }
  xs.forEach((x, i) => { if (i % every === 0) add('text', {x: P.l + step * (i + 0.5), y: H - P.b + 16, 'text-anchor': 'middle'}, String(x).slice(0, 14)); });
  return svg;
}
function fmtMs(ms) { return ms == null ? '' : ms >= 1000 ? (ms / 1000).toFixed(1) + ' s' : Math.round(ms) + ' ms'; }
function pct(x) { return x == null ? '–' : (100 * x).toFixed(1) + '%'; }

// Thumbs up/down under an answer; joins the query log through the trace id.
function addFeedback(box, traceId) {
  const row = el('div', 'row feedback'), up = el('button', '', '👍'), down = el('button', '', '👎'), note = el('span', 'muted');
  up.type = down.type = 'button'; up.title = 'Good answer'; down.title = 'Bad answer';
  const send = async (thumb) => {
    let comment = '';
    if (thumb < 0) comment = prompt('What was wrong? (optional)') || '';
    try { await apiJson('/api/feedback', {method: 'POST', body: {trace_id: traceId, thumb, comment}}); note.textContent = 'Thanks.'; up.disabled = down.disabled = true; }
    catch (e) { note.textContent = e.message; }
  };
  up.onclick = () => send(1); down.onclick = () => send(-1);
  row.append(up, down, note); box.append(row);
}

// ---------- citations + source viewer ----------
// Append `text` to `parent`, wrapping every occurrence of any quote in <mark>. DOM nodes only.
function highlightInto(parent, text, quotes) {
  const qs = quotes.filter(q => q && q.length > 3);
  let i = 0;
  while (i < text.length) {
    let best = -1, len = 0;
    for (const q of qs) { const k = text.indexOf(q, i); if (k >= 0 && (best < 0 || k < best)) { best = k; len = q.length; } }
    if (best < 0) { parent.append(text.slice(i)); break; }
    if (best > i) parent.append(text.slice(i, best));
    parent.append(el('mark', '', text.slice(best, best + len)));
    i = best + len;
  }
}
async function openSource(path, quotes = [], title = '') {
  $('viewer').hidden = false; $('vTitle').textContent = title || path.split('/').pop(); $('vInfo').textContent = ' loading…';
  const body = $('vBody'); body.textContent = '';
  try {
    const d = await apiJson('/api/source?path=' + encodeURIComponent(path));
    $('vInfo').textContent = ` · ${d.chunks.length} part${d.chunks.length === 1 ? '' : 's'}` + (quotes.length ? ' · cited passages highlighted' : '');
    for (const c of d.chunks) {
      if (c.heading) body.append(el('span', 'chunkhead', c.heading));
      const block = el('div'); highlightInto(block, c.text, quotes); body.append(block);
    }
    const first = body.querySelector('mark'); if (first) first.scrollIntoView({block: 'center'});
  } catch (e) { $('vInfo').textContent = ' ' + e.message; }
}
$('vClose').onclick = () => { $('viewer').hidden = true; };
$('viewer').onclick = e => { if (e.target === $('viewer')) $('viewer').hidden = true; };
document.addEventListener('keydown', e => { if (e.key === 'Escape') $('viewer').hidden = true; });

function renderCitations(box, cit, sources) {
  if (!cit || !cit.items) return;
  const ok = cit.items.filter(x => x.status === 'verified').length;
  const sum = el('span', 'citesum ' + (cit.items.length && ok === cit.items.length ? 'ok' : ok ? 'warn' : 'bad'));
  sum.textContent = cit.items.length
    ? `Citations: ${ok} of ${cit.items.length} verified by an exact quote` + (cit.uncited ? ` · ${cit.uncited} sentence${cit.uncited > 1 ? 's' : ''} without a citation` : '')
    : `${cit.uncited} sentence${cit.uncited > 1 ? 's' : ''} without a citation`;
  box.append(sum);
  if (!cit.items.length) return;
  const d = el('details'); d.append(el('summary', '', 'Quotes behind each citation'));
  const ul = el('ul', 'citelist');
  for (const x of cit.items) {
    const li = el('li'), where = [x.name, x.page ? 'p. ' + x.page : '', x.lines ? `lines ${x.lines[0]}–${x.lines[1]}` : ''].filter(Boolean).join(' · ');
    li.append(el('b', '', `[${x.n}] `), el('span', 'pill ' + (x.status === 'verified' ? 'ok' : x.status === 'weak' ? 'warn' : 'bad'), x.status), ' ', where || '');
    if (x.quote) {
      const q = el('div', 'quote', '“' + x.quote + '”'); li.append(q);
      if (x.path) { const b = el('button', '', 'Open'); b.type = 'button'; b.onclick = () => openSource(x.path, [x.quote], x.name); li.append(b); }
    }
    ul.append(li);
  }
  d.append(ul); box.append(d);
}

// ---------- tables and images in sources ----------
const ASSET = /\[asset ([0-9a-f]{24})\]/;
function cleanHeading(h) { return (h || '').replace(ASSET, '').trim(); }
async function thumb(path, id) {
  const img = el('img'); img.alt = 'image from the document'; img.className = 'thumb';
  try {
    const res = await api(`/api/asset?path=${encodeURIComponent(path)}&id=${id}`);
    if (res.ok) img.src = URL.createObjectURL(await res.blob());
  } catch {}
  return img;
}
// Turn a table chunk ("| a | b |" markdown, or "col=val | col=val" rows) into an HTML table; null if not a table.
function tableFromText(text) {
  const lines = text.split('\n').map(l => l.trim()).filter(Boolean);
  const md = lines.filter(l => l.startsWith('|') && l.endsWith('|'));
  if (md.length >= 2) {
    const cells = l => l.slice(1, -1).split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
    const head = cells(md[0]), body = md.slice(1).filter(l => !/^\|[\s:|-]+\|$/.test(l)).map(cells);
    return table(head, body.slice(0, 50));
  }
  const kv = lines.filter(l => /^[^=|]{1,60}=/.test(l));
  if (kv.length >= 1) {
    const rows = kv.map(l => Object.fromEntries(l.split(' | ').map(p => { const i = p.indexOf('='); return [p.slice(0, i), p.slice(i + 1)]; })));
    const cols = [...new Set(rows.flatMap(r => Object.keys(r)))].slice(0, 12);
    return table(cols, rows.slice(0, 50).map(r => cols.map(c => r[c] ?? '')));
  }
  return null;
}
async function sourceExtras(li, s) {
  const m = ASSET.exec(s.heading || '');
  if (m && !s.web) {
    li.append(await thumb(s.path, m[1]));
    if (/AI-generated description/.test(s.preview)) li.append(el('span', 'tag', 'AI-generated description'));
  } else if (/^table \d+/.test(s.heading || '')) {
    const t = tableFromText(s.preview); if (t) li.append(t);
  }
}
