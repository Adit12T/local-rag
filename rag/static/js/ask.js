// Ask mode: document Q&A chat (the original UI).
function reset() { history = []; conversationId = null; $('chats').value = ''; $('del').hidden = true; chat.textContent = ''; const h = el('p', 'hint', HINT); h.style.whiteSpace = 'pre-line'; chat.append(h); }

const chat = $('chat');
let history = [], conversationId = null;
const HINT = 'Ask anything about the files in your allowed folders, or upload documents and chat with them.\n' +
  'Drop files here or use Documents. Edits, new files and deletions are picked up automatically.';
let docs = [], selected = new Set(), docInfo = {uploads: false, extensions: [], max_mb: 20};
reset();

function fill(select, values, label, show) {
  const have = [...select.options].slice(1).map(o => o.value).join('|');
  if (have === values.join('|')) return;
  const current = select.value; select.textContent = '';
  select.append(new Option(label, ''));
  for (const v of values) select.append(new Option(show(v), v));
  select.value = values.includes(current) ? current : '';
}

let lastFiles = -1;
async function refresh() {
  try {
    const s = await (await api('/api/status')).json();
    const stat = $('stat'); stat.textContent = '';
    stat.append(el('span', 'dot' + (s.busy ? ' busy' : '')),
      `${s.files} files · ${s.chunks} chunks · ${s.mode}${s.reranker ? ' + rerank' : ''}` + (s.busy ? ' · indexing…' : ''));
    if (s.files !== lastFiles) { lastFiles = s.files; loadDocs(); }
    const failed = s.events.filter(e => e.action === 'error').length;
    if (failed) stat.append(el('span', 'err', ` · ${failed} file${failed > 1 ? 's' : ''} failed to index, see Activity`));
    fill($('fRoot'), s.paths, 'All folders', p => p.split(/[\\/]/).filter(Boolean).pop());
    fill($('fExt'), s.extensions, 'All types', e => e);
    const act = $('activity'); act.textContent = '';
    act.append(el('div', '', 'Allowed paths: ' + s.paths.join(', ')));
    if (!s.events.length) act.append(el('div', '', 'No changes yet.'));
    for (const e of s.events) {
      const row = el('div'); row.append(el('b', '', new Date(e.time * 1000).toLocaleTimeString() + ' ' + e.action + ' '),
        e.path + (e.detail ? ' — ' + e.detail : '')); act.append(row);
    }
  } catch { $('stat').textContent = 'server not reachable'; }
}
setInterval(refresh, 4000); refresh();
$('actBtn').onclick = () => $('activity').classList.toggle('open');
$('rescan').onclick = async () => { await api('/api/rescan', {method:'POST'}); refresh(); };
$('clear').onclick = reset;

// ---------- documents: upload, pick, chat with the selected ones ----------
function fmtSize(n) { return n > 1048576 ? (n / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(n / 1024)) + ' KB'; }

async function loadDocs() {
  try {
    docInfo = await (await api('/api/documents')).json();
    docs = docInfo.documents;
    const known = new Set(docs.map(d => d.path));
    for (const p of [...selected]) if (!known.has(p)) selected.delete(p);
    $('upBtn').hidden = !docInfo.uploads;
    $('upFile').accept = docInfo.extensions.join(',');
    renderDocs(); renderScope();
  } catch {}
}

function renderDocs() {
  const list = $('docList'), find = $('docFind').value.trim().toLowerCase();
  list.textContent = '';
  const shown = docs.filter(d => !find || d.name.toLowerCase().includes(find) || d.folder.toLowerCase().includes(find));
  if (!docs.length) list.append(el('div', '', docInfo.uploads ? 'No documents yet. Upload some, or drop them anywhere on the page.' : 'No documents indexed yet.'));
  for (const d of shown.slice(0, 300)) {
    const row = el('label'), box = el('input');
    box.type = 'checkbox'; box.checked = selected.has(d.path);
    box.onchange = () => { box.checked ? selected.add(d.path) : selected.delete(d.path); renderScope(); };
    row.append(box, el('span', '', d.name), el('small', '', `${d.uploaded ? 'uploaded' : d.folder} · ${fmtSize(d.size)} · ${d.chunks} chunks`));
    if (d.uploaded) {
      const x = el('button', 'x', 'Delete'); x.type = 'button'; x.title = 'Delete this uploaded document';
      x.onclick = async e => {
        e.preventDefault();
        if (!confirm(`Delete ${d.name}? It is removed from the index and from rag_data/uploads.`)) return;
        await api('/api/documents?path=' + encodeURIComponent(d.path), {method: 'DELETE'});
        selected.delete(d.path); loadDocs(); refresh();
      };
      row.append(x);
    }
    list.append(row);
  }
  if (shown.length > 300) list.append(el('div', '', `…and ${shown.length - 300} more: type to find one.`));
}

function renderScope() {
  const scope = $('scope'); scope.textContent = '';
  const picked = docs.filter(d => selected.has(d.path));
  scope.classList.toggle('on', picked.length > 0);
  $('q').placeholder = picked.length ? `Ask about ${picked.length === 1 ? picked[0].name : picked.length + ' documents'}…` : 'Ask about your files…';
  $('fRoot').disabled = $('fExt').disabled = picked.length > 0;
  if (!picked.length) return;
  const names = picked.slice(0, 3).map(d => d.name).join(', ') + (picked.length > 3 ? ` +${picked.length - 3} more` : '');
  scope.append('Chatting with ', el('b', '', names));
  for (const [label, q] of [['Summarize', 'Summarize this document.'], ['Key points', 'What are the key points?']]) {
    const b = el('button', '', label); b.type = 'button';
    b.onclick = () => ask(picked.length > 1 && label === 'Summarize' ? 'Summarize these documents.' : q);
    scope.append(b);
  }
  const all = el('button', '', 'All files'); all.type = 'button'; all.title = 'Stop limiting the chat to these documents';
  all.onclick = () => { selected.clear(); renderDocs(); renderScope(); };
  scope.append(all);
}

async function upload(files) {
  if (!docInfo.uploads || !files.length) return;
  const form = new FormData();
  for (const f of [...files].slice(0, 10)) form.append('files', f);
  $('upNote').textContent = `Uploading and indexing ${Math.min(files.length, 10)} file${files.length > 1 ? 's' : ''}…`;
  $('upBtn').disabled = true;
  try {
    const res = await api('/api/documents', {method: 'POST', body: form});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.status);
    const ok = data.results.filter(r => r.path && r.chunks), bad = data.results.filter(r => !(r.path && r.chunks));
    if (ok.length) selected = new Set(ok.map(r => r.path));  // chat with what was just uploaded
    const lines = ok.map(r => `${r.name}: ${r.chunks} chunks`);
    lines.push(...bad.map(r => `${r.name}: ${r.detail || (r.status === 'skipped' ? 'could not be read' : 'no extractable text')}`));
    $('upNote').textContent = lines.join(' · ');
    chat.querySelector('.hint')?.remove();
    const note = el('div', 'msg bot', (ok.length ? `Ready: ${ok.map(r => r.name).join(', ')}. Ask me anything about ${ok.length > 1 ? 'them' : 'it'}.` : 'Nothing was added.')
      + (bad.length ? '\nNot added: ' + bad.map(r => r.name + ' (' + (r.detail || 'no extractable text') + ')').join(', ') : ''));
    chat.append(note); note.scrollIntoView({block: 'end'});
  } catch (e) {
    $('upNote').textContent = 'Upload failed: ' + e.message;
  } finally {
    $('upBtn').disabled = false; $('upFile').value = '';
    await loadDocs(); refresh();
  }
}

$('docBtn').onclick = () => { $('docs').classList.toggle('open'); loadDocs(); };
$('upBtn').onclick = () => $('upFile').click();
$('upFile').onchange = () => upload($('upFile').files);
$('docFind').oninput = renderDocs;
$('docNone').onclick = () => { selected.clear(); renderDocs(); renderScope(); };
let dragDepth = 0;
const isFileDrag = e => [...(e.dataTransfer?.types || [])].includes('Files');
document.addEventListener('dragenter', e => { if (isFileDrag(e) && docInfo.uploads) { dragDepth++; $('drop').classList.add('on'); } });
document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('drop').classList.remove('on'); } });
document.addEventListener('dragover', e => { if (isFileDrag(e)) e.preventDefault(); });
document.addEventListener('drop', e => {
  if (!isFileDrag(e)) return;
  e.preventDefault(); dragDepth = 0; $('drop').classList.remove('on');
  upload(e.dataTransfer.files);
});
loadDocs();

function addSources(bot, sources, abstain, citations) {
  if (!sources || !sources.length) return;
  const d = el('details'); d.append(el('summary', '', (abstain ? 'Closest matches' : 'Sources') + ` (${sources.length})`));
  const ul = el('ul');
  const quotes = n => ((citations && citations.items) || []).filter(x => x.n === n && x.quote).map(x => x.quote);
  for (const s of sources) {
    const li = el('li');
    const where = [s.page ? 'p. ' + s.page : '', s.lines ? `lines ${s.lines[0]}–${s.lines[1]}` : ''].filter(Boolean).join(' · ');
    const head = cleanHeading(s.heading);
    const b = el('b', '', `[${s.n}] ${s.name}${head && !s.web && !s.page ? ' › ' + head : ''}${where ? ' · ' + where : ''} `);
    if (s.web) b.append(el('span', 'tag', 'web'));
    if (s.expanded) b.append(el('span', 'tag', '+' + s.expanded + ' nearby'));
    if (s.refined) b.append(el('span', 'tag', 'trimmed ' + s.refined));
    const pre = el('pre'); highlightInto(pre, s.preview, quotes(s.n));
    li.append(b, ' ', s.web ? s.path : `${s.path} · score ${s.score}`, pre);
    if (!s.web && !abstain) { const o = el('button', '', 'Open'); o.type = 'button'; o.onclick = () => openSource(s.path, quotes(s.n), s.name); li.append(o); }
    sourceExtras(li, s);
    ul.append(li);
  }
  d.append(ul); bot.append(d);
}

function stepText(s) {
  switch (s.stage) {
    case 'route': return `Plan: ${s.route.replace('_', '-')}` + (s.sub_queries && s.sub_queries.length ? ` → ${s.sub_queries.map(q => '"' + q + '"').join(', ')}` : '') + (s.how === 'llm' ? '' : ` (${s.how})`);
    case 'grade': return `Search "${s.query}": ${s.grade} (best ${s.best}, ${s.found} found)`;
    case 'retry': return `Retry ${s.n}${s.hyde ? ' + HyDE' : ''}: ${s.queries.map(q => '"' + q + '"').join(', ')} → ${s.grade} (best ${s.best})`;
    case 'round': return `Round ${s.n}: missing ${s.missing || '?'} → "${s.query}", ${s.new_chunks} new`;
    case 'sufficient': return `Round ${s.n}: evidence is sufficient`;
    case 'refine': return `Trimmed ${s.dropped} irrelevant sentence group${s.dropped === 1 ? '' : 's'} (kept ${s.kept})`;
    case 'agent': return `Agent: first search was ${s.grade} — deciding what else to look up`;
    case 'tool': return s.tool === 'finish' ? `Agent finished${s.args && s.args.reason ? ': ' + s.args.reason : ''}`
      : `Tool ${s.n}: ${s.tool}(${Object.values(s.args || {}).join(', ')})${s.ok ? '' : ' — refused/failed'}${s.grade ? ' → ' + s.grade : ''}`;
    case 'agent_done': return `Agent: ${s.steps} step${s.steps === 1 ? '' : 's'}, ${s.evidence} source${s.evidence === 1 ? '' : 's'}, overall ${s.grade} (${s.reason})`;
    case 'recheck': return s.new_chunks ? `Self-check: searched for ${s.queries.length} unsupported statement${s.queries.length === 1 ? '' : 's'}, ${s.new_chunks} new source${s.new_chunks === 1 ? '' : 's'}` : 'Self-check: no further sources for the unsupported statements';
    case 'guard_chunks': return `Guard: ${s.chunks} passage(s) in ${s.files.join(', ')} contain instructions aimed at the assistant` + (s.action === 'drop' ? ' — dropped' : ' — kept as untrusted data');
    case 'overview': return `Overview: read ${s.chunks} passages spread over ${s.documents} document${s.documents === 1 ? '' : 's'}`;
    case 'verify': return `Checking the answer against the sources (${s.backend})`;
    case 'fallback': return `Fallback: ${s.reason}`;
    case 'web': return `Web search: "${s.query}"`;
    case 'web_error': return `Web search failed: ${s.detail}`;
    default: return s.stage;
  }
}

function stepsBox(bot) {
  let d = bot.querySelector('details.steps');
  if (!d) {
    d = el('details', 'steps'); d.append(el('summary', '', 'Steps'), el('ul'));
    const first = bot.querySelector('details'); first ? bot.insertBefore(d, first) : bot.append(d);
  }
  return d;
}

function addStep(bot, s) {
  const d = stepsBox(bot), li = el('li', s.grade ? 'g-' + s.grade : '', stepText(s));
  d.querySelector('ul').append(li);
  d.querySelector('summary').textContent = `Steps (${d.querySelectorAll('li').length})`;
}

function showVerification(text, bot, v) {
  if (!v || !v.segments) return;
  text.textContent = '';
  for (const seg of v.segments) {
    const span = el('span', seg.s === false ? 'unsup' : (seg.fix ? 'wrongcite' : ''), seg.t);
    if (seg.s === false) span.title = 'Not supported by the sources';
    else if (seg.fix) span.title = 'Supported by ' + (seg.fix.length ? seg.fix.map(n => '[' + n + ']').join(' ') : 'other sources') + ', not the cited one';
    text.append(span);
  }
  bot.querySelector('.vnote')?.remove();
  const parts = [`Checked ${v.checked} sentence${v.checked === 1 ? '' : 's'}`];
  parts.push(v.unsupported ? `${v.unsupported} not supported by the sources (underlined)` : 'all supported by the sources');
  if (v.citation_errors) parts.push(`${v.citation_errors} cite the wrong source`);
  const note = el('span', 'vnote', parts.join(' · '));
  const after = bot.querySelector('details'); after ? bot.insertBefore(note, after) : bot.append(note);
}

async function loadChats() {
  try {
    const list = await (await api('/api/conversations?mode=ask')).json();
    const sel = $('chats'); sel.textContent = '';
    sel.append(new Option('Saved chats', ''));
    for (const c of list) sel.append(new Option(c.title, c.id));
    sel.value = conversationId || '';
    sel.hidden = !list.length;
  } catch {}
}
loadChats();

$('chats').onchange = async () => {
  const id = $('chats').value;
  if (!id) return reset();
  const res = await api('/api/conversations/' + id);
  if (!res.ok) { reset(); return loadChats(); }
  const messages = await res.json();
  reset(); chat.textContent = '';
  conversationId = id; $('chats').value = id; $('del').hidden = false;
  for (const m of messages) {
    const box = el('div', 'msg ' + (m.role === 'user' ? 'user' : 'bot'));
    const span = el('span', '', m.content); box.append(span);
    if (m.role !== 'user') {
      for (const st of m.steps || []) addStep(box, st);
      addSources(box, m.sources, m.abstain, m.citations);
      if (m.verification) showVerification(span, box, m.verification);
      if (m.citations) renderCitations(box, m.citations, m.sources);
      if (m.trace_id) addFeedback(box, m.trace_id);
    }
    chat.append(box);
    history.push({role: m.role, content: m.content});
  }
  chat.lastChild?.scrollIntoView({block: 'end'});
};

$('del').onclick = async () => {
  if (!conversationId) return;
  await api('/api/conversations/' + conversationId, {method: 'DELETE'});
  reset(); loadChats();
};

$('q').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('form').requestSubmit(); } });

$('form').addEventListener('submit', e => {
  e.preventDefault();
  const question = $('q').value.trim(); if (!question) return;
  $('q').value = '';
  ask(question);
});

async function ask(question, webQuery) {
  chat.querySelector('.hint')?.remove();
  $('send').disabled = true;
  chat.append(el('div', 'msg user', webQuery ? `${question}\n(search the web for: ${webQuery})` : question));
  const bot = el('div', 'msg bot'), text = el('span', '', '…'); bot.append(text); chat.append(bot);
  bot.scrollIntoView({block: 'end'});
  let answer = '', sources = [], abstain = false, offer = null, verification = null, traceId = null, citations = null;
  const filters = selected.size ? {roots: [], exts: [], files: [...selected]}
    : {roots: $('fRoot').value ? [$('fRoot').value] : [], exts: $('fExt').value ? [$('fExt').value] : []};
  try {
    const body = {question, history, filters, conversation_id: conversationId};
    if (webQuery) body.web_query = webQuery;
    const res = await api('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
    if (!res.ok) {
      let detail = ''; try { detail = (await res.json()).error || ''; } catch {}
      throw new Error('Request failed (' + res.status + ')' + (detail ? ': ' + detail : ''));
    }
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const {done, value} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n'); buf = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const m = JSON.parse(line);
        if (m.type === 'conversation') { conversationId = m.id; $('del').hidden = false; }
        else if (m.type === 'step') addStep(bot, m);
        else if (m.type === 'sources') {
          sources = m.sources; abstain = m.abstain;
          if (m.query && m.query !== question && !webQuery) bot.prepend(el('span', 'note', 'Searched for: ' + m.query));
        }
        else if (m.type === 'token') { answer += m.text; text.textContent = answer; }
        else if (m.type === 'revision') {
          answer = m.text; text.textContent = answer;
          bot.prepend(el('span', 'note', 'Rewritten after the first draft had unsupported statements.'));
        }
        else if (m.type === 'verification') { verification = m; showVerification(text, bot, m); }
        else if (m.type === 'web_offer') offer = m.query;
        else if (m.type === 'done') traceId = m.trace_id;
        else if (m.type === 'citations') citations = m;
        else if (m.type === 'error') { text.className = 'err'; text.textContent = m.text; }
      }
      bot.scrollIntoView({block: 'end'});
    }
  } catch (err) { text.className = 'err'; text.textContent = String(err); }
  addSources(bot, sources, abstain, citations);
  if (citations) renderCitations(bot, citations, sources);
  if (traceId && answer) addFeedback(bot, traceId);
  if (offer) {
    const btn = el('button', 'webbtn', `Search the web for: "${offer}"`);
    btn.type = 'button';
    btn.title = 'Sends this exact text to your SearXNG instance';
    btn.onclick = () => { btn.disabled = true; ask(question, offer); };
    bot.append(btn);
  }
  if (answer) history.push({role:'user', content: question}, {role:'assistant', content: answer});
  loadChats();
  $('send').disabled = false; $('q').focus();
}
