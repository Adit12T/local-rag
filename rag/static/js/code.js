// Code: ask about a repository; answers cite path:lines. Symbol lookup and repo map on the side.
registerMode('code', {
  init(sec) {
    const pane = el('div', 'pane'), wide = el('div', 'wide'); pane.append(wide); sec.append(pane);
    const top = el('div', 'card'), repoSel = el('select', 'wide'), info = el('span', 'muted');
    top.append(el('h3', '', 'Codebase Q&A'), Object.assign(el('div', 'row'), {}), info);
    top.children[1].append('Repository', repoSel);
    const grid = el('div', 'grid2'), left = el('div'), right = el('div');
    grid.append(left, right); wide.append(top, grid);

    // chat
    const log = el('div'), form = el('form', 'row'), input = Object.assign(el('textarea', 'plain'), {rows: 2,
      placeholder: 'e.g. Where is the retry logic for payments? What calls OrderService.cancel?'});
    input.style.flex = '1';
    const send = Object.assign(el('button', 'primary', 'Ask'), {type: 'submit'});
    form.append(input, send); left.append(log, form);
    let history = [], cid = null, repos = [];

    // side: symbols + map
    const sym = el('div', 'card'), symIn = Object.assign(el('input'), {placeholder: 'symbol name, e.g. cancelOrder'}), symGo = Object.assign(el('button', '', 'Find'), {type: 'button'}), symOut = el('div');
    const sr = el('div', 'row'); sr.append(symIn, symGo); sym.append(el('h3', '', 'Definitions and uses'), sr, symOut);
    const map = el('div', 'card'), mapBtn = Object.assign(el('button', '', 'Show repo map'), {type: 'button'}), mapOut = el('pre', 'code');
    map.append(el('h3', '', 'Repo map'), el('p', 'muted', 'The most connected files and their definitions (PageRank over "uses a name defined in").'), mapBtn, mapOut);
    right.append(sym, map);

    async function openCode(path, start, end) {
      $('viewer').hidden = false; $('vTitle').textContent = path.split('/').pop(); $('vInfo').textContent = ` · lines ${start}–${end}`;
      const body = $('vBody'); body.textContent = '';
      try {
        const from = Math.max(1, start - 15);
        const d = await apiJson(`/api/code/file?repo=${encodeURIComponent(repoSel.value)}&path=${encodeURIComponent(path)}&start=${from}&end=${end + 15}`);
        const pre = el('pre', 'code');
        for (const line of d.text.split('\n')) {
          const n = parseInt(line, 10), row = el('div', '', line);
          if (n >= start && n <= end) row.style.background = 'var(--user)';
          pre.append(row);
        }
        body.append(pre);
        const first = [...pre.children].find(r => r.style.background); if (first) first.scrollIntoView({block: 'center'});
      } catch (e) { $('vInfo').textContent = ' ' + e.message; }
    }

    async function ask(q) {
      const user = el('div', 'msg user', q), bot = el('div', 'msg bot'), text = el('span', '', '…');
      bot.append(text); log.append(user, bot); send.disabled = true;
      let answer = '', sources = [], cit = null, trace = null;
      const steps = el('details', 'steps'); steps.append(el('summary', '', 'Steps')); const ul = el('ul'); steps.append(ul); bot.append(steps);
      try {
        await streamJson('/api/code/chat', {question: q, repo: repoSel.value, history, conversation_id: cid}, m => {
          if (m.type === 'conversation') cid = m.id;
          else if (m.type === 'token') { answer += m.text; text.textContent = answer; }
          else if (m.type === 'sources') sources = m.sources;
          else if (m.type === 'citations') cit = m;
          else if (m.type === 'step') ul.append(el('li', '', m.stage === 'tool' ? `${m.tool}(${Object.values(m.args || {}).join(', ')})${m.ok ? '' : ' ✗'}`
            : m.stage === 'code_scope' ? `${m.files} code files in ${m.repo}${m.git ? ' @ ' + m.git : ''}` : m.stage));
          else if (m.type === 'done') trace = m.trace_id;
          else if (m.type === 'error') { text.className = 'err'; text.textContent = m.text; }
        });
      } catch (e) { text.className = 'err'; text.textContent = e.message; }
      if (sources.length) {
        const d = el('details'); d.open = true; d.append(el('summary', '', `Sources (${sources.length})`));
        const list = el('ul');
        for (const s of sources) {
          const li = el('li'), rel = s.path.startsWith(repoSel.value) ? s.path.slice(repoSel.value.length + 1) : s.path;
          li.append(el('b', '', `[${s.n}] ${rel}${s.lines ? `:L${s.lines[0]}-L${s.lines[1]}` : ''} `));
          if (s.lines) { const o = el('button', '', 'Open'); o.type = 'button'; o.onclick = () => openCode(s.path, s.lines[0], s.lines[1]); li.append(o); }
          list.append(li);
        }
        d.append(list); bot.append(d);
      }
      if (cit) renderCitations(bot, cit, sources);
      if (trace && answer) addFeedback(bot, trace);
      if (answer) history.push({role: 'user', content: q}, {role: 'assistant', content: answer});
      send.disabled = false;
    }
    form.onsubmit = e => { e.preventDefault(); const q = input.value.trim(); if (!q || !repoSel.value) return; input.value = ''; ask(q); };
    input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
    repoSel.onchange = () => { history = []; cid = null; log.textContent = ''; showInfo(); };

    symGo.onclick = async () => {
      symOut.textContent = '';
      try {
        const d = await apiJson(`/api/code/symbol?repo=${encodeURIComponent(repoSel.value)}&name=${encodeURIComponent(symIn.value)}`);
        const rel = p => p.slice(repoSel.value.length + 1);
        if (!d.definitions.length) symOut.append(el('p', 'muted', 'No definition found.'));
        for (const x of d.definitions) {
          const row = el('div'); const b = el('button', '', 'Open'); b.type = 'button'; b.onclick = () => openCode(x.path, x.start, x.end);
          row.append(el('b', '', `${x.kind} ${x.parent ? x.parent + '.' : ''}${x.name}`), ` ${rel(x.path)}:L${x.start}-L${x.end} `, b, el('div', 'muted', x.signature));
          symOut.append(row);
        }
        if (d.references.length) {
          symOut.append(el('h3', '', `Used in ${d.references.length} place${d.references.length > 1 ? 's' : ''}`));
          const ul2 = el('ul'); for (const r of d.references.slice(0, 40)) { const li = el('li'); const a = el('a', '', `${rel(r.path)}:${r.line}`); a.href = '#code'; a.onclick = e => { e.preventDefault(); openCode(r.path, r.line, r.line); }; li.append(a); ul2.append(li); }
          symOut.append(ul2);
        }
      } catch (e) { symOut.textContent = e.message; }
    };
    mapBtn.onclick = async () => {
      mapOut.textContent = 'Building…';
      try { mapOut.textContent = (await apiJson(`/api/code/map?repo=${encodeURIComponent(repoSel.value)}&focus=${encodeURIComponent(input.value)}`)).map || '(no code found)'; }
      catch (e) { mapOut.textContent = e.message; }
    };
    function showInfo() {
      const r = repos.find(x => x.path === repoSel.value); if (!r) return;
      info.textContent = `${r.files} code files · ${Object.entries(r.languages).map(([k, v]) => `${k} ${v}`).join(', ')}` + (r.git ? ` · git ${r.git}` : '');
    }
    apiJson('/api/code/repos').then(d => {
      repos = d.repos;
      for (const r of repos) repoSel.append(new Option(r.name, r.path));
      if (!repos.length) info.textContent = 'No code found in the allowed folders. Add a repository folder under paths: in config.yaml.';
      else { showInfo(); info.textContent += ` · tree-sitter: ${d.index.tree_sitter.join(' ') || 'not installed (regex fallback)'}` + (d.agent ? ' · agent on' : ' · agent off (small model)'); }
    }).catch(e => info.textContent = e.message);
  },
});
