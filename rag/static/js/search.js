// Search Lab: compare two retrieval settings on the same query, stage by stage.
registerMode('search', {
  init(sec) {
    const pane = el('div', 'pane'), wide = el('div', 'wide'); pane.append(wide); sec.append(pane);
    const top = el('div', 'card');
    const q = Object.assign(el('input'), {placeholder: 'Type a query, e.g. orders topic retention'}); q.style.flex = '1';
    const k = Object.assign(el('input'), {type: 'number', value: 10, min: 1, max: 50}); k.style.width = '64px';
    const go = Object.assign(el('button', 'primary', 'Search both'), {type: 'button'}), note = el('span', 'muted');
    const r = el('div', 'row'); r.append(q, 'top', k, go, note); top.append(el('h3', '', 'Search Lab'), r,
      el('p', 'muted', 'A and B run the same query with different settings. Ranks in brackets show where B (or A) put the same chunk. ' +
        'Tick the chunks that really answer the query and save them as a test case for the Eval tab.'));
    const cols = el('div', 'grid2'); wide.append(top, cols);
    let opts = null;

    function controls(label, preset) {
      const box = el('div', 'card'), f = {};
      box.append(el('h3', '', label));
      const add = (name, node, text) => { const l = el('label', 'row'); l.append(text || name, node); f[name] = node; box.append(l); };
      const sel = (vals) => { const s = el('select', 'wide'); for (const [v, t] of vals) s.append(new Option(t, v)); return s; };
      add('retrieval_mode', sel([['hybrid', 'hybrid (keywords + vectors)'], ['dense', 'vectors only'], ['keyword', 'keywords only (BM25)']]), 'Retriever');
      add('fusion', sel([['rrf', 'reciprocal rank fusion'], ['convex', 'weighted scores (convex)']]), 'Fusion');
      add('fusion_alpha', Object.assign(el('input'), {type: 'number', step: 0.1, min: 0, max: 1}), 'Vector weight (convex)');
      add('adaptive_fusion', Object.assign(el('input'), {type: 'checkbox'}), 'Adaptive weights (codes → keywords, questions → vectors)');
      add('rrf_k', Object.assign(el('input'), {type: 'number', min: 1, max: 1000}), 'RRF k');
      add('candidates', Object.assign(el('input'), {type: 'number', min: 5, max: 200}), 'Candidates per retriever');
      const models = sel((opts.rerank_models || []).map(m => [m.name, m.name + (m.available ? '' : ' (not installed)')]));
      add('rerank', Object.assign(el('input'), {type: 'checkbox'}), 'Rerank');
      add('rerank_model', models, 'Reranker');
      add('mmr_lambda', Object.assign(el('input'), {type: 'number', step: 0.1, min: 0, max: 1}), 'MMR λ (0 = off)');
      add('max_per_file', Object.assign(el('input'), {type: 'number', min: 1, max: 50}), 'Max chunks per file');
      for (const [name, node] of Object.entries(f)) {
        const v = preset[name];
        if (node.type === 'checkbox') node.checked = !!v; else if (v != null) node.value = v;
      }
      const results = el('div'); box.append(results);
      return {box, results, read() {
        const o = {};
        for (const [name, node] of Object.entries(f)) o[name] = node.type === 'checkbox' ? node.checked : node.type === 'number' ? Number(node.value) : node.value;
        return o;
      }};
    }

    function render(side, data, other) {
      side.results.textContent = '';
      side.results.append(el('p', 'muted', `${data.hits.length} results · grade ${data.grade} (best ${data.best}) · ${fmtMs(data.ms)}` +
        ` · weights ${JSON.stringify(data.trace.weights)}${data.reranker ? ' · reranked by ' + data.reranker : ' · no rerank'}`));
      const picks = side.picks = new Set();
      side.results.append(table(['', '#', 'Chunk', {label: 'vec', num: 1}, {label: 'bm25', num: 1}, {label: 'fused', num: 1}, {label: 'rerank', num: 1}],
        data.hits.map(h => {
          const cb = Object.assign(el('input'), {type: 'checkbox'}); cb.onchange = () => cb.checked ? picks.add(h.name) : picks.delete(h.name);
          const name = el('div'); name.append(el('b', '', h.name + (h.page ? ' · p. ' + h.page : '') + (h.heading && !h.page ? ' › ' + h.heading : '')), el('div', 'muted', h.preview.slice(0, 180)));
          const delta = h.other_rank == null ? el('span', 'warn', ` (${other} –)`) : el('span', h.other_rank === h.rank ? 'muted' : h.other_rank > h.rank ? 'ok' : 'bad', ` (${other} ${h.other_rank})`);
          const rank = el('span', '', String(h.rank)); rank.append(delta);
          const n = (v, r) => v == null ? '–' : `${Number(v).toFixed(3)}${r ? ' #' + r : ''}`;
          return [cb, rank, name, n(h.dense, h.dense_rank), n(h.bm25, h.bm25_rank), n(h.fused), n(h.rerank)];
        })));
      const save = el('button', '', 'Save ticked as a test case'); save.type = 'button';
      save.onclick = async () => {
        if (!picks.size) { alert('Tick the chunks that answer the query.'); return; }
        try { await apiJson('/api/eval/cases/from-search', {method: 'POST', body: {question: q.value, expect: [...picks]}}); save.textContent = 'Saved to the "search-lab" test set'; save.disabled = true; }
        catch (e) { alert(e.message); }
      };
      side.results.append(save);
    }

    let A, B;
    apiJson('/api/searchlab/options').then(o => {
      opts = o;
      A = controls('A', {...o.defaults});
      B = controls('B', {...o.defaults, fusion: 'convex', mmr_lambda: 0.7});
      cols.append(A.box, B.box);
    }).catch(e => note.textContent = e.message);

    async function run() {
      if (!q.value.trim() || !A) return;
      go.disabled = true; note.textContent = 'Searching…';
      try {
        const d = await apiJson('/api/searchlab/compare', {method: 'POST', body: {query: q.value, k: Number(k.value), a: A.read(), b: B.read()}});
        note.textContent = `overlap ${d.overlap} of top ${d.k} · Jaccard ${d.jaccard == null ? '–' : d.jaccard.toFixed(2)}`;
        render(A, d.a, 'B'); render(B, d.b, 'A');
      } catch (e) { note.textContent = e.message; }
      go.disabled = false;
    }
    go.onclick = run;
    q.addEventListener('keydown', e => { if (e.key === 'Enter') run(); });
  },
});
