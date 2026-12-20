// Eval dashboard: live usage, test sets (import / generate / review), runs, run-vs-run comparison.
registerMode('eval', {
  init(sec) {
    const pane = el('div', 'pane'), wide = el('div', 'wide'); pane.append(wide); sec.append(pane);
    let datasets = [], current = null, picked = [];

    // ---------- live usage ----------
    const live = el('div', 'card'); live.append(el('h3', '', 'Live usage (last 14 days)'));
    const liveStats = el('p', 'muted'), liveCharts = el('div', 'grid2'), downs = el('div');
    live.append(liveStats, liveCharts, downs);
    async function loadOnline() {
      const o = await apiJson('/api/eval/online?days=14');
      liveStats.textContent = `${o.queries} questions · not found ${pct(o.abstain_rate)} · 👍 ${o.thumbs_up} · 👎 ${o.thumbs_down}` +
        (Object.keys(o.by_mode).length ? ' · ' + Object.entries(o.by_mode).map(([m, n]) => `${m}: ${n}`).join(', ') : '');
      liveCharts.textContent = '';
      if (!o.series.length) { liveCharts.append(el('p', 'muted', 'No questions logged yet.')); return; }
      const days = o.series.map(s => s.day.slice(5));
      for (const [title, key, type, scale] of [['Questions per day', 'queries', 'bar', 1], ['Not-found rate %', 'abstain_rate', 'line', 100],
                                               ['p95 latency (s)', 'p95_ms', 'line', 0.001], ['Thumbs-up rate %', 'thumbs_up_rate', 'line', 100]]) {
        const box = el('div'); box.append(el('div', 'muted', title), chart({type, x: days, y: o.series.map(s => s[key] == null ? NaN : s[key] * scale), title}));
        liveCharts.append(box);
      }
      downs.textContent = '';
      if (o.recent_down.length) {
        downs.append(el('h3', '', 'Recent 👎'));
        downs.append(table(['When', 'User', 'Comment', 'Trace'], o.recent_down.map(f => [new Date(f.ts * 1000).toLocaleString(), f.user, f.comment || '–', f.trace])));
      }
    }

    // ---------- test sets ----------
    const sets = el('div', 'card'); sets.append(el('h3', '', 'Test sets'));
    const dsSel = el('select', 'wide'), newDs = Object.assign(el('button', '', 'New set'), {type: 'button'});
    const exportBtn = Object.assign(el('button', '', 'Export YAML'), {type: 'button'});
    const dsInfo = el('span', 'muted');
    const r1 = el('div', 'row'); r1.append(dsSel, newDs, exportBtn, dsInfo); sets.append(r1);
    const imp = Object.assign(el('textarea', 'plain'), {rows: 5, placeholder: '- question: What is the Kafka retention for orders?\n  expect: kafka.md\n  answer_contains: [seven days]\n- question: What is our Mars office address?\n  unanswerable: true'});
    imp.style.width = '100%'; imp.style.fontFamily = 'ui-monospace, monospace';
    const impBtn = Object.assign(el('button', '', 'Import'), {type: 'button'}), impMsg = el('span', 'muted');
    const genN = Object.assign(el('input'), {type: 'number', value: 10, min: 1, max: 100}); genN.style.width = '70px';
    const genCb = Object.assign(el('input'), {type: 'checkbox', checked: true}), genLab = el('label', 'row'); genLab.append(genCb, 'drop questions the model answers without documents');
    const genBtn = Object.assign(el('button', '', 'Generate from documents'), {type: 'button'}), genMsg = el('span', 'muted');
    const r2 = el('div', 'row'); r2.append(impBtn, impMsg);
    const r3 = el('div', 'row'); r3.append('Generate', genN, 'questions', genLab, genBtn, genMsg);
    const review = el('div');
    sets.append(imp, r2, r3, review);

    async function loadSets(select) {
      datasets = (await apiJson('/api/eval/datasets')).datasets;
      dsSel.textContent = '';
      for (const d of datasets) dsSel.append(new Option(`${d.name} (${d.active} cases${d.review ? ', ' + d.review + ' to review' : ''})`, d.id));
      if (select) dsSel.value = select; else if (current) dsSel.value = current;
      current = Number(dsSel.value) || null;
      runDs.textContent = ''; for (const d of datasets) runDs.append(new Option(d.name, d.id)); if (current) runDs.value = current;
      loadReview();
    }
    dsSel.onchange = () => { current = Number(dsSel.value); loadReview(); loadRuns(); };
    newDs.onclick = async () => { const n = prompt('Name of the new test set'); if (!n) return; const r = await apiJson('/api/eval/datasets', {method: 'POST', body: {name: n}}); loadSets(r.id); };
    exportBtn.onclick = async () => {
      if (!current) return;
      const res = await api(`/api/eval/datasets/${current}/export`); const text = await res.text();
      const a = el('a'); a.href = URL.createObjectURL(new Blob([text], {type: 'text/yaml'})); a.download = 'golden.yaml'; a.click();
    };
    impBtn.onclick = async () => {
      if (!current) { impMsg.textContent = 'Create a test set first.'; return; }
      try { const r = await apiJson(`/api/eval/datasets/${current}/import`, {method: 'POST', body: {yaml: imp.value}}); impMsg.textContent = `Added ${r.added} cases.`; imp.value = ''; loadSets(); }
      catch (e) { impMsg.textContent = e.message; }
    };
    genBtn.onclick = async () => {
      if (!current) { genMsg.textContent = 'Create a test set first.'; return; }
      genBtn.disabled = true; genMsg.textContent = 'Generating… (calls the chat model, a few seconds per question)';
      try {
        const {job} = await apiJson(`/api/eval/datasets/${current}/generate`, {method: 'POST', body: {n: Number(genN.value), closed_book_check: genCb.checked}});
        for (;;) {
          await new Promise(r => setTimeout(r, 2000));
          const j = await apiJson(`/api/eval/jobs/${job}`);
          if (j.status !== 'running') { genMsg.textContent = j.status === 'done' ? `${j.added} questions added to the review queue.` : 'Failed: ' + j.error; break; }
        }
      } catch (e) { genMsg.textContent = e.message; }
      genBtn.disabled = false; loadSets();
    };
    async function loadReview() {
      review.textContent = '';
      if (!current) return;
      const {cases} = await apiJson(`/api/eval/datasets/${current}/cases?status=review`);
      if (!cases.length) return;
      review.append(el('h3', '', `Review queue (${cases.length})`), el('p', 'muted', 'Generated questions: keep the good ones. Each one was checked to quote its passage verbatim.'));
      review.append(table(['Question', 'Expected', 'Gold answer', ''], cases.map(c => {
        const acts = el('span', 'row');
        for (const [label, status] of [['Keep', 'active'], ['Reject', 'rejected']]) {
          const b = el('button', '', label); b.type = 'button';
          b.onclick = async () => { await apiJson(`/api/eval/cases/${c.id}`, {method: 'PATCH', body: {status}}); loadSets(); };
          acts.append(b);
        }
        const e = el('button', '', 'Edit'); e.type = 'button';
        e.onclick = async () => { const q = prompt('Question', c.question); if (!q) return; const item = {...c, question: q}; delete item.id; delete item.status; await apiJson(`/api/eval/cases/${c.id}`, {method: 'PATCH', body: {item, status: 'active'}}); loadSets(); };
        acts.append(e);
        return [c.question, c.unanswerable ? '(unanswerable)' : [].concat(c.expect || []).join(', '), c.gold_answer || '', acts];
      })));
    }

    // ---------- start a run ----------
    const start = el('div', 'card'); start.append(el('h3', '', 'Run'));
    const runDs = el('select', 'wide'), kind = el('select', 'wide'), preset = el('select', 'wide');
    for (const [v, t] of [['retrieval', 'Retrieval only (fast)'], ['answers', 'Full answers (calls the model)']]) kind.append(new Option(t, v));
    for (const [v, t] of [['', 'Current settings'], ['plain', 'Plain RAG (corrective/agentic/verify off)']]) preset.append(new Option(t, v));
    const ov = Object.assign(el('input'), {placeholder: 'overrides, e.g. {"top_k": 8, "retrieval_mode": "dense"}'}); ov.style.flex = '1';
    const judge = Object.assign(el('input'), {type: 'checkbox'}), jl = el('label', 'row'); jl.append(judge, 'LLM judge vs gold answers');
    const rname = Object.assign(el('input'), {placeholder: 'run name'});
    const go = Object.assign(el('button', 'primary', 'Start run'), {type: 'button'}), goMsg = el('span', 'muted');
    const r4 = el('div', 'row'); r4.append(runDs, kind, preset, rname); const r5 = el('div', 'row'); r5.append(ov, jl, go, goMsg);
    start.append(r4, r5);
    go.onclick = async () => {
      goMsg.textContent = '';
      let overrides = {};
      try { overrides = ov.value.trim() ? JSON.parse(ov.value) : {}; } catch { goMsg.textContent = 'Overrides must be JSON.'; return; }
      try {
        await apiJson('/api/eval/runs', {method: 'POST', body: {dataset: Number(runDs.value), kind: kind.value, preset: preset.value, overrides, judge: judge.checked, name: rname.value}});
        goMsg.textContent = 'Started.'; loadRuns(); poll();
      } catch (e) { goMsg.textContent = e.message; }
    };

    // ---------- runs ----------
    const runsCard = el('div', 'card'); runsCard.append(el('h3', '', 'Runs'), el('p', 'muted', 'Tick two runs to compare them. Click a run name for per-question results.'));
    const runsBox = el('div'), cmpBtn = Object.assign(el('button', '', 'Compare selected'), {type: 'button'});
    runsCard.append(runsBox, cmpBtn);
    const detail = el('div', 'card'); detail.hidden = true;
    let polling = false;
    async function poll() {
      if (polling) return; polling = true;
      while ((await loadRuns()).some(r => r.status === 'running')) await new Promise(r => setTimeout(r, 2500));
      polling = false;
    }
    const f = (x, k) => x == null ? '–' : k === 'latency_p95' ? fmtMs(x) : k === 'llm_calls' ? x.toFixed(1) : pct(x);
    async function loadRuns() {
      const {runs} = await apiJson('/api/eval/runs' + (current ? `?dataset=${current}` : ''));
      runsBox.textContent = '';
      const cols = ['', 'Run', 'Set', 'Kind', 'Status', {label: 'hit@5', num: 1}, {label: 'MRR', num: 1}, {label: 'nDCG@10', num: 1},
                    {label: 'Accuracy', num: 1}, {label: 'Faithful', num: 1}, {label: 'Abst. recall', num: 1}, {label: 'Calls', num: 1}, {label: 'p95', num: 1}];
      runsBox.append(table(cols, runs.map(r => {
        const cb = Object.assign(el('input'), {type: 'checkbox', checked: picked.includes(r.id)});
        cb.onchange = () => { picked = cb.checked ? [...picked, r.id].slice(-2) : picked.filter(x => x !== r.id); loadRuns(); };
        const name = el('a', '', `#${r.id} ${r.name}`); name.href = '#eval'; name.onclick = e => { e.preventDefault(); showRun(r.id); };
        const m = r.metrics || {};
        const status = r.status === 'running' ? `${r.done}/${r.total}` : r.status === 'failed' ? 'failed: ' + (r.error || '') : 'done';
        return [cb, name, r.dataset_name, r.kind + (Object.keys(r.overrides).length ? ' *' : ''), status,
                f(m['hit@5']), f(m.mrr), f(m['ndcg@10']), f(m.accuracy), f(m.faithfulness), f(m.abstain_recall), f(m.llm_calls, 'llm_calls'), f(m.latency_p95, 'latency_p95')];
      })));
      return runs;
    }
    async function showRun(id) {
      const d = await apiJson(`/api/eval/runs/${id}`);
      detail.hidden = false; detail.textContent = '';
      detail.append(el('h3', '', `Run #${id}: ${d.run.name}`), el('p', 'muted', `settings changed: ${JSON.stringify(d.run.overrides)} · models: ${JSON.stringify(d.run.models)}`));
      detail.append(table(['#', 'Question', 'Found at', 'Result', 'Grade', {label: 'Calls', num: 1}, {label: 'Time', num: 1}], d.results.map(r => [
        r.case, r.question, r.unanswerable ? '–' : (r.rank ? `rank ${r.rank}` : 'not found'),
        r.unanswerable ? (r.abstained ? 'abstained ✓' : 'answered ✗') : r.correct === true ? 'correct' : r.correct === false ? 'wrong' : r.abstained ? 'abstained' : (r.answer ? r.answer.slice(0, 120) : ''),
        r.grade || '', r.llm_calls ?? '', fmtMs(r.latency_ms)])));
      detail.scrollIntoView({behavior: 'smooth'});
    }
    cmpBtn.onclick = async () => {
      if (picked.length !== 2) { alert('Tick exactly two runs.'); return; }
      const [a, b] = [...picked].sort((x, y) => x - y);
      const c = await apiJson(`/api/eval/compare?a=${a}&b=${b}`);
      detail.hidden = false; detail.textContent = '';
      detail.append(el('h3', '', `Run #${b} vs #${a} (${c.cases} shared questions)`),
        el('p', 'muted', 'Δ with a 95% bootstrap interval over questions. Green: better, red: worse; grey: the interval includes 0.'));
      detail.append(table(['Metric', {label: `#${a}`, num: 1}, {label: `#${b}`, num: 1}, {label: 'Δ', num: 1}, '95% CI'], Object.entries(c.metrics).map(([k, m]) => {
        const fmt = v => k === 'latency_ms' ? fmtMs(v) : k === 'llm_calls' ? v.toFixed(2) : pct(v);
        const sig = m.ci && (m.ci[0] > 0 || m.ci[1] < 0), better = (m.delta > 0) !== m.lower_is_better;
        const d = el('span', sig ? (better ? 'ok' : 'bad') : 'muted', (m.delta >= 0 ? '+' : '') + (k === 'latency_ms' ? fmtMs(m.delta) : k === 'llm_calls' ? m.delta.toFixed(2) : (100 * m.delta).toFixed(1) + ' pts'));
        return [k, fmt(m.a), fmt(m.b), d, m.ci ? `${(m.ci[0] * (k === 'latency_ms' || k === 'llm_calls' ? 1 : 100)).toFixed(1)} … ${(m.ci[1] * (k === 'latency_ms' || k === 'llm_calls' ? 1 : 100)).toFixed(1)}` : 'too few'];
      })));
      for (const [label, list, cls] of [['Fixed', c.fixed, 'ok'], ['Broken', c.broken, 'bad']]) {
        if (!list.length) continue;
        detail.append(el('h3', cls, `${label} (${list.length})`));
        const ul = el('ul'); for (const x of list) ul.append(el('li', '', x.question)); detail.append(ul);
      }
      detail.scrollIntoView({behavior: 'smooth'});
    };

    wide.append(live, sets, start, runsCard, detail);
    loadOnline().catch(e => liveStats.textContent = e.message);
    loadSets().then(loadRuns).then(r => { if (r.some(x => x.status === 'running')) poll(); }).catch(e => dsInfo.textContent = e.message);
  },
});
