// Research: plan -> approve -> budgeted research -> cited report.
function renderMarkdown(box, md) {
  box.textContent = '';
  let list = null;
  for (const line of md.split('\n')) {
    const t = line.trim();
    if (!t) { list = null; continue; }
    if (t.startsWith('# ')) { box.append(el('h2', '', t.slice(2))); list = null; }
    else if (t.startsWith('## ')) { box.append(el('h3', '', t.slice(3))); list = null; }
    else if (/^(\d+\.|-|\*) /.test(t)) {
      if (!list) { list = el(/^\d/.test(t) ? 'ol' : 'ul'); box.append(list); }
      list.append(el('li', '', t.replace(/^(\d+\.|-|\*) /, '')));
    } else {
      const p = el('p', t.startsWith('_') && t.endsWith('_') ? 'muted' : '', t.replace(/^_|_$/g, ''));
      if (t.includes('⚠️')) p.classList.add('warn');
      box.append(p); list = null;
    }
  }
}

registerMode('research', {
  init(sec) {
    const pane = el('div', 'pane'), wide = el('div', 'wide'); pane.append(wide); sec.append(pane);
    const grid = el('div', 'grid2'); wide.append(grid);
    const left = el('div'), right = el('div'); grid.append(left, right);

    // ----- new job -----
    const card = el('div', 'card'); card.append(el('h3', '', 'New research'));
    const q = Object.assign(el('textarea', 'plain'), {rows: 3, placeholder: 'e.g. What were the main causes of the Q3 outages and what was done about them?'});
    q.style.width = '100%';
    const web = Object.assign(el('input'), {type: 'checkbox'}), wl = el('label', 'row'); wl.append(web, 'also search the web (your SearXNG; queries shown in the plan first)');
    const auto = Object.assign(el('input'), {type: 'checkbox'}), al = el('label', 'row'); al.append(auto, 'start without reviewing the plan');
    const searches = Object.assign(el('input'), {type: 'number', value: 24, min: 1, max: 60}), minutes = Object.assign(el('input'), {type: 'number', value: 15, min: 1, max: 60});
    searches.style.width = minutes.style.width = '70px';
    const br = el('div', 'row'); br.append('Budget:', searches, 'searches,', minutes, 'minutes');
    const go = Object.assign(el('button', 'primary', 'Plan the research'), {type: 'button'}), msg = el('span', 'muted');
    card.append(q, wl, al, br, go, ' ', msg);
    const listCard = el('div', 'card'); listCard.append(el('h3', '', 'Your research'));
    const list = el('div'); listCard.append(list);
    left.append(card, listCard);

    // ----- job view -----
    const view = el('div', 'card'); view.hidden = true; right.append(view);
    let current = null, after = 0, timer = null, sectionsBox = null, logBox = null;

    go.onclick = async () => {
      msg.textContent = '';
      try {
        const r = await apiJson('/api/research', {method: 'POST', body: {question: q.value, web: web.checked, auto_approve: auto.checked,
          budget: {searches: Number(searches.value), seconds: Number(minutes.value) * 60}}});
        q.value = ''; loadList(); open(r.id);
      } catch (e) { msg.textContent = e.message; }
    };

    async function loadList() {
      const {jobs} = await apiJson('/api/research');
      list.textContent = '';
      if (!jobs.length) { list.append(el('p', 'muted', 'No research yet.')); return; }
      list.append(table(['Question', 'Status', 'Started'], jobs.map(j => {
        const a = el('a', '', j.question.slice(0, 90)); a.href = '#research'; a.onclick = e => { e.preventDefault(); open(j.id); };
        return [a, j.status.replace('_', ' '), new Date(j.created * 1000).toLocaleString()];
      })));
    }

    function planEditor(plan, jid) {
      const box = el('div');
      box.append(el('p', 'muted', 'Edit the outline and the search queries (one per line), then start. Nothing has been searched yet.'));
      const title = Object.assign(el('input'), {value: plan.title}); title.style.width = '100%';
      box.append(title);
      const secs = plan.sections.map(s => {
        const t = Object.assign(el('input'), {value: s.title}); t.style.width = '100%';
        const qs = Object.assign(el('textarea', 'plain'), {rows: Math.max(2, s.queries.length), value: s.queries.join('\n')}); qs.style.width = '100%';
        const d = el('div', 'card'); d.append(t, qs); box.append(d);
        return {t, qs, goal: s.goal};
      });
      const ok = Object.assign(el('button', 'primary', 'Start research'), {type: 'button'}), m = el('span', 'muted');
      ok.onclick = async () => {
        const edited = {title: title.value, sections: secs.map(x => ({title: x.t.value, goal: x.goal, queries: x.qs.value.split('\n').map(s => s.trim()).filter(Boolean)})).filter(s => s.title && s.queries.length)};
        try { await apiJson(`/api/research/${jid}/approve`, {method: 'POST', body: {plan: edited}}); box.remove(); poll(); } catch (e) { m.textContent = e.message; }
      };
      box.append(ok, ' ', m);
      return box;
    }

    async function open(jid) {
      current = jid; after = 0; clearTimeout(timer);
      view.hidden = false; view.textContent = '';
      sectionsBox = el('div'); logBox = el('ul', 'muted');
      view.append(el('h3', '', 'Loading…'));
      await poll(true);
    }

    async function poll(first) {
      if (!current) return;
      const jid = current;
      let d;
      try { d = await apiJson(`/api/research/${jid}?after=${after}`); } catch (e) { view.append(el('p', 'bad', e.message)); return; }
      if (jid !== current) return;
      const j = d.job;
      if (first) {
        view.textContent = '';
        const head = el('div', 'row'), status = el('span', 'pill', j.status), meter = el('span', 'muted');
        head.append(el('b', '', j.question), status);
        view.append(head, meter);
        view.statusEl = status; view.meter = meter;
        const acts = el('div', 'row');
        for (const [label, path, method] of [['Cancel', 'cancel', 'POST'], ['Resume', 'resume', 'POST'], ['Delete', '', 'DELETE']]) {
          const b = el('button', '', label); b.type = 'button';
          b.onclick = async () => { try { await apiJson(`/api/research/${jid}${path ? '/' + path : ''}`, {method}); if (!path) { view.hidden = true; current = null; } loadList(); if (path) poll(); } catch (e) { alert(e.message); } };
          acts.append(b); (view.btns = view.btns || {})[label] = b;
        }
        view.append(acts);
        if (j.status === 'awaiting_approval' && j.plan) view.append(planEditor(j.plan, jid));
        const steps = el('details'); steps.append(el('summary', '', 'Progress'), logBox);
        view.append(steps, sectionsBox);
        view.report = el('div'); view.append(view.report);
      }
      view.statusEl.textContent = j.status.replace('_', ' ');
      view.btns.Cancel.hidden = !['planning', 'awaiting_approval', 'running'].includes(j.status);
      view.btns.Resume.hidden = !['interrupted', 'cancelled', 'failed'].includes(j.status) || d.running;
      const u = j.used || {}, lim = Object.assign({searches: 24, seconds: 900, llm_calls: 60}, (j.options || {}).budget || {});
      view.meter.textContent = `searches ${u.searches || 0}/${lim.searches} · model calls ${u.llm_calls || 0}/${lim.llm_calls} · ${Math.round((u.seconds || 0) / 60)}/${Math.round(lim.seconds / 60)} min · ${j.cards} evidence cards`;
      for (const ev of d.events) {
        after = ev.seq;
        if (ev.type === 'plan' && !ev.approved && !first && j.status === 'awaiting_approval') view.insertBefore(planEditor(ev.plan, jid), sectionsBox);
        if (ev.type === 'search') logBox.append(el('li', '', `search "${ev.query}": ${ev.found} found, ${ev.new} new`));
        else if (ev.type === 'cards') logBox.append(el('li', '', `${ev.cards.length} evidence card${ev.cards.length > 1 ? 's' : ''} from ${ev.cards[0].name}`));
        else if (ev.type === 'section' && ev.state === 'written') {
          const box = el('div', 'card'); box.append(el('h3', '', ev.title));
          renderMarkdown(box.appendChild(el('div')), ev.text);
          if (ev.check.unsupported) box.append(el('p', 'warn', `${ev.check.unsupported} of ${ev.check.checked} cited statements are not supported by their evidence (marked ⚠️).`));
          sectionsBox.append(box);
        }
        else if (ev.type === 'step') logBox.append(el('li', '', ev.stage === 'budget' ? `budget reached (${ev.limit}); writing up what was found` : ev.stage));
        else if (ev.type === 'error') logBox.append(el('li', 'bad', ev.text));
      }
      if (j.report) {
        sectionsBox.textContent = '';
        view.report.textContent = '';
        const r = el('div', 'card'); renderMarkdown(r, j.report);
        const ex = el('div', 'row');
        for (const [label, fmt] of [['Download Markdown', 'md'], ['Download Word', 'docx']]) {
          const b = el('button', '', label); b.type = 'button';
          b.onclick = async () => { const res = await api(`/api/research/${jid}/export?format=${fmt}`); const a = el('a'); a.href = URL.createObjectURL(await res.blob()); a.download = `research-report.${fmt}`; a.click(); };
          ex.append(b);
        }
        view.report.append(ex, r);
      }
      if (['planning', 'running'].includes(j.status) || d.running) timer = setTimeout(() => poll(), 1500);
      else loadList();
    }
    loadList().catch(e => list.textContent = e.message);
  },
});
