// Data: questions become read-only SQL over databases, CSV files and tables found in documents.
registerMode('data', {
  init(sec) {
    const pane = el('div', 'pane'), wide = el('div', 'wide'); pane.append(wide); sec.append(pane);
    const top = el('div', 'card'), srcSel = el('select', 'wide'), info = el('span', 'muted');
    const schemaBox = el('details'); schemaBox.append(el('summary', '', 'Schema'));
    const r = el('div', 'row'); r.append('Source', srcSel, info); top.append(el('h3', '', 'Chat with your data'), r, schemaBox,
      el('p', 'muted', 'Questions are turned into one read-only SQL query (checked before it runs, with a row limit and a timeout). ' +
        'The SQL is always shown; you can edit and run it.'));
    const log = el('div'), form = el('form', 'row'), q = Object.assign(el('textarea', 'plain'), {rows: 2, placeholder: 'e.g. Revenue by region in Q3, highest first'});
    q.style.flex = '1';
    const send = Object.assign(el('button', 'primary', 'Ask'), {type: 'submit'});
    form.append(q, send); wide.append(top, log, form);
    let history = [], cid = null, sources = [];

    function resultBlock(box, cols, rows, total, truncated, chartSpec) {
      box.append(el('div', 'muted', `${total} row${total === 1 ? '' : 's'}${truncated ? ' (limit reached)' : ''}`));
      box.append(table(cols, rows));
      if (chartSpec) { const c = chart(chartSpec); box.append(el('div', 'muted', `${chartSpec.y_label} by ${chartSpec.x_label}`), c); }
    }
    function sqlEditor(box, sql, question) {
      const ta = Object.assign(el('textarea', 'plain'), {rows: Math.min(10, sql.split('\n').length + 1), spellcheck: false});
      ta.value = sql; ta.style.width = '100%'; ta.style.fontFamily = 'ui-monospace, monospace';
      const runBtn = Object.assign(el('button', '', 'Run edited SQL'), {type: 'button'}), ok = Object.assign(el('button', '', '✓ Correct — learn from it'), {type: 'button'});
      const msg = el('span', 'muted'), out = el('div');
      runBtn.onclick = async () => {
        out.textContent = ''; msg.textContent = '';
        try { const d = await apiJson('/api/data/run', {method: 'POST', body: {source: srcSel.value, sql: ta.value}}); ta.value = d.sql; resultBlock(out, d.columns, d.rows, d.total, d.truncated, d.chart); }
        catch (e) { msg.textContent = e.message; msg.className = 'bad'; }
      };
      ok.onclick = async () => {
        try { await apiJson('/api/data/examples', {method: 'POST', body: {source: srcSel.value, question, sql: ta.value}}); msg.textContent = 'Saved as an example for similar questions.'; msg.className = 'ok'; ok.disabled = true; }
        catch (e) { msg.textContent = e.message; msg.className = 'bad'; }
      };
      const row = el('div', 'row'); row.append(runBtn, ok, msg);
      box.append(ta, row, out);
    }

    async function ask(question) {
      const user = el('div', 'msg user', question), bot = el('div', 'msg bot'), text = el('span', '', '…');
      const steps = el('details', 'steps'); steps.append(el('summary', '', 'Steps')); const ul = el('ul'); steps.append(ul);
      bot.append(text, steps); log.append(user, bot); send.disabled = true;
      let answer = '', finalSql = '', trace = null;
      const results = el('div');
      try {
        await streamJson('/api/data/ask', {source: srcSel.value, question, history, conversation_id: cid}, m => {
          if (m.type === 'conversation') cid = m.id;
          else if (m.type === 'step' && m.stage === 'schema') ul.append(el('li', '', `Tables considered: ${m.tables.join(', ')} (of ${m.of})`));
          else if (m.type === 'step' && m.stage === 'examples') ul.append(el('li', '', `${m.count} confirmed example${m.count > 1 ? 's' : ''} used`));
          else if (m.type === 'step' && m.stage === 'kept_previous') ul.append(el('li', '', 'A later correction failed; kept the query that worked'));
          else if (m.type === 'sql') {
            const li = el('li', m.ok ? '' : 'bad', `Attempt ${m.attempt}: ${m.ok ? `ran, ${m.rows} rows` : 'refused/failed — ' + m.error}`);
            li.append(el('pre', 'code', m.sql)); ul.append(li);
            if (m.ok) finalSql = m.sql;
          }
          else if (m.type === 'table') resultBlock(results, m.columns, m.rows, m.total, m.truncated, null);
          else if (m.type === 'chart') results.append(el('div', 'muted', `${m.spec.y_label} by ${m.spec.x_label}`), chart(m.spec));
          else if (m.type === 'token') { answer += m.text; text.textContent = answer; }
          else if (m.type === 'done') trace = m.trace_id;
          else if (m.type === 'error') { text.className = 'err'; text.textContent = m.text; }
        });
      } catch (e) { text.className = 'err'; text.textContent = e.message; }
      bot.append(results);
      if (finalSql) { const d = el('details'); d.open = true; d.append(el('summary', '', 'SQL')); sqlEditor(d, finalSql, question); bot.append(d); }
      if (trace && answer) addFeedback(bot, trace);
      if (answer) history.push({role: 'user', content: question}, {role: 'assistant', content: answer + (finalSql ? `\nSQL: ${finalSql}` : '')});
      send.disabled = false;
    }
    form.onsubmit = e => { e.preventDefault(); const v = q.value.trim(); if (!v || !srcSel.value) return; q.value = ''; ask(v); };
    q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });

    async function loadSchema() {
      while (schemaBox.children.length > 1) schemaBox.lastChild.remove();
      try {
        const s = await apiJson('/api/data/schema?name=' + encodeURIComponent(srcSel.value));
        info.textContent = `${s.dialect} · ${s.tables.length} table${s.tables.length === 1 ? '' : 's'}`;
        for (const t of s.tables) {
          const d = el('details'); d.append(el('summary', '', `${t.name}${t.rows != null ? ` (${t.rows} rows)` : ''}${t.origin ? ' — ' + t.origin.split('/').pop() : ''}`));
          d.append(table(['Column', 'Type', 'Examples'], t.columns.map(c => [c.name + (c.pk ? ' 🔑' : ''), c.type, (c.samples || []).join(', ')])));
          schemaBox.append(d);
        }
      } catch (e) { info.textContent = e.message; }
    }
    srcSel.onchange = () => { history = []; cid = null; loadSchema(); };
    apiJson('/api/data/sources').then(d => {
      sources = d.sources;
      for (const s of sources) srcSel.append(new Option(`${s.name}${s.description ? ' — ' + s.description : ''}${s.error ? ' (error)' : ''}`, s.name));
      if (!sources.length) info.textContent = 'No data sources. Add databases: in config.yaml, or index documents that contain tables.';
      else loadSchema();
    }).catch(e => info.textContent = e.message);
  },
});
