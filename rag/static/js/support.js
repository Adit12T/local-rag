// Support: a customer-facing chat behind guardrails, with handoff to a person; tickets + FAQ for agents.
registerMode('support', {
  init(sec) {
    const pane = el('div', 'pane'), wrap = el('div', 'wrap'); pane.append(wrap); sec.append(pane);
    const head = el('div', 'card'), title = el('h3'), greet = el('p', 'muted'), chips = el('div', 'row');
    const person = Object.assign(el('button', '', 'Talk to a person'), {type: 'button'});
    head.append(title, greet, chips, person);
    const log = el('div'), form = el('form', 'row'), input = Object.assign(el('textarea', 'plain'), {rows: 2, placeholder: 'Type your question…'});
    input.style.flex = '1';
    const send = Object.assign(el('button', 'primary', 'Send'), {type: 'submit'});
    form.append(input, send);
    wrap.append(head, log, form);
    let history = [], cid = null;

    async function ask(q) {
      const user = el('div', 'msg user', q), bot = el('div', 'msg bot'), text = el('span', '', '…');
      bot.append(text); log.append(user, bot); bot.scrollIntoView({block: 'end'});
      send.disabled = true;
      let answer = '', sources = [], trace = null, notes = [];
      try {
        await streamJson('/api/chat', {question: q, history, conversation_id: cid, mode: 'support'}, m => {
          if (m.type === 'conversation') cid = m.id;
          else if (m.type === 'token') { answer += m.text; text.textContent = answer; }
          else if (m.type === 'sources') sources = m.abstain ? [] : m.sources;
          else if (m.type === 'step' && m.stage === 'guard_input' && m.pii.length) notes.push(`Personal details (${m.pii.join(', ').toLowerCase()}) were removed before processing.`);
          else if (m.type === 'step' && m.stage === 'faq') notes.push('Answered from our FAQ.');
          else if (m.type === 'step' && m.stage === 'guard_chunks') notes.push(`${m.chunks} article passage(s) were skipped because they contained instructions aimed at the assistant.`);
          else if (m.type === 'handoff') { const b = el('div', 'card ok', `Ticket #${m.ticket} opened: ${m.message}`); bot.after(b); }
          else if (m.type === 'handoff_offer') { const b = el('button', '', 'Connect me with a person'); b.type = 'button'; b.onclick = () => handoff('customer frustrated'); bot.append(b); }
          else if (m.type === 'done') trace = m.trace_id;
          else if (m.type === 'error') { text.className = 'err'; text.textContent = m.text; }
        });
      } catch (e) { text.className = 'err'; text.textContent = e.message; }
      for (const n of notes) bot.prepend(el('span', 'note', n));
      if (sources.length) {
        const d = el('details'); d.append(el('summary', '', `From our articles (${sources.length})`));
        const ul = el('ul'); for (const s of sources) ul.append(el('li', '', `[${s.n}] ${s.name}${s.page ? ' · p. ' + s.page : ''}`)); d.append(ul); bot.append(d);
      }
      if (trace && answer) addFeedback(bot, trace);
      if (answer) history.push({role: 'user', content: q}, {role: 'assistant', content: answer});
      send.disabled = false; input.focus();
    }
    async function handoff(reason) {
      try { const h = await apiJson('/api/support/handoff', {method: 'POST', body: {conversation_id: cid, reason}}); log.append(el('div', 'card ok', `Ticket #${h.ticket} opened: ${h.message}`)); }
      catch (e) { log.append(el('div', 'card bad', e.message)); }
    }
    person.onclick = () => handoff('user asked for a person');
    form.onsubmit = e => { e.preventDefault(); const q = input.value.trim(); if (!q) return; input.value = ''; ask(q); };
    input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });

    apiJson('/api/support/config').then(c => {
      title.textContent = c.name; greet.textContent = c.greeting + (c.topics.length ? ` Topics: ${c.topics.join(', ')}.` : '');
      for (const s of c.suggestions) { const b = el('button', '', s); b.type = 'button'; b.onclick = () => ask(s); chips.append(b); }
      if (c.agent) agentPanel(wrap, c.admin);
    }).catch(e => greet.textContent = e.message);
  },
});

function agentPanel(wrap, admin) {
  const card = el('div', 'card'); card.append(el('h3', '', 'Handoff tickets'));
  const box = el('div'), status = el('select', 'wide');
  for (const [v, t] of [['open', 'Open'], ['closed', 'Closed'], ['', 'All']]) status.append(new Option(t, v));
  card.append(status, box);
  async function load() {
    const {tickets} = await apiJson('/api/support/tickets?status=' + status.value);
    box.textContent = '';
    if (!tickets.length) { box.append(el('p', 'muted', 'No tickets.')); return; }
    box.append(table(['#', 'When', 'User', 'Reason', 'Conversation', ''], tickets.map(t => {
      const d = el('details'); d.append(el('summary', '', `${t.transcript.length} messages`));
      for (const m of t.transcript) d.append(el('div', 'muted', `${m.role}: ${m.content}`));
      const close = el('button', '', t.status === 'open' ? 'Close' : 'Closed'); close.type = 'button'; close.disabled = t.status !== 'open';
      close.onclick = async () => { const note = prompt('Resolution note (optional)') || ''; await apiJson(`/api/support/tickets/${t.id}/close`, {method: 'POST', body: {note}}); load(); };
      return [t.id, new Date(t.created * 1000).toLocaleString(), t.user, t.reason, d, close];
    })));
  }
  status.onchange = load; load(); wrap.append(card);
  if (!admin) return;
  const faq = el('div', 'card'); faq.append(el('h3', '', 'FAQ (canned answers, no model call)'),
    el('p', 'muted', 'One entry per block: a line "Q: …" then a line "A: …". A close match to a question gets this answer.'));
  const ta = Object.assign(el('textarea', 'plain'), {rows: 10}); ta.style.width = '100%';
  const save = Object.assign(el('button', 'primary', 'Save FAQ'), {type: 'button'}), msg = el('span', 'muted');
  faq.append(ta, save, ' ', msg); wrap.append(faq);
  apiJson('/api/support/faq').then(d => { ta.value = d.items.map(i => `Q: ${i.q}\nA: ${i.a}`).join('\n\n'); });
  save.onclick = async () => {
    const items = ta.value.split(/\n\s*\n/).map(b => { const q = /^Q:\s*(.+)$/m.exec(b), a = /^A:\s*([\s\S]+)$/m.exec(b); return q && a ? {q: q[1].trim(), a: a[1].trim()} : null; }).filter(Boolean);
    try { const r = await apiJson('/api/support/faq', {method: 'PUT', body: {items}}); msg.textContent = `Saved ${r.items} entries.`; } catch (e) { msg.textContent = e.message; }
  };
}
