// API: keys, usage and copy-paste examples for the public /v1 API.
registerMode('api', {
  init(sec) {
    const pane = el('div', 'pane'), wide = el('div', 'wide'); pane.append(wide); sec.append(pane);
    const intro = el('div', 'card'); intro.append(el('h3', '', 'Production API'));
    intro.append(el('p', 'muted', 'Use your documents from other programs. Every call needs a key; a key never sees more than its owner.'));
    const code = el('pre'), base = location.origin + '/v1';
    code.textContent = `curl ${base}/query -H "Authorization: Bearer $LOCAL_RAG_KEY" \\\n  -H "Content-Type: application/json" -d '{"question": "When do deploys happen?"}'\n\n` +
      `# OpenAI SDKs and chat apps\nbase_url = "${base}"   model = "local-rag"`;
    const spec = el('a', '', 'OpenAPI description'); spec.href = '/v1/openapi.json'; spec.target = '_blank';
    intro.append(code, spec); wide.append(intro);

    const card = el('div', 'card'); card.append(el('h3', '', 'Keys'));
    const form = el('form'), row = el('div', 'row'), scopes = el('div', 'row');
    const name = Object.assign(el('input'), {placeholder: 'name, e.g. reporting script', required: true, maxLength: 80});
    const owner = Object.assign(el('input'), {placeholder: 'user (empty = you)', maxLength: 64});
    const groups = Object.assign(el('input'), {placeholder: 'only these groups (optional)'});
    const days = Object.assign(el('input'), {type: 'number', value: 90, min: 0, max: 365}); days.style.width = '70px';
    const add = Object.assign(el('button', 'primary', 'Create key'), {type: 'submit'});
    row.append(name, owner, groups, 'expires in', days, 'days', add);
    const shown = el('div'), msg = el('p', 'bad'), list = el('div');
    form.append(row, scopes); card.append(form, msg, shown, list); wide.append(card);
    const use = el('div', 'card'); use.append(el('h3', '', 'Usage, last 30 days')); const usage = el('div'); use.append(usage); wide.append(use);

    function reveal(k) {
      shown.textContent = '';
      const box = el('pre'); box.textContent = k.key; box.id = 'newKey';
      const copy = Object.assign(el('button', '', 'Copy'), {type: 'button'});
      copy.onclick = () => navigator.clipboard.writeText(k.key).then(() => { copy.textContent = 'Copied'; });
      shown.append(el('p', 'ok', 'Copy this key now. It is not shown again.'), box, copy);
    }
    async function act(fn) { msg.textContent = ''; try { await fn(); await load(); } catch (e) { msg.textContent = e.message; } }
    form.onsubmit = e => {
      e.preventDefault();
      act(async () => {
        const g = groups.value.split(',').map(s => s.trim()).filter(Boolean);
        reveal(await apiJson('/api/keys', {method: 'POST', body: {name: name.value, owner: owner.value.trim() || null, groups: g.length ? g : null,
          expires_days: Number(days.value), scopes: [...scopes.querySelectorAll('input:checked')].map(i => i.value)}}));
        name.value = '';
      });
    };
    async function load() {
      const d = await apiJson('/api/keys');
      if (!scopes.children.length) for (const [k, text] of Object.entries(d.scopes)) {
        const box = Object.assign(el('input'), {type: 'checkbox', value: k, checked: ['query', 'search', 'documents:read'].includes(k)});
        const l = el('label', 'row'); l.title = text; l.append(box, k); scopes.append(l);
      }
      const multi = RAG.me && RAG.me.access_control;
      owner.hidden = !multi || !d.admin; groups.hidden = !multi;
      list.textContent = ''; usage.textContent = '';
      if (!d.keys.length) list.append(el('p', 'muted', 'No keys yet.'));
      else list.append(table(['Key', 'Name', 'Owner', 'Scopes', 'Groups', 'Expires', 'Last used', 'Status', ''], d.keys.map(k => {
        const acts = el('span', 'row');
        if (k.status === 'active') {
          const r = Object.assign(el('button', '', 'Rotate'), {type: 'button', title: 'New secret; the old one works for 24 more hours'});
          r.onclick = () => act(async () => reveal(await apiJson(`/api/keys/${k.id}/rotate`, {method: 'POST'})));
          acts.append(r);
        }
        if (k.status === 'active' || k.status === 'rotating') {
          const x = Object.assign(el('button', '', 'Revoke'), {type: 'button'});
          x.onclick = () => { if (confirm(`Revoke "${k.name}"? Programs that use it stop working at once.`)) act(() => apiJson(`/api/keys/${k.id}`, {method: 'DELETE'})); };
          acts.append(x);
        }
        const day = t => t ? new Date(t * 1000).toLocaleDateString() : '–';
        return [k.prefix, k.name, k.owner, k.scopes.join(', '), k.groups ? k.groups.join(', ') : 'all of the owner\'s', k.expires ? day(k.expires) : 'never', day(k.last_used), k.status, acts];
      })));
      const names = Object.fromEntries(d.keys.map(k => [k.id, k.name]));
      if (!d.usage.length) usage.append(el('p', 'muted', 'No requests yet.'));
      else usage.append(table(['Day', 'Key', {label: 'Requests', num: true}, {label: 'Errors', num: true}, {label: 'From cache', num: true}, {label: 'Tokens in', num: true}, {label: 'Tokens out', num: true}],
        d.usage.map(u => [u.day, names[u.key_id] || u.key_id, u.requests, u.errors, u.cached, u.input_tokens, u.output_tokens])));
    }
    this.show = () => load().catch(e => { msg.textContent = e.message; });
  },
});
