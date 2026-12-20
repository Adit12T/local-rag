// Admin: users and groups, folder access rules, access checker, audit log.
registerMode('admin', {
  init(sec) {
    sec.append(Object.assign(el('div', 'pane'), {id: 'adminPane'}));
    const pane = $('adminPane'), wide = el('div', 'wide'); pane.append(wide);

    // ----- users -----
    const users = el('div', 'card'); users.append(el('h3', '', 'Users'));
    const ulist = el('div'); users.append(ulist);
    const form = el('form', 'row');
    const uName = Object.assign(el('input'), {placeholder: 'name', required: true, maxLength: 64});
    const uPass = Object.assign(el('input'), {type: 'password', placeholder: 'password (10+ characters)', required: true, minLength: 10});
    const uGroups = Object.assign(el('input'), {placeholder: 'groups, comma-separated'});
    const uAdmin = Object.assign(el('input'), {type: 'checkbox'}), lab = el('label', 'row'); lab.append(uAdmin, 'admin');
    const add = Object.assign(el('button', 'primary', 'Add user'), {type: 'submit'});
    const uMsg = el('span', 'muted');
    form.append(uName, uPass, uGroups, lab, add, uMsg); users.append(form);
    form.onsubmit = async e => {
      e.preventDefault(); uMsg.textContent = '';
      try {
        await apiJson('/api/admin/users', {method: 'POST', body: {name: uName.value, password: uPass.value,
          groups: uGroups.value.split(',').map(s => s.trim()).filter(Boolean), admin: uAdmin.checked}});
        uName.value = uPass.value = uGroups.value = ''; uAdmin.checked = false; loadUsers();
      } catch (err) { uMsg.textContent = err.message; uMsg.className = 'bad'; }
    };
    async function loadUsers() {
      const data = await apiJson('/api/admin/users');
      ulist.textContent = '';
      ulist.append(table(['User', 'Groups', 'Role', 'Status', ''], data.users.map(u => {
        const acts = el('span', 'row');
        const g = el('button', '', 'Groups'); g.type = 'button';
        g.onclick = async () => {
          const v = prompt(`Groups for ${u.name} (comma-separated)`, u.groups.join(','));
          if (v == null) return;
          await apiJson(`/api/admin/users/${encodeURIComponent(u.name)}`, {method: 'PATCH', body: {groups: v.split(',').map(s => s.trim()).filter(Boolean)}}).catch(e => alert(e.message));
          loadUsers();
        };
        const d = el('button', '', u.disabled ? 'Enable' : 'Disable'); d.type = 'button';
        d.onclick = async () => { await apiJson(`/api/admin/users/${encodeURIComponent(u.name)}`, {method: 'PATCH', body: {disabled: !u.disabled}}).catch(e => alert(e.message)); loadUsers(); };
        const pw = el('button', '', 'Password'); pw.type = 'button';
        pw.onclick = async () => {
          const v = prompt(`New password for ${u.name} (10+ characters)`); if (!v) return;
          await apiJson(`/api/admin/users/${encodeURIComponent(u.name)}`, {method: 'PATCH', body: {password: v}}).catch(e => alert(e.message));
        };
        const del = el('button', '', 'Delete'); del.type = 'button';
        del.onclick = async () => { if (!confirm(`Delete ${u.name}?`)) return; await apiJson(`/api/admin/users/${encodeURIComponent(u.name)}`, {method: 'DELETE'}).catch(e => alert(e.message)); loadUsers(); };
        acts.append(g, pw, d, del);
        return [u.name, u.groups.join(', ') || '–', u.admin ? 'admin' : 'user', u.disabled ? 'disabled' : 'active', acts];
      })));
    }

    // ----- access rules -----
    const rules = el('div', 'card'); rules.append(el('h3', '', 'Folder access rules'));
    rules.append(el('p', 'muted', 'Each rule gives a folder (and everything under it) to groups. The longest matching path wins. ' +
      'Files that match no rule are readable by the default groups. Uploads are always private to the uploader. ' +
      'Saving re-labels affected files in the background; nothing is re-embedded.'));
    const rlist = el('div'); rules.append(rlist);
    const rbox = Object.assign(el('textarea', 'plain'), {rows: 6, spellcheck: false});
    rbox.style.width = '100%'; rbox.style.fontFamily = 'ui-monospace, monospace';
    rbox.placeholder = '/path/to/folder: group1, group2';
    const save = Object.assign(el('button', 'primary', 'Save rules'), {type: 'button'}), rMsg = el('span', 'muted');
    rules.append(rbox, Object.assign(el('div', 'row'), {}), save, ' ', rMsg);
    async function loadRules() {
      const data = await apiJson('/api/admin/rules');
      rbox.value = data.rules.map(r => `${r.path}: ${r.groups.join(', ')}`).join('\n');
      rlist.textContent = '';
      rlist.append(el('p', 'muted', `Default groups: ${data.default_groups.join(', ')} · Allowed paths: ${data.paths.join(', ')}`));
    }
    save.onclick = async () => {
      rMsg.textContent = '';
      const parsed = rbox.value.split('\n').map(l => l.trim()).filter(Boolean).map(l => {
        const i = l.lastIndexOf(':'); return {path: l.slice(0, i).trim(), groups: l.slice(i + 1).split(',').map(s => s.trim()).filter(Boolean)};
      });
      try { await apiJson('/api/admin/rules', {method: 'PUT', body: {rules: parsed}}); rMsg.textContent = 'Saved; re-labelling files.'; rMsg.className = 'ok'; loadRules(); }
      catch (err) { rMsg.textContent = err.message; rMsg.className = 'bad'; }
    };

    // ----- access check -----
    const check = el('div', 'card'); check.append(el('h3', '', 'Check access'));
    const cUser = Object.assign(el('input'), {placeholder: 'user'}), cPath = Object.assign(el('input'), {placeholder: '/full/path/to/file'});
    cPath.style.flex = '1';
    const cBtn = Object.assign(el('button', '', 'Check'), {type: 'button'}), cOut = el('div', 'muted');
    const crow = el('div', 'row'); crow.append(cUser, cPath, cBtn); check.append(crow, cOut);
    cBtn.onclick = async () => {
      cOut.textContent = '';
      try {
        const r = await apiJson(`/api/admin/check?user=${encodeURIComponent(cUser.value)}&path=${encodeURIComponent(cPath.value)}`);
        cOut.append(el('b', r.allowed ? 'ok' : 'bad', r.allowed ? 'Allowed' : 'Denied'),
          ` · file label: ${r.label}${r.indexed ? '' : ' (not indexed)'} · ${r.user}'s groups: ${r.user_groups.join(', ')}`);
      } catch (err) { cOut.textContent = err.message; }
    };

    // ----- audit -----
    const aud = el('div', 'card'); aud.append(el('h3', '', 'Audit log'));
    const aState = el('p', 'muted'), alist = el('div'); aud.append(aState, alist);
    async function loadAudit() {
      const data = await apiJson('/api/admin/audit?limit=300');
      aState.textContent = data.chain.ok ? `Hash chain intact (${data.chain.rows} rows).` : `Hash chain BROKEN at row ${data.chain.broken_at}: the log was edited.`;
      aState.className = data.chain.ok ? 'ok' : 'bad';
      alist.textContent = '';
      alist.append(table(['Time', 'User', 'Action', 'Resource', 'Result'], data.rows.map(r =>
        [new Date(r.ts * 1000).toLocaleString(), r.user, r.action, r.resource, r.decision])));
    }
    const aRefresh = Object.assign(el('button', '', 'Refresh'), {type: 'button'}); aRefresh.onclick = loadAudit; aud.append(aRefresh);

    wide.append(users, rules, check, aud);
    loadUsers(); loadRules(); loadAudit();
  },
});
