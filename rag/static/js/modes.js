// Loads the mode scripts that the server offers, then builds the tab bar.
(async () => {
  const me = await whoAmI();
  const modes = (me && me.modes) || ['ask'];
  const files = {support: 'support', search: 'search', data: 'data', research: 'research', code: 'code', eval: 'eval', admin: 'admin', api: 'api'};
  await Promise.all(modes.filter(m => files[m]).map(m => new Promise(ok => {
    const s = document.createElement('script'); s.src = `/static/js/${files[m]}.js`; s.onload = ok; s.onerror = ok;
    document.body.append(s);
  })));
  buildTabs(); showMode();
})();
