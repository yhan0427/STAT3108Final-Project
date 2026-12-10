// Static snapshot: answer the workspace's API requests from saved files built by scripts/build_static_site.py.
(function () {
  const realFetch = window.fetch.bind(window);
  const canonical = v => Array.isArray(v) ? '[' + v.map(canonical).join(',') + ']'
    : v && typeof v === 'object' ? '{' + Object.keys(v).sort().map(k => JSON.stringify(k) + ':' + canonical(v[k])).join(',') + '}'
    : JSON.stringify(v);
  const reply = (status, data) => new Response(JSON.stringify(data), {status, headers: {'Content-Type': 'application/json'}});
  const ready = realFetch('manifest.json').then(r => r.json());
  const local = ' Run the app locally (see the README) for anything else.';
  function miss(path, m) {
    const companies = m.tickers.join(', ');
    if (path.endsWith('/chat')) return 'This static demo has recorded replies to the suggested questions, for the default portfolio, NVDA and AAPL.' + local;
    if (path.startsWith('/api/earnings/')) return `This static demo includes ${companies} as of ${m.date}.` + local;
    if (path === '/api/factcheck') return 'This static demo checks the two sample answers (Load a sample AI answer, with NVDA or AAPL).' + local;
    if (path === '/api/portfolio/evaluate') return `This static demo includes the default 10-stock portfolio as of ${m.date}, with the default settings.` + local;
    return 'This feature needs the live app.' + local;
  }
  window.fetch = async (url, options = {}) => {
    url = String(url);
    if (!url.startsWith('/api/')) return realFetch(url, options);
    const m = await ready, path = url.split('?')[0];
    if (path === '/api/status') return reply(200, m.status);
    if (path === '/api/earnings/report/analysis') return reply(200, {configured: false});
    const method = (options.method || 'GET').toUpperCase();
    const key = method === 'POST' ? path + '|' + canonical(JSON.parse(options.body || '{}')) : url;
    const file = m.files[key];
    return file ? realFetch(file) : reply(404, {error: miss(path, m)});
  };
  document.addEventListener('DOMContentLoaded', async () => {
    const m = await ready;
    const note = document.createElement('p');
    note.className = 'staticBanner';
    note.textContent = `Static demo: ${m.tickers.length} companies as of ${m.date}, the default portfolio, two sample AI answers and recorded Research Agent replies, all from the full app.`;
    note.title = m.tickers.join(', ');
    const style = document.createElement('style');
    style.textContent = '.staticBanner{margin:0;padding:8px 16px;text-align:center;font-size:13px;color:#22293a;background:linear-gradient(145deg,#fff0e4,#d3d3e2 60%,#9faed0)}';
    document.head.append(style);
    document.body.prepend(note);
  });
})();
