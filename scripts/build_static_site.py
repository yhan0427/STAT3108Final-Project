"""Build a static GitHub Pages snapshot of the workspace with fixed demo examples.

The page, script and styles are the live ones. Every API response the demo path needs is produced by the
real server (run in-process, with no API key) and saved as a file; site/static.js answers the front end's
requests from those files and explains when a request falls outside the snapshot. Research Agent replies come from
scripts/static_site/agent_replies.json, recorded once by scripts/record_agent_replies.py.

    PYTHONPATH=src .venv/bin/python scripts/build_static_site.py site
"""
import hashlib
import json
import shutil
import sys
import threading
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from volrisk.server import Workspace  # noqa: E402

DATE = '2025-11-28'
TICKERS = ['AAPL', 'NVDA', 'MSFT', 'AMZN', 'GOOGL', 'META', 'JPM', 'TSLA', 'WMT', 'HD']
PORTFOLIO = {'protocol': 'multimodal_matched', 'model': 'MM_Ridge_market', 'date': DATE,
             'weights': {t: 0.1 for t in ['CAG', 'LH', 'UDR', 'TXT', 'AEE', 'YUM', 'PKG', 'META', 'OXY', 'EPAM']},
             'target': 0.1, 'cost_bps': 10}
SAMPLES = {
    'NVDA': "NVIDIA's revenue in fiscal 2025 was $130.5 billion, up 126% from the prior year. Net income was $60.1 "
            "billion and the operating margin was 62%. In fiscal 2024, revenue was $60.9 billion.",
    'AAPL': "Apple's revenue in fiscal 2024 was $425 billion, up 7% from the prior year. Net income was $101.2 billion "
            "and the operating margin was 31.5%. In fiscal 2023, revenue was $383.3 billion.",
}
REPLIES = ROOT / 'scripts/static_site/agent_replies.json'
STATUS = {'configured': True, 'model': 'recorded', 'provider': 'OpenAI', 'verified': False, 'local_settings': False}


def canonical(value):
    """Same text as canonical() in static.js: sorted keys, no spaces."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def swap(text, changes):
    """Replace wording that would be wrong in a static page; fail if the source wording has changed."""
    for old, new in changes.items():
        assert old in text, f'workspace wording changed; update the static build: {old}'
        text = text.replace(old, new)
    return text


class Recorder:
    def __init__(self, server, out):
        self.base = f'http://127.0.0.1:{server.server_port}'
        self.headers = {'Origin': self.base, 'X-Workspace-Token': server.token, 'Content-Type': 'application/json'}
        self.out, self.files = out, {}

    def save(self, key, data, suffix):
        name = 'r/' + hashlib.sha1(key.encode()).hexdigest()[:16] + suffix
        (self.out / name).write_bytes(data)
        self.files[key] = name

    def get(self, path, query=None, suffix='.json'):
        url = path + ('?' + urlencode(query) if query else '')
        with urllib.request.urlopen(urllib.request.Request(self.base + url, headers=self.headers)) as reply:
            self.save(url, reply.read(), suffix)

    def post(self, path, body):
        request = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=self.headers)
        with urllib.request.urlopen(request) as reply:
            self.save(path + '|' + canonical(body), reply.read(), '.json')


def main(out):
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / 'r').mkdir(parents=True)
    server = Workspace(('127.0.0.1', 0), ROOT)
    server.api_key = ''  # The snapshot never calls a model and never contains a key.
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rec = Recorder(server, out)
    try:
        rec.get('/api/portfolio/catalogue')
        rec.get('/api/earnings/catalogue')
        for ticker in TICKERS:
            query = {'ticker': ticker, 'date': DATE}
            rec.get('/api/earnings/company', query)
            rec.get('/api/earnings/report', query)
            rec.get('/api/earnings/report.pdf', query, suffix='.pdf')
            print('recorded', ticker, flush=True)
        for reveal in (False, True):
            rec.post('/api/portfolio/evaluate', {**PORTFOLIO, 'reveal': reveal})
        for ticker, text in SAMPLES.items():
            rec.post('/api/factcheck', {'ticker': ticker, 'answer_model': 'gpt-4.1-mini', 'text': text})
    finally:
        server.shutdown()
    for key, reply in json.loads(REPLIES.read_text()).items():
        rec.save(key, json.dumps(reply, ensure_ascii=False).encode(), '.json')
    source = ROOT / 'src/volrisk'
    html = (source / 'workspace.html').read_text()
    html = html.replace('__WORKSPACE_TOKEN__', 'static')
    html = html.replace('<link rel="stylesheet" href="/workspace.css"><script src="/workspace.js" defer></script>',
                        '<link rel="stylesheet" href="workspace.css"><script src="static.js"></script>'
                        '<script src="workspace.js" defer></script>')
    assert 'src="static.js"' in html, 'workspace.html head changed; update the static build'
    html = swap(html, {
        'Questions and the selected evidence are sent to OpenAI. The server reads the key from its environment or a '
        'local .env file; it is never entered in the page.':
            'Static demo: choose a suggested question to read a recorded reply. Replies are recorded for the default '
            'portfolio, NVDA and AAPL, and nothing is sent to a model. To ask your own question, run the app locally.',
        'placeholder="What would you like to investigate?"': 'placeholder="Choose a suggested question below."'})
    (out / 'index.html').write_text(html)
    script = swap((source / 'workspace.js').read_text(), {
        'Key configured, first reply not yet verified': 'Recorded replies',
        "'OpenAI reply received, '": "'Recorded reply, '",
        'Requesting an evidence-grounded explanation…': 'Loading the recorded reply…',
        'Explanation received; review cited evidence.': 'Recorded reply; review cited evidence.'})
    (out / 'workspace.js').write_text(script)
    shutil.copy(source / 'workspace.css', out / 'workspace.css')
    shutil.copy(ROOT / 'scripts/static_site/static.js', out / 'static.js')
    manifest = {'date': DATE, 'tickers': TICKERS, 'status': STATUS, 'files': rec.files}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    (out / '.nojekyll').write_text('')
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    print(f'Static site in {out}: {len(rec.files)} responses, {size / 1e6:.1f} MB')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'site')
