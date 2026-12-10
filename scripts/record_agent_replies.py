"""Record real Research Agent replies for the static demo.

Asks the running code's own suggested questions once and saves the replies, so scripts/build_static_site.py
can publish them without a key. This calls the model (see OPENAI_API_KEY and OPENAI_MODEL in .env).

    PYTHONPATH=src .venv/bin/python scripts/record_agent_replies.py
"""
import html
import json
import re

from build_static_site import DATE, PORTFOLIO, REPLIES, ROOT, canonical

from volrisk.copilot import explain
from volrisk.server import Workspace, load_local_env

COMPANIES = ['NVDA', 'AAPL']


def suggested(scope):
    page = (ROOT / 'src/volrisk/workspace.html').read_text()
    return [html.unescape(q) for q in re.findall(rf'data-scope="{scope}" data-question="([^"]+)"', page)]


def main():
    load_local_env(ROOT / '.env')
    server = Workspace(('127.0.0.1', 0), ROOT)
    jobs = []
    for reveal in (False, True):
        body = {**PORTFOLIO, 'reveal': reveal}
        context = server.evaluate_portfolio(body)['context']
        jobs += [('/api/portfolio/chat', {**body, 'question': q}, context) for q in suggested('portfolio')]
    for ticker in COMPANIES:
        body = {'ticker': ticker, 'date': DATE}
        context = server.full_company_context(ticker, DATE)[0]['context']
        jobs += [('/api/earnings/chat', {**body, 'question': q}, context) for q in suggested('company')]
    saved = json.loads(REPLIES.read_text()) if REPLIES.exists() else {}
    replies = {}
    for path, body, context in jobs:
        key = path + '|' + canonical(body)
        if key not in saved:
            for attempt in range(3):
                try:
                    reply = explain(body['question'], context, server.api_key, server.model)
                    break
                except RuntimeError as error:
                    print('retry:', error, flush=True)
            else:
                raise SystemExit('No valid reply for ' + key)
            reply.pop('provider_response_id', None)
            saved[key] = reply
        replies[key] = saved[key]
        print('recorded', body.get('ticker', 'portfolio'), body['question'][:50], flush=True)
        REPLIES.write_text(json.dumps({**saved}, indent=1, ensure_ascii=False) + '\n')
    REPLIES.write_text(json.dumps(replies, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
