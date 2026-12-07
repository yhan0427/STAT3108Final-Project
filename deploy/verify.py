"""Verify the actual authenticated HTTPS workspace after deployment."""

import argparse
from getpass import getpass
from html.parser import HTMLParser
from io import BytesIO
import os
from pathlib import Path
from urllib.parse import urlsplit

from pypdf import PdfReader
import requests


class WorkspacePage(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.token = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == 'meta' and attributes.get('name') == 'workspace-token':
            self.token = attributes.get('content')


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def has_sec_source(pdf):
    for page in pdf.pages:
        for reference in page.get('/Annots', []):
            action = reference.get_object().get('/A', {})
            if urlsplit(str(action.get('/URI', ''))).hostname == 'www.sec.gov':
                return True
    return False


def verify(origin, password, ca_bundle, check_model):
    auth = ('research', password)
    with requests.Session() as session:
        session.trust_env = False
        session.verify = ca_bundle or True

        def request(method, path, expected=200, authenticated=True, **kwargs):
            response = session.request(method, origin + path, allow_redirects=False,
                                       auth=auth if authenticated else None, timeout=(8, 75), **kwargs)
            expect(response.status_code == expected,
                   f'{method} {path}: expected HTTP {expected}, got {response.status_code}')
            return response

        challenge = request('GET', '/', expected=401, authenticated=False)
        expect(challenge.headers.get('WWW-Authenticate', '').startswith('Basic '), 'Login challenge missing')
        home = request('GET', '/')
        token = WorkspacePage(home.text).token
        expect(token and token != '__WORKSPACE_TOKEN__', 'Workspace session token missing')
        for asset in ('/workspace.css', '/workspace.js'):
            request('GET', asset)
        status = request('GET', '/api/status').json()
        expect(status.get('local_settings') is False, 'Hosted UI must disable local model settings')
        headers = {'Origin': origin, 'X-Workspace-Token': token}
        request('POST', '/api/configure', expected=403, headers=headers, json={})

        portfolio = request('GET', '/api/portfolio/catalogue').json()
        expect(portfolio['default_protocol'] == 'multimodal_matched', 'Matched portfolio replay is unavailable')
        protocol = next(p for p in portfolio['protocols'] if p['id'] == portfolio['default_protocol'])
        scenario = {'protocol': protocol['id'], 'model': protocol['default_model'],
                    'date': protocol['dates'][0], 'weights': next(iter(protocol['presets'].values())),
                    'reveal': True}
        evaluation = request('POST', '/api/portfolio/evaluate', headers=headers, json=scenario).json()
        expect(bool(evaluation.get('decision')), 'Portfolio replay did not return a decision')

        roster = request('GET', '/api/earnings/catalogue').json()
        expect(len(roster['securities']) == 503, 'Expected the full 503-security roster')
        expect(roster['reference_date_forecasts'] == 503, 'Reference-date earnings forecasts are incomplete')
        for ticker, expected_years, expected_pages in [('AAPL', 5, 3), ('PSKY', 0, 2)]:
            selection = {'ticker': ticker, 'date': roster['reference_date']}
            report_path = '/api/earnings/report'
            report = request('GET', report_path, params=selection).json()
            expect(len(report['annual']) == expected_years, f'{ticker}: unexpected annual data coverage')
            expected_pdf = expected_pages
            if check_model and ticker == 'AAPL':
                expect(status.get('configured') is True, 'Model check requested, but no model key is configured')
                reply = request('POST', report_path + '/analysis', headers=headers, json=selection).json()
                expect(reply.get('analysis') and reply.get('brief', {}).get('findings'),
                       'Model response has no cited findings or export token')
                selection['analysis'] = reply['analysis']
                expected_pdf += 1
            response = request('GET', report_path + '.pdf', params=selection)
            expect(response.headers.get('Content-Type') == 'application/pdf', f'{ticker}: incorrect PDF content type')
            expect(f'filename="{ticker}-' in response.headers.get('Content-Disposition', ''),
                   f'{ticker}: incorrect suggested download filename')
            pdf = PdfReader(BytesIO(response.content))
            expect(len(pdf.pages) == expected_pdf and ticker in pdf.pages[0].extract_text(),
                   f'{ticker}: unexpected report pages or ticker')
            expect(has_sec_source(pdf), f'{ticker}: no clickable SEC filing source')
            if selection.get('analysis'):
                last_page = ' '.join(pdf.pages[-1].extract_text().split())
                summary = ' '.join(reply['brief']['summary'].split())
                expect(summary in last_page, 'PDF interpretation differs from the web analysis')
            if expected_years:
                expect('OPERATING MARGIN' in pdf.pages[1].extract_text(), 'Annual indicator page is missing')
            else:
                expect('No eligible original full-year 10-K' in pdf.pages[-1].extract_text(),
                       'Sparse report does not disclose the missing annual history')
    print(f'{origin}: authenticated login, portfolio replay, 503-security roster, AAPL and PSKY PDF exports passed.')
    if check_model:
        print('Model interpretation matched the exported PDF.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('origin', help='Exact HTTPS origin, without a path')
    parser.add_argument('--ca-bundle', type=Path, help='Trust bundle for a private TLS certificate')
    parser.add_argument('--check-model', action='store_true', help='Also run one live model request')
    args = parser.parse_args()
    origin = urlsplit(args.origin)
    if (origin.scheme != 'https' or not origin.hostname or origin.username is not None
            or origin.path or origin.query or origin.fragment):
        parser.error('Pass the exact HTTPS origin, without credentials, path, query or fragment')
    password = os.environ.get('WORKSPACE_PASSWORD') or getpass('Workspace password: ')
    try:
        verify(args.origin, password, str(args.ca_bundle) if args.ca_bundle else None, args.check_model)
    except (RuntimeError, ValueError, KeyError, requests.RequestException) as error:
        parser.exit(1, f'Verification failed: {error}\n')


if __name__ == '__main__':
    main()
