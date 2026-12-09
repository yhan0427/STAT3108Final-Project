"""Research workspace with loopback and authenticated HTTPS-proxy modes."""
import argparse
import base64
import json
import math
import os
import secrets
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import pandas as pd
from .copilot import RiskEvidence,explain
from .annual_financials import annual_as_of,load_annual,load_shares
from .company_report import build_company_report,report_evidence
from .demo_earnings import EarningsReplay
from .fact_check import ask_model,check_claims,extract_claims,extract_claims_offline
from .research import MarketPanel,research_summary

FACTCHECK_MODELS={'gpt-4.1-mini','gpt-4.1','gpt-4o-mini','gpt-4o','gpt-4.1-nano'}
from .portfolio import PortfolioLab


class WorkspaceAccess:
    def __init__(self, origin=None, password=None):
        self.origin = origin
        self.host = None
        self.authorization = None
        if origin:
            target = urlparse(origin)
            if (target.scheme != 'https' or not target.hostname or target.username is not None or
                    origin != f'https://{target.netloc}' or target.netloc.lower() != target.netloc or
                    target.port == 0):
                raise ValueError('WORKSPACE_ORIGIN must be a lowercase HTTPS origin without a path')
            if not password or len(password) < 24:
                raise ValueError('WORKSPACE_PASSWORD must be a strong password of at least 24 characters')
            self.host = target.netloc
            self.authorization = b'Basic ' + base64.b64encode(f'research:{password}'.encode())

    def permits(self, headers, port, token, mutation):
        hosts = {self.host} if self.origin else {f'127.0.0.1:{port}', f'localhost:{port}'}
        if headers.get('Host') not in hosts:
            return False
        if self.authorization and not secrets.compare_digest(
                headers.get('Authorization', '').encode(), self.authorization):
            return False
        origins = {self.origin} if self.origin else {f'http://{host}' for host in hosts}
        return not mutation or (headers.get('Origin') in origins and
                                secrets.compare_digest(headers.get('X-Workspace-Token','').encode(), token.encode()))


class Workspace(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,root,access=None):
        self.access=access or WorkspaceAccess()
        self.evidence=RiskEvidence(root)
        self.portfolio=PortfolioLab(root,self.evidence)
        self.earnings=EarningsReplay(root)
        self.annual_financials=load_annual(root)
        self.shares=load_shares(root)
        self.market=MarketPanel(root)
        full_path=root/'results/aligned/full-cohort-v1/predictions.csv'
        self.company_risk=pd.DataFrame()
        if full_path.exists():
            saved=pd.read_csv(full_path,usecols=['date','ticker','role','split','Ridge60_calibrated','rv20'])
            self.company_risk=saved.loc[saved.split.eq('test') & saved.role.eq('held_company')]
            self.company_risk=self.company_risk.set_index(['ticker','date'])
            if not self.company_risk.index.is_unique:
                raise ValueError('Duplicate saved company volatility forecast')
        self.token=secrets.token_urlsafe(32)
        self.api_key=os.environ.get('OPENAI_API_KEY','')
        self.model=os.environ.get('OPENAI_MODEL','gpt-4.1-mini')
        self.busy=threading.Semaphore(1)
        self.report_briefs=OrderedDict()
        self.report_lock=threading.Lock()
        super().__init__(address,Handler)

    def evaluate_portfolio(self,body):
        result=self.portfolio.evaluate(body)
        decision=result['decision']
        earnings=self.earnings.portfolio(decision['holdings'],decision['date'])
        result['earnings']=earnings
        result['context']['evidence'].append({'id':'E8','label':'Next-quarter earnings outlook','data':earnings})
        return result

    def research(self,payload,annual):
        summary,group=research_summary(self.market,self.annual_financials,self.shares,payload,annual)
        return summary,group

    def company_context(self,ticker,day):
        earnings=self.earnings.company(ticker,day)
        analysis=self.earnings.company_analysis(earnings)
        risk={'status':'unavailable','date':day,'reason':'No saved volatility forecast for this ticker and date'}
        key=(ticker,day)
        # Each source keeps its own calibration and target window, so the card states them explicitly.
        if key in self.company_risk.index:
            row=self.company_risk.loc[key]
            risk={'status':'available','date':day,'forecast':float(row.Ridge60_calibrated),
                  'trailing':float(row.rv20),'model':'Sequence Ridge, full-cohort held-company study',
                  'calibrated':True,'window':'t+2 to t+21','comparable':True,
                  'basis':'Original-grid Ridge (QLIKE 0.373), validation-calibrated; the audited Ridge '
                          '(0.365) is a separate research result.'}
        else:
            for protocol, model in [('multimodal_matched','MM_Ridge_market'), ('static_matched','Ridge_sequence_market')]:
                frame=self.portfolio.frames.get(protocol)
                if frame is None:
                    continue
                found=frame.loc[frame.ticker.eq(ticker) & frame.date.eq(day)]
                if not found.empty:
                    matched=protocol=='multimodal_matched'
                    risk={'status':'available','date':day,'forecast':float(found.iloc[0][model]),
                          'trailing':float(found.iloc[0].rv20),
                          'model':'Sequence Ridge, matched study' if matched else 'Sequence Ridge, preliminary study',
                          'calibrated':matched,'window':'t+2 to t+21' if matched else 't+1 to t+20',
                          'comparable':matched,
                          'basis':'Matched-study Ridge, validation-calibrated.' if matched else
                                  'Preliminary 30-company study: uncalibrated and a one-day-earlier target window. '
                                  'Not directly comparable with calibrated forecasts; compare it with the trailing value.'}
                    break
        if risk['status']=='available':
            # Show the same recent-volatility measure as the research report (daily prices on or before the date).
            recent=self.market.trailing_vol(ticker,day)
            if recent is not None:
                risk['trailing']=recent
        return {'earnings':earnings,'risk':risk,'financial_analysis':analysis,'context':{'evidence':[
            {'id':'E3','label':'Selected company volatility over 20 trading days, annualized','data':risk},
            {'id':'E8','label':'Selected company next-quarter earnings','data':earnings},
            {'id':'E9','label':'Earnings compared with reported quarters','data':analysis}],
            'provenance':{'context_policy':'Historical forecasts as of the selected date. No realized outcomes.',
                          'earnings':'SEC EDGAR Company Facts'}}}

    def full_company_context(self,ticker,day):
        """Company context with everything the research report uses, as evidence cards E10 to E13."""
        payload=self.company_context(ticker,day)
        earnings=payload['earnings']
        if not earnings.get('issuer_id'):
            return payload,[]
        annual=annual_as_of(self.annual_financials.get(earnings['issuer_id'],[]),earnings['date'])
        report=report_evidence(self.earnings,payload,annual)
        research,_=self.research(payload,annual)
        risk=research.get('risk') or {}
        cards=[{'id':'E10','label':'Annual financials and year-over-year changes',
                'data':{'periods':report['annual'],'changes':report['annual_trends'],'indicators':report['annual_indicators']}},
               {'id':'E11','label':'Quarter history and archived forecast versus reported',
                'data':{'quarters':report['quarters'],'prior':report['prior']}},
               {'id':'E12','label':'Rule-based business verdict, valuation and market risk',
                'data':{'headline':research.get('headline'),'verdict':research.get('verdict'),
                        'fundamentals':research.get('numbers'),'valuation':research.get('valuation'),
                        'beta_one_year':research.get('beta'),'one_year_return':research.get('one_year_return'),
                        'price_risk':{k:risk.get(k) for k in ('label','monthly','percentile','market_median','universe','trailing','annual','source')},
                        'rules':'Growth Strong at or above eight percent, Steady at or above zero; operating margin Strong at or above twenty percent, Steady at or above five; operating cash per sales Strong at or above fifteen percent, Steady at or above five. Price risk compares recent volatility with the S&P 500 roster.'}},
               {'id':'E13','label':'Sector peer comparison (same GICS sector, similar size)',
                'data':research.get('peers')}]
        cards=[c for c in cards if c['data']]
        payload['context']['evidence'].extend(_finite(cards))
        return payload,annual

def _finite(value):
    """Replace NaN and infinity with None so evidence stays valid JSON."""
    if isinstance(value,float):
        return value if math.isfinite(value) else None
    if isinstance(value,dict):
        return {k:_finite(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_finite(v) for v in value]
    return value


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass  # Never log questions, headers or credentials.
    def send(self,status,data,kind='application/json; charset=utf-8',challenge=False):
        raw=json.dumps(data,ensure_ascii=False,allow_nan=False).encode() if isinstance(data,(dict,list)) else data.encode()
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        if challenge:
            self.send_header('WWW-Authenticate','Basic realm="Portfolio Risk Lab", charset="UTF-8"')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(raw)
    def send_company_report(self,payload,annual,brief=None):
        earnings=payload['earnings']
        try:
            research,group=self.server.research(payload,annual)
            report=build_company_report(self.server.earnings,payload,annual,brief,research,group,self.server.market)
        except ImportError:
            return self.send(503,{'error':'PDF export requires the report PDF dependency.'})
        filename=f"{earnings['ticker']}-research-report-{earnings['date']}.pdf"
        self.send_response(200)
        self.send_header('Content-Type','application/pdf')
        self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.send_header('Content-Length',str(len(report)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(report)
    def authorized(self,mutation=False):
        return self.server.access.permits(self.headers,self.server.server_port,self.server.token,mutation)
    def do_GET(self):
        if not self.authorized():
            hosted=bool(self.server.access.origin)
            return self.send(401 if hosted else 403,{'error':'Sign in to Portfolio Risk Lab' if hosted else 'Local access only'},
                             challenge=hosted and self.headers.get('Host')==self.server.access.host)
        path=urlparse(self.path)
        try:
            if path.path=='/':
                html=(Path(__file__).parent/'workspace.html').read_text().replace('__WORKSPACE_TOKEN__',self.server.token)
                return self.send(200,html,'text/html; charset=utf-8')
            if path.path in ['/workspace.js','/workspace.css']:
                file=Path(__file__).parent/path.path.lstrip('/')
                return self.send(200,file.read_text(),'text/javascript; charset=utf-8' if file.suffix=='.js' else 'text/css; charset=utf-8')
            if path.path=='/api/status': return self.send(200,{'configured':bool(self.server.api_key),'model':self.server.model,'provider':'OpenAI','verified':False,'local_settings':not self.server.access.origin})
            if path.path=='/api/catalogue': return self.send(200,self.server.evidence.catalogue())
            if path.path=='/api/portfolio/catalogue': return self.send(200,self.server.portfolio.catalogue())
            if path.path=='/api/earnings/catalogue': return self.send(200,self.server.earnings.catalogue())
            if path.path in {'/api/earnings/company','/api/earnings/report','/api/earnings/report.pdf'}:
                q=parse_qs(path.query)
                payload=self.server.company_context(q['ticker'][0],q['date'][0])
                if path.path != '/api/earnings/company':
                    if not payload['earnings'].get('issuer_id'):
                        return self.send(404,{'error':payload['earnings']['reason']})
                    earnings=payload['earnings']
                    annual=annual_as_of(self.server.annual_financials.get(earnings['issuer_id'],[]),earnings['date'])
                    if path.path.endswith('.pdf'):
                        brief=None
                        if ids:=q.get('analysis'):
                            with self.server.report_lock:
                                saved=self.server.report_briefs.get(ids[0])
                            if not saved or saved[:2] != (earnings['ticker'],earnings['date']):
                                return self.send(409,{'error':'Regenerate the analysis before exporting this report.'})
                            brief={**saved[2],'charts':saved[3]}
                        return self.send_company_report(payload,annual,brief)
                    evidence=report_evidence(self.server.earnings,payload,annual)
                    evidence['research']=self.server.research(payload,annual)[0]
                    return self.send(200,evidence)
                return self.send(200,payload)
            if path.path=='/api/day':
                q=parse_qs(path.query)
                return self.send(200,self.server.evidence.day_payload(q['protocol'][0],q['date'][0],q['model'][0]))
            return self.send(404,{'error':'Not found'})
        except (KeyError,ValueError): return self.send(400,{'error':'Invalid selection'})
    def do_POST(self):
        if not self.authorized(True): return self.send(403,{'error':'Workspace session, origin and access required'})
        if self.path=='/api/configure':
            return self.send(403,{'error':'Model settings come from the server environment (OPENAI_API_KEY or a local .env file)'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=20000: return self.send(413,{'error':'Request too large or empty'})
            body=json.loads(self.rfile.read(size))
            if self.path=='/api/portfolio/evaluate':
                return self.send(200,self.server.evaluate_portfolio(body))
            if self.path=='/api/earnings/report/analysis':
                if not self.server.api_key:
                    return self.send(200,{'configured':False})
                return self.analyze_company_report(body)
            if self.path=='/api/factcheck':
                return self.fact_check(body)
            if self.path not in ['/api/evidence','/api/chat','/api/portfolio/chat','/api/earnings/chat']:
                return self.send(404,{'error':'Not found'})
            if not isinstance(body.get('reveal',False),bool): raise ValueError('Reveal must be boolean')
            if self.path=='/api/portfolio/chat':
                context=self.server.evaluate_portfolio(body)['context']
            elif self.path=='/api/earnings/chat':
                context=self.server.full_company_context(body['ticker'],body['date'])[0]['context']
            else:
                context=self.server.evidence.context(body['protocol'],body['date'],body['model'],body['ticker'],body.get('reveal',False))
            if self.path=='/api/evidence': return self.send(200,context)
            if not self.server.busy.acquire(blocking=False): return self.send(429,{'error':'A model request is already running'})
            try: result=explain(body.get('question',''),context,self.server.api_key,self.server.model)
            finally: self.server.busy.release()
            return self.send(200,result)
        except KeyError: return self.send(400,{'error':'Missing selection or request field'})
        except ValueError as exc: return self.send(400,{'error':str(exc)})
        except RuntimeError as exc: return self.send(503,{'error':str(exc)})
        except Exception: return self.send(500,{'error':'Workspace request failed. No credentials or question text were logged.'})

    def fact_check(self,body):
        """Optionally ask a model a question, then grade every annual figure against SEC filings."""
        ticker=body['ticker']
        security=self.server.earnings.securities.get(ticker) if isinstance(ticker,str) else None
        if not security:
            raise ValueError('Choose a ticker from the reference universe')
        text,question=body.get('text') or '',body.get('question') or ''
        answer_model=body.get('answer_model') or self.server.model
        if (not isinstance(text,str) or not isinstance(question,str) or len(text)>6000 or len(question)>1000 or
                not (text.strip() or question.strip()) or answer_model not in FACTCHECK_MODELS|{self.server.model}):
            raise ValueError('Provide an answer (up to 6,000 characters) or a question, and a supported model')
        asked,extractor=None,self.server.model
        if not self.server.api_key:
            if not text.strip():
                raise RuntimeError('Asking a chatbot live needs an OpenAI API key. Choose Paste an answer to check text without one.')
            claims,extractor=extract_claims_offline(text),'the offline pattern matcher (no API key set)'
        else:
            if not self.server.busy.acquire(blocking=False):
                return self.send(429,{'error':'A model request is already running'})
            try:
                if not text.strip():
                    text=ask_model(question,self.server.api_key,answer_model)
                    asked={'question':question,'model':answer_model}
                claims=extract_claims(text,f"{security['company']} ({ticker})",self.server.api_key,self.server.model)
            finally:
                self.server.busy.release()
        records=self.server.annual_financials.get(security['issuer_id'],[])
        result=check_claims(claims,records,security['issuer_id'])
        return self.send(200,dict(result,ticker=ticker,company=security['company'],answer=text,asked=asked,
                                  extractor=extractor))

    def analyze_company_report(self,body):
        ticker,day=body['ticker'],body['date']
        payload,_=self.server.full_company_context(ticker,day)
        if not payload['earnings'].get('issuer_id'):
            return self.send(404,{'error':payload['earnings']['reason']})
        if not self.server.busy.acquire(blocking=False):
            return self.send(429,{'error':'A model request is already running'})
        try:
            result=explain(REPORT_QUESTION,payload['context'],self.server.api_key,self.server.model)
        finally:
            self.server.busy.release()
        brief,charts=result['brief'],result['charts']
        analysis_id=secrets.token_urlsafe(18)
        with self.server.report_lock:
            self.server.report_briefs[analysis_id]=(ticker,day,brief,charts)
            while len(self.server.report_briefs)>64:
                self.server.report_briefs.popitem(last=False)
        return self.send(200,{'configured':True,'analysis':analysis_id,'brief':brief,'charts':charts})


REPORT_QUESTION=('Write a full research review of this company as of the selected date. Cover the business on the reported '
                 'annual and quarterly numbers, how it compares with sector peers and on valuation, its price risk and the '
                 'volatility forecast, and the next-quarter earnings outlook. Connect these threads, point out where they '
                 'agree or diverge, name data gaps, and list the filing items an investor should verify.')


LOCAL_ENV_KEYS={'OPENAI_API_KEY','OPENAI_MODEL'}


def load_local_env(path):
    """Read OPENAI_API_KEY / OPENAI_MODEL from a git-ignored .env file; real environment variables win."""
    if not path.is_file():
        return []
    loaded=[]
    for line in path.read_text().splitlines():
        name,sep,value=line.strip().partition('=')
        name=name.removeprefix('export ').strip()
        if not sep or name not in LOCAL_ENV_KEYS or os.environ.get(name):
            continue
        value=value.strip().strip('"').strip("'")
        if value:
            os.environ[name]=value
            loaded.append(name)
    return loaded


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8766)
    p.add_argument('--bind',default='127.0.0.1')
    p.add_argument('--root',type=Path,default=Path.cwd())
    args=p.parse_args()
    load_local_env(args.root.resolve()/'.env')
    try:
        access=WorkspaceAccess(os.environ.get('WORKSPACE_ORIGIN'),os.environ.get('WORKSPACE_PASSWORD'))
    except ValueError as error:
        p.error(str(error))
    if args.bind != '127.0.0.1' and not access.origin:
        p.error('A non-loopback bind requires authenticated hosted mode')
    server=Workspace((args.bind,args.port),args.root.resolve(),access)
    print(f"Risk workspace: {access.origin or f'http://127.0.0.1:{server.server_port}'}/",flush=True)
    print('OpenAI key configured' if server.api_key else 'OpenAI key not configured.',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__=='__main__': main()
