import copy
import json
from pathlib import Path
import pytest
from volrisk.copilot import RiskEvidence,explain,PROTOCOLS

@pytest.fixture(scope='module')
def evidence():
    root=Path(__file__).resolve().parents[1]
    artifacts=[root/'results/ROBUSTNESS_V2.csv',*[root/f'results/robustness/v2/{p}/predictions.csv' for p in PROTOCOLS]]
    if not all(p.exists() for p in artifacts): pytest.skip('Generate local V2 empirical forecasts before running artifact integration tests')
    return RiskEvidence(root)

def test_future_outcomes_absent_until_revealed(evidence):
    context=evidence.context('static_matched','2024-01-02','LSTM_market','AAPL')
    raw=json.dumps(context)
    assert 'selected_actual_volatility_pct' not in raw
    assert 'actual_top5' not in raw
    assert 'model_top5_overlap' not in raw
    assert 'qlike' not in raw.lower()  # Later-period scores cannot guide ex-ante review.
    revealed=evidence.context('static_matched','2024-01-02','LSTM_market','AAPL',True)
    assert revealed['evidence'][-1]['id']=='E7'

def test_watchlist_uses_selected_model_not_future_labels(evidence):
    context=evidence.context('static_matched','2024-01-02','LSTM_market','AAPL')
    observed=context['evidence'][1]['data']
    actual=evidence.frames['static_matched'].query('date == "2024-01-02"').sort_values(['LSTM_market','ticker'],ascending=[False,True]).head(5)
    assert [r['ticker'] for r in observed]==actual.ticker.tolist()
    assert len(observed)==5

def test_holdout_context_uses_its_own_cohort(evidence):
    c=evidence.context('unseen_companies','2024-01-02','LSTM_market','AAPL')
    assert c['evidence'][0]['data']['cohort_size']==8
    assert evidence.day_payload('unseen_companies','2024-01-02','LSTM_market')['random_top5_overlap']==.625

def test_invalid_selection_is_rejected(evidence):
    with pytest.raises(ValueError): evidence.context('static_matched','2099-01-01','LSTM_market','AAPL')
    with pytest.raises(ValueError): evidence.context('unseen_companies','2024-01-02','LSTM_market','NVDA')

def response(brief,status=200):
    class Reply:
        status_code=status
        def json(self): return {'id':'mock-only','status':'completed','output':[{'content':[{'type':'output_text','text':json.dumps(brief)}]}]}
    return Reply()

BRIEF={'summary':'Review the selected evidence.','findings':[{'text':'Models disagree on relative risk.','evidence_ids':['E4']}],'next_steps':['Inspect public filings before making a decision.'],'limitations':['Price direction is unavailable.']}

def test_real_api_contract_with_mock_transport_and_no_retention(evidence):
    context=evidence.context('static_matched','2024-01-02','LSTM_market','AAPL')
    def transport(url,**kwargs):
        assert url=='https://api.openai.com/v1/responses'
        assert kwargs['json']['store'] is False
        assert kwargs['json']['text']['format']['strict'] is True
        assert 'actual_top5' not in kwargs['json']['input']
        return response(BRIEF)
    result=explain('Explain this view',context,'test-placeholder',transport=transport)
    assert result['brief']==BRIEF
    assert 'test-placeholder' not in json.dumps(result)

@pytest.mark.parametrize('bad', ['bad_citation','numeric_prose'])
def test_unsupported_citations_and_numbers_are_blocked(evidence,bad):
    brief=copy.deepcopy(BRIEF)
    if bad=='bad_citation': brief['findings'][0]['evidence_ids']=['E7']
    else: brief['summary']='Volatility will rise 99%.'
    with pytest.raises(RuntimeError):
        explain('Explain',evidence.context('static_matched','2024-01-02','LSTM_market','AAPL'),'test-placeholder',transport=lambda *a,**k:response(brief))

def test_missing_key_never_creates_fake_answer(evidence):
    with pytest.raises(RuntimeError,match='not configured'):
        explain('Explain',evidence.context('static_matched','2024-01-02','LSTM_market','AAPL'),'')

def test_provider_error_does_not_echo_secrets(evidence):
    with pytest.raises(RuntimeError,match='rejected this API key') as error:
        explain('Explain',evidence.context('static_matched','2024-01-02','LSTM_market','AAPL'),'secret-placeholder',transport=lambda *a,**k:response({},401))
    assert 'secret-placeholder' not in str(error.value)

def test_filing_names_and_evidence_ids_are_not_numeric_claims(evidence):
    brief=copy.deepcopy(BRIEF)
    brief['findings'][0]['text']='The latest 10-K, summarized in E4, supports this; S&P 500 peers differ.'
    result=explain('Explain',evidence.context('static_matched','2024-01-02','LSTM_market','AAPL'),'test-placeholder',transport=lambda *a,**k:response(brief))
    assert result['brief']==brief

def test_numeric_prose_gets_one_rewrite_request(evidence):
    bad=copy.deepcopy(BRIEF);bad['summary']='Volatility will rise 99%.'
    calls=[]
    def transport(url,**kwargs):
        calls.append(json.loads(kwargs['json']['input']))
        return response(bad if len(calls)==1 else BRIEF)
    result=explain('Explain',evidence.context('static_matched','2024-01-02','LSTM_market','AAPL'),'test-placeholder',transport=transport)
    assert result['brief']==BRIEF and len(calls)==2
    assert 'previous_answer_problem' not in calls[0] and 'previous_answer_problem' in calls[1]

def test_numeric_finding_heading_gets_a_rewrite_request(evidence):
    bad=copy.deepcopy(BRIEF);bad['findings'][0]['heading']='Risk up 40%'
    good=copy.deepcopy(BRIEF);good['findings'][0]['heading']='Where the risk comes from'
    calls=[]
    def transport(url,**kwargs):
        calls.append(kwargs['json'])
        return response(bad if len(calls)==1 else good)
    result=explain('Explain',evidence.context('static_matched','2024-01-02','LSTM_market','AAPL'),'test-placeholder',transport=transport)
    assert result['brief']==good and len(calls)==2
    assert 'heading' in calls[0]['text']['format']['schema']['properties']['findings']['items']['required']

def test_charts_come_from_evidence_and_unknown_ids_are_dropped(evidence):
    from volrisk.agent_charts import chart_catalog
    context=evidence.context('static_matched','2024-01-02','LSTM_market','AAPL')
    catalog=chart_catalog(context['evidence'])
    assert catalog and all(c['id']==f'C{i}' for i,c in enumerate(catalog,1))
    watch={w['ticker']:w for w in next(e for e in context['evidence'] if e['id']=='E2')['data']}
    first=catalog[0]
    for label,value in zip(first['labels'],first['series'][0]['values']):
        assert value==round(watch[label]['forecast_volatility_pct'],2)
    brief=copy.deepcopy(BRIEF);brief['charts']=['C9','C1','C1','X']
    calls=[]
    def transport(url,**kwargs):
        calls.append(kwargs['json']);return response(brief)
    result=explain('Explain',context,'test-placeholder',transport=transport)
    assert [c['id'] for c in result['charts']]==['C1']
    sent=json.loads(calls[0]['input'])['available_charts']
    assert [c['id'] for c in sent]==[c['id'] for c in catalog] and 'series' not in sent[0]

def test_company_charts_copy_annual_and_peer_values():
    from volrisk.agent_charts import chart_catalog
    evidence=[{'id':'E10','label':'Annual','data':{'periods':[
                  {'fiscal_year':2023,'metrics':{'revenue':{'value':100e9},'operating_income':{'value':20e9}}},
                  {'fiscal_year':2024,'metrics':{'revenue':{'value':120e9},'operating_income':{'value':30e9}}}]}},
              {'id':'E13','label':'Peers','data':{'median':{'growth':.05,'margin':.1,'vol':.3,'pe':20},'table':[
                  {'ticker':'AAA','self':True,'growth':.2,'margin':.25,'vol':.28,'pe':30},
                  {'ticker':'BBB','self':False,'growth':.1,'margin':None,'vol':.3,'pe':15}]}}]
    by_title={c['title']:c for c in chart_catalog(evidence)}
    revenue=by_title['Revenue and operating income by fiscal year']
    assert revenue['labels']==['FY2023','FY2024'] and revenue['series'][0]['values']==[100.0,120.0]
    assert by_title['Operating margin by fiscal year']['series'][0]['values']==[20.0,25.0]
    assert by_title['AAA vs sector median']['series'][1]['values']==[5.0,10.0,30.0]
    assert 'Similar-size sector peers: growth and margin' not in by_title  # one usable peer row is not a comparison


def test_fiscal_years_and_quarters_are_not_numeric_prose():
    from volrisk.copilot import has_numeric_prose
    brief=copy.deepcopy(BRIEF);brief['findings'][0]['text']='Revenue rose from FY2022 to FY2024 and dipped in Q3.'
    assert not has_numeric_prose(brief)
    brief['findings'][0]['text']='Margin reached 42 percent.'
    assert has_numeric_prose(brief)


def test_chart_ids_and_horizon_term_are_not_numeric_prose():
    from volrisk.copilot import has_numeric_prose
    brief=copy.deepcopy(BRIEF);brief['findings'][0]['text']='See chart C1 and E2 for the 20-day risk view.'
    assert not has_numeric_prose(brief)
    brief['findings'][0]['text']='Risk is 18 percent.'
    assert has_numeric_prose(brief)

def test_quantities_spelled_out_count_as_numeric_prose():
    from volrisk.copilot import has_numeric_prose
    brief=copy.deepcopy(BRIEF)
    for text in ['It holds about eighty-eight percent in stocks.','Net income was two billion dollars.']:
        brief['findings'][0]['text']=text
        assert has_numeric_prose(brief)
    brief['findings'][0]['text']='The twenty-trading-day forecast is higher than one recent measure.'
    assert not has_numeric_prose(brief)
