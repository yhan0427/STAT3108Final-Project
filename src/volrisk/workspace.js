'use strict';
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name=workspace-token]').content;
const names={Ridge_sequence_market:'Sequence Ridge · market',Boosting_market:'Boosting · market',LSTM_market:'LSTM · market',LSTM_missingness:'LSTM · coverage control',LSTM_fundamentals:'LSTM · full financials'};
names.MM_Timestral5M='Timestral 5M · retrospective transfer';
const protocols={multimodal_matched:'2024–25 / financial + text',static_matched:'2024–25 · preliminary 30-stock study',origin_2020:'2020 · stress window',origin_2022:'2022 · annual window',origin_2024:'2024 · annual window'};
for(const b of ['Ridge','LSTM'])for(const [g,label]of Object.entries({market:'market',financial:'financial values',text:'financial text',all:'all information',financial_control:'financial metadata',text_control:'text metadata',financial_text_control:'financial + text metadata',filing_age:'filing age only'}))names[`MM_${b}_${g}`]=`${b} · ${label}`;
const colors={buy_hold:'#f0f4fc',fixed_half:'#7895b8',fixed_validation:'#7895b8',historical:'#79cbb9',forecast:'#9bc6ff'};
let catalogue,result=null,applied=null,version=0,asking=false;
let agentMode='portfolio',companySelection=null,companyResult=null,companyRequest=0,agentVersion=0;
let portfolioBrief=null;
const usd=new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',notation:'compact',maximumFractionDigits:2});
const money=value=>value==null?'—':usd.format(value);
const methodNames={expanding_ridge:'Expanding Ridge',quarterly_persistence:'Last-quarter persistence',
 alternate_metric_persistence:'Alternate metric · persistence',successor_run_rate:'Post-merger run-rate'};
const earningsMethod=row=>methodNames[row.method]||row.method;
const pct=v=>v===null?'—':(v*100).toFixed(1)+'%';
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
async function api(path,body){const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json','X-Workspace-Token':token},body:JSON.stringify(body)}:{});const data=await r.json();if(!r.ok)throw new Error(data.error||'Request failed');return data;}
function resetContext(){agentVersion++;$('messages').replaceChildren();$('chatStatus').textContent='';}
function available(){
 const ready=agentMode==='company'?!!companySelection:!!applied;
 $('send').disabled=!ready||asking;
 $('export').disabled=!applied;
 $('usePortfolioContext').disabled=!applied;
 $('useCompanyContext').disabled=!companySelection;
 $('usePortfolioContext').setAttribute('aria-pressed',String(agentMode==='portfolio'));
 $('useCompanyContext').setAttribute('aria-pressed',String(agentMode==='company'));
 document.querySelectorAll('[data-question]').forEach(b=>{
  b.hidden=!!b.dataset.scope && b.dataset.scope!==agentMode;
  b.disabled=!ready||asking;
 });
}
function inspectEvidence(context){
 $('evidence').replaceChildren();
 for(const fact of context?.evidence||[]){
  const details=el('details');
  details.append(el('summary',fact.id+' · '+fact.label),el('pre',JSON.stringify(fact.data,null,2)));
  $('evidence').append(details);
 }
}
function useContext(mode){
 agentMode=mode;
 resetContext();
 const active=mode==='company'?companyResult:result;
 $('agentContext').textContent=mode==='company'
  ?(companySelection?companySelection.ticker+' · '+companySelection.date+' · company outlook':'Open a company outlook first.')
  :(active?$('scope').textContent:'Apply a portfolio in Portfolio Lab first.');
 inspectEvidence(active?.context);
 available();
}
function dirty(){version++;$('apply').disabled=false;$('reveal').disabled=false;result=null;applied=null;portfolioBrief=null;if(agentMode==='portfolio')useContext('portfolio');else available();$('decisionView').classList.add('hidden');$('scope').textContent='Portfolio edited. Apply the experiment to update all calculations.';}
function updateSum(){const sum=[...document.querySelectorAll('[data-weight]')].reduce((s,e)=>s+Number(e.value),0);$('weightSum').textContent=sum.toFixed(1)+'% allocated';$('weightSum').classList.toggle('error',Math.abs(sum-100)>.001);}
function addRow(ticker,weight){const tr=el('tr');tr.dataset.ticker=ticker;const cell=el('td',ticker);const amount=el('td'),input=el('input');input.type='number';input.min=0;input.max=100;input.step='any';input.value=weight;input.required=true;input.dataset.weight=ticker;input.setAttribute('aria-label',ticker+' weight percent');input.oninput=()=>{updateSum();dirty();};amount.append(input);const remove=el('td'),button=el('button','Remove','removeHolding subtle');button.type='button';button.setAttribute('aria-label','Remove '+ticker);button.onclick=()=>{tr.remove();updateSum();dirty();};remove.append(button);tr.append(cell,amount,remove);$('holdingsEditor').append(tr);}
function setPreset(){const p=catalogue.protocols.find(p=>p.id===$('protocol').value);const weights=(p.presets||catalogue.presets)[$('preset').value];$('holdingsEditor').replaceChildren();for(const [t,w]of Object.entries(weights))addRow(t,100*w);updateSum();}
function chooseDates(){const p=catalogue.protocols.find(p=>p.id===$('protocol').value);$('date').replaceChildren(...p.dates.map(d=>new Option(d,d)));}
function configureProtocol(){const p=catalogue.protocols.find(p=>p.id===$('protocol').value);$('model').replaceChildren(...(p.models||catalogue.models).map(m=>new Option(names[m]||m,m)));$('model').value=p.default_model||catalogue.default_model;$('preset').replaceChildren(...Object.keys(p.presets||catalogue.presets).map(k=>new Option(k,k)));$('addTicker').replaceChildren(...(p.tickers||catalogue.tickers).map(t=>new Option(t,t)));setPreset();chooseDates();$('universeScope').textContent=p.companies+'-stock research cohort';$('sourceScope').textContent=p.source_note||'Saved preliminary forecasts; no live market feed.';}
function selection(reveal=false){const weights={};document.querySelectorAll('[data-weight]').forEach(e=>weights[e.dataset.weight]=Number(e.value)/100);return {protocol:$('protocol').value,model:$('model').value,date:$('date').value,weights,target:Number($('target').value)/100,cost_bps:Number($('cost').value),reveal};}
async function load(reveal=false){const current=++version;const body=selection(reveal);result=null;applied=null;portfolioBrief=null;if(agentMode==='portfolio')useContext('portfolio');else available();$('decisionView').classList.add('hidden');$('loadError').textContent='';$('scope').textContent='Calculating portfolio risk and scenario evidence…';$('apply').disabled=true;$('reveal').disabled=true;try{const data=await api('/api/portfolio/evaluate',body);if(current!==version)return;result=data;applied=body;draw();available();}catch(e){if(current===version){$('loadError').textContent=e.message;$('scope').textContent='Correct the experiment inputs and apply again.';}}finally{if(current===version){$('apply').disabled=false;$('reveal').disabled=false;}}}
function draw(){const d=result.decision;$('decisionView').classList.remove('hidden');$('metricRisk').textContent=pct(d.forecast.volatility);$('metricHistorical').textContent=pct(d.historical.volatility);$('metricEquity').textContent=pct(d.forecast.equity_fraction);$('metricCash').textContent=pct(d.forecast.cash_fraction);$('scope').textContent=`Decision at ${d.date} close · ${d.holdings.length} holdings · ${names[applied.model]} · ${result.revealed?'historical outcomes revealed':'future outcomes hidden'}`;$('executionNote').textContent='Signal: '+d.date+' close. Simulated execution: '+d.execution_date+' close. New holdings earn returns after execution.';
 $('allocationBars').replaceChildren();for(const [label,x,color]of [['Historical-risk rule',d.historical,colors.historical],['Forecast-risk rule',d.forecast,colors.forecast]]){const box=el('div',undefined,'allocation');const head=el('div',undefined,'sectionhead');head.append(el('span',label),el('strong',pct(x.equity_fraction)+' equity'));const track=el('div',undefined,'exposureTrack'),fill=el('div');fill.style.width=(x.equity_fraction*100)+'%';fill.style.background=color;track.append(fill);box.append(head,track,el('p',pct(x.cash_fraction)+' cash · estimated scaled volatility '+pct(x.scaled_volatility),'hint'));$('allocationBars').append(box);}
 $('contributions').replaceChildren();for(const h of [...d.holdings].sort((a,b)=>b.risk_contribution-a.risk_contribution)){const tr=el('tr');tr.append(el('td',h.ticker),el('td',pct(h.weight)),el('td',pct(h.risk_contribution)));$('contributions').append(tr);}
 $('reveal').textContent=result.revealed?'Hide historical results':'Reveal historical results';$('historyView').classList.toggle('hidden',!result.revealed);
 if(result.revealed){const b=result.backtest;$('historyScope').textContent=`Full selected period: ${b.start} to ${b.end}. Net of initial entry and subsequent trading costs; open holdings marked to market at the end.`;$('strategyScores').replaceChildren();$('chartLegend').replaceChildren();for(const [k,s]of Object.entries(b.strategies)){const m=s.metrics,tr=el('tr');tr.append(el('td',s.label),...['total_return','realized_volatility','max_drawdown','risk_target_mae','mean_equity_fraction','turnover','cost_initial_capital'].map(x=>el('td',x==='risk_target_mae'?(m[x]*100).toFixed(2)+' pp':x==='cost_initial_capital'?(m[x]*100).toFixed(2)+'%':pct(m[x]))));$('strategyScores').append(tr);const item=el('span',s.label);item.style.color=colors[k];$('chartLegend').append(item);}$('simulationDetails').textContent=JSON.stringify({assumptions:result.assumptions,metrics:Object.fromEntries(Object.entries(b.strategies).map(([k,s])=>[k,s.metrics]))},null,2);chart(b.strategies);}
 drawPortfolioEarnings(result.earnings);
 if(agentMode==='portfolio')useContext('portfolio');
}
function svg(tag,attrs){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);return n;}
function chart(strategies){const paths=Object.values(strategies).map(s=>s.path),values=paths.flatMap(p=>p.map(x=>x.nav));const low=Math.min(1,...values)*.96,high=Math.max(1,...values)*1.04;const width=900,height=260,left=48,right=18,top=18,bottom=32;const X=i=>left+i/(paths[0].length-1)*(width-left-right),Y=v=>top+(high-v)/(high-low)*(height-top-bottom);const root=svg('svg',{viewBox:`0 0 ${width} ${height}`,width:'100%'});for(let i=0;i<4;i++){const val=low+(high-low)*i/3,y=Y(val);root.append(svg('line',{x1:left,y1:y,x2:width-right,y2:y,stroke:'#c6dbf225'}));const text=svg('text',{x:0,y:y+4,fill:'#bbcee5','font-size':12});text.textContent=val.toFixed(2)+'×';root.append(text);}for(const[k,s]of Object.entries(strategies))root.append(svg('polyline',{points:s.path.map((p,i)=>X(i)+','+Y(p.nav)).join(' '),fill:'none',stroke:colors[k],'stroke-width':k==='forecast'?2.7:1.8}));for(const[i,anchor]of [[0,'start'],[paths[0].length-1,'end']]){const text=svg('text',{x:X(i),y:height-5,fill:'#bbcee5','font-size':12,'text-anchor':anchor});text.textContent=paths[0][i].date;root.append(text);}$('wealthChart').replaceChildren(root);}
async function ask(question){const company=agentMode==='company',selection=company?companySelection:applied;if(asking||!selection)return;asking=true;available();const current=agentVersion,body={...selection,question};$('chatStatus').textContent='Requesting an evidence-grounded explanation…';$('messages').append(el('div',question,'message user'));try{const reply=await api(company?'/api/earnings/chat':'/api/portfolio/chat',body);if(current!==agentVersion)return;if(!company)portfolioBrief=reply;const box=el('div',undefined,'message');box.append(el('p',reply.brief.summary));for(const f of reply.brief.findings)box.append(el('p',f.text),el('span',f.evidence_ids.join(' · '),'cite'));for(const[title,items]of [['Next investigation steps',reply.brief.next_steps],['Limits',reply.brief.limitations]]){box.append(el('h3',title));const ul=el('ul');for(const item of items)ul.append(el('li',item));box.append(ul);}$('messages').append(box);$('chatStatus').textContent='Explanation received; review cited evidence.';$('aiStatus').textContent='OpenAI reply received · '+reply.model;}catch(e){if(current===agentVersion){$('messages').append(el('div',e.message,'message error'));$('chatStatus').textContent='No AI answer generated.';}}finally{asking=false;available();}}
function exportBrief(){if(!result||!applied)return;const lines=['# Portfolio Risk Lab — experiment brief','',JSON.stringify({selection:applied,...result.context,ai_interpretation:portfolioBrief?.brief||null},null,2)];const url=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/markdown;charset=utf-8'}));const a=el('a');a.href=url;a.download='portfolio-risk-'+applied.date+'.md';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function init(){available();try{catalogue=await api('/api/portfolio/catalogue');for(const p of catalogue.protocols)$('protocol').add(new Option(protocols[p.id]||p.label||p.id,p.id));$('protocol').value=catalogue.default_protocol||'static_matched';configureProtocol();await load();const status=await api('/api/status');$('apiModel').value=status.model;$('aiStatus').textContent=status.configured?'Key configured · first reply not yet verified':'AI not connected · calculations and export are available';}catch(e){$('loadError').textContent=e.message;}}
$('portfolioForm').onsubmit=e=>{e.preventDefault();load(false);};$('preset').onchange=()=>{setPreset();dirty();};$('addHolding').onclick=()=>{const t=$('addTicker').value;if(document.querySelector(`[data-weight="${t}"]`))return;addRow(t,0);updateSum();dirty();};$('protocol').onchange=()=>{configureProtocol();dirty();};for(const id of ['date','model','target','cost'])$(id).addEventListener('input',dirty);$('reveal').onclick=()=>load(!result?.revealed);$('export').onclick=exportBrief;
$('jumpAssistant').onclick=()=>{useContext('portfolio');openDrawer();};$('settingsToggle').onclick=()=>{showPage('agent');const hidden=$('settings').classList.toggle('hidden');$('settingsToggle').setAttribute('aria-expanded',String(!hidden));};$('chatForm').onsubmit=e=>{e.preventDefault();const q=$('question').value.trim();if(q){$('question').value='';ask(q);}};document.querySelectorAll('[data-question]').forEach(b=>b.onclick=()=>ask(b.dataset.question));
$('settingsForm').onsubmit=async e=>{e.preventDefault();try{const r=await api('/api/configure',{api_key:$('apiKey').value,model:$('apiModel').value});$('apiKey').value='';$('settingsStatus').textContent=r.configured?'Key configured in server memory; send a question to verify access.':'Key cleared.';$('aiStatus').textContent=r.configured?'Key configured · awaiting first reply':'AI not connected';}catch(e){$('settingsStatus').textContent=e.message;}};
function closeDrawer(){if($('drawerBody').contains($('assistantPanel')))$('agentHost').prepend($('assistantPanel'));$('chatDrawer').classList.add('hidden');$('jumpAssistant').setAttribute('aria-expanded','false');}
function showPage(page){if(!['home','earnings','agent','about'].includes(page))page='home';closeDrawer();for(const [key,id]of Object.entries({home:'pageHome',earnings:'pageEarnings',agent:'pageAgent',about:'pageAbout'}))$(id).classList.toggle('hidden',key!==page);document.querySelectorAll('[data-page]').forEach(b=>{const active=b.dataset.page===page;b.setAttribute('aria-selected',String(active));b.tabIndex=active?0:-1;});$('jumpAssistant').classList.toggle('hidden',page!=='home');history.replaceState(null,'','#'+page);window.scrollTo({top:0});}
function openDrawer(){$('drawerBody').append($('assistantPanel'));$('chatDrawer').classList.remove('hidden');$('jumpAssistant').setAttribute('aria-expanded','true');$('question').focus({preventScroll:true});}
document.querySelectorAll('[data-page]').forEach(b=>{b.onclick=()=>showPage(b.dataset.page);b.onkeydown=e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();const tabs=[...document.querySelectorAll('[data-page]')];let index=tabs.indexOf(b);index=e.key==='Home'?0:e.key==='End'?tabs.length-1:(index+(e.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;tabs[index].click();tabs[index].focus();}};});
$('closeDrawer').onclick=()=>{closeDrawer();$('jumpAssistant').focus();};$('openFullAgent').onclick=()=>showPage('agent');document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('chatDrawer').classList.contains('hidden')){closeDrawer();$('jumpAssistant').focus();}});

function drawPortfolioEarnings(summary){
 $('portfolioEarningsSummary').textContent=`${summary.covered_count} of ${summary.holdings.length} holdings · ${pct(summary.covered_weight)} of stock weight covered as of ${summary.date}. Amounts are issuer-level USD estimates. Accounting scope is shown for each holding.`;
 $('portfolioEarningsRows').replaceChildren(...summary.holdings.map(row=>{
  const tr=el('tr');
  tr.append(el('th',row.ticker),el('td',pct(row.weight)),el('td',money(row.forecast_usd)),
   el('td',money(row.last_quarter_usd)),el('td',row.status==='available'?earningsMethod(row)+' · '+row.metric:row.reason));
  return tr;
 }));
}
async function loadCompany(){
 const request=++companyRequest;
 companySelection=null;
 companyResult=null;
 if(agentMode==='company')useContext('company');
 else available();
 const selection={ticker:$('earningsTicker').value.trim().toUpperCase(),date:$('earningsDate').value};
 $('earningsTicker').value=selection.ticker;
 $('earningsError').textContent='';
 $('companyOutlook').classList.add('hidden');
 try{
  const data=await api('/api/earnings/company?'+new URLSearchParams(selection));
  if(request!==companyRequest)return;
  if(!data.earnings.issuer_id)throw new Error(data.earnings.reason);
  companySelection=selection;
  companyResult=data;
  const e=data.earnings,r=data.risk;
  $('companyTicker').textContent=e.ticker;
  $('companyTitle').textContent=e.company;
  $('companyScope').textContent=e.sector+' / As of '+e.date;
  $('companyForecast').textContent=money(e.forecast_usd);
  $('companyMethod').textContent=e.status==='available'?e.metric+' · '+earningsMethod(e)+' · available '+e.issued_on:e.reason;
  $('companyFiling').textContent=e.status==='available'
   ?`Reported ${money(e.last_quarter_usd)} for the ${e.method==='successor_run_rate'?'54-day successor period':'fiscal quarter'} ended ${e.latest_fiscal_end}.`:'';
  $('companyRisk').textContent=pct(r.forecast??null);
  $('companyRiskSource').textContent=r.status==='available'
   ?`${r.model} · Annualized · trailing volatility ${pct(r.trailing)}`:r.reason;
  const analysis=data.financial_analysis;
  $('companyComparisons').replaceChildren();
  const comparisons=[['Latest reported quarter',analysis.versus_latest_quarter_usd],
   ['Trailing four-quarter mean',analysis.versus_trailing_four_quarter_mean_usd]];
  for(const [label,difference] of comparisons){
   const tr=el('tr');
   tr.append(el('th',label),el('td',difference>0?'+'+money(difference):money(difference)));
   $('companyComparisons').append(tr);
  }
  $('companyAnalysisNote').textContent=analysis.status==='available'
   ?(e.method==='expanding_ridge'?'Differences are in USD, based on the same accounting measure.':
     'Persistence repeats the latest quarter as its forecast.')
   :analysis.reason;
  $('companySource').replaceChildren();
  if(e.accession){
   const source=el('p',undefined,'hint');
   const link=el('a',`SEC filing ${e.latest_filing_date} · ${e.accession}`);
   if(/^CIK[0-9]+$/.test(e.issuer_id)&&/^[0-9]{10}-[0-9]{2}-[0-9]{6}$/.test(e.accession)){
    link.href='https://www.sec.gov/Archives/edgar/data/'+Number(e.issuer_id.slice(3))+'/'+e.accession.replaceAll('-','')+'/'+e.accession+'-index.htm';
    link.target='_blank';link.rel='noopener noreferrer';
   }
   source.append(link);
   if(e.supporting_accession)source.append(' · Also uses '+e.supporting_accession);
   $('companySource').append(source);
  }
  $('companyOutlook').classList.remove('hidden');
  if(agentMode==='company')useContext('company');
  else available();
 }catch(e){if(request===companyRequest)$('earningsError').textContent=e.message;}
}
async function initEarnings(){
 try{
  const data=await api('/api/earnings/catalogue');
  $('earningsSymbols').replaceChildren(...data.securities.map(security=>new Option(security.company,security.ticker)));
  $('earningsDate').min=data.first_date;
  $('earningsDate').max=data.reference_date;
  $('earningsDate').value='2025-11-28';
  $('earningsCoverage').textContent=`${data.securities.length} securities · ${data.issuers} issuers · ${data.reference_date_forecasts} estimates at the ${data.reference_date} reference date`;
  await loadCompany();
 }catch(e){$('earningsError').textContent=e.message;}
}
$('earningsForm').onsubmit=e=>{e.preventDefault();loadCompany();};
$('askCompany').onclick=()=>{useContext('company');showPage('agent');$('question').focus();};
$('askPortfolioEarnings').onclick=()=>{useContext('portfolio');showPage('agent');$('question').focus();};
$('usePortfolioContext').onclick=()=>useContext('portfolio');
$('useCompanyContext').onclick=()=>useContext('company');

showPage(location.hash.slice(1)||"home");init();initEarnings();
