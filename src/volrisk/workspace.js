'use strict';
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name=workspace-token]').content;
const names={Ridge_sequence_market:'Sequence Ridge (market)',Boosting_market:'Boosting (market)',LSTM_market:'LSTM (market)',LSTM_missingness:'LSTM (coverage control)',LSTM_fundamentals:'LSTM (full financials)'};
names.MM_Timestral5M='Timestral 5M (retrospective transfer)';
const protocols={multimodal_matched:'2024–25 / financial + text',static_matched:'2024–25, preliminary 30-stock study',origin_2020:'2020, stress window',origin_2022:'2022, annual window',origin_2024:'2024, annual window'};
for(const b of ['Ridge','LSTM'])for(const [g,label]of Object.entries({market:'market',financial:'financial values',text:'financial text',all:'all information',financial_control:'financial metadata',text_control:'text metadata',financial_text_control:'financial + text metadata',filing_age:'filing age only'}))names[`MM_${b}_${g}`]=`${b} (${label})`;
const colors={buy_hold:'#f0f4fc',fixed_half:'#7895b8',fixed_validation:'#7895b8',historical:'#79cbb9',forecast:'#9bc6ff'};
let catalogue,result=null,applied=null,version=0,asking=false;
let agentMode='portfolio',companySelection=null,companyResult=null,companyRequest=0,agentVersion=0;
let portfolioBrief=null, reportAnalysis=null;
const usd=new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',notation:'compact',maximumFractionDigits:2});
const money=value=>value==null?'—':usd.format(value);
const methodNames={expanding_ridge:'Expanding Ridge',quarterly_persistence:'Last-quarter persistence',
 alternate_metric_persistence:'Alternate metric, persistence',successor_run_rate:'Post-merger run-rate'};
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
  details.append(el('summary',fact.id+': '+fact.label),el('pre',JSON.stringify(fact.data,null,2)));
  $('evidence').append(details);
 }
}
function useContext(mode){
 agentMode=mode;
 resetContext();
 const active=mode==='company'?companyResult:result;
 $('agentContext').textContent=mode==='company'
  ?(companySelection?companySelection.ticker+', '+companySelection.date+', company outlook':'Open a company outlook first.')
  :(active?$('scope').textContent:'Apply a portfolio in Risk Weather first.');
 inspectEvidence(active?.context);
 available();
}
function dirty(){version++;$('weatherPanel').classList.add('stale');$('apply').disabled=false;$('reveal').disabled=false;result=null;applied=null;portfolioBrief=null;if(agentMode==='portfolio')useContext('portfolio');else available();$('decisionView').classList.add('hidden');$('scope').textContent='Portfolio edited. Apply the experiment to update all calculations.';}
function updateSum(){const sum=[...document.querySelectorAll('[data-weight]')].reduce((s,e)=>s+Number(e.value),0);$('weightSum').textContent=sum.toFixed(1)+'% allocated';$('weightSum').classList.toggle('error',Math.abs(sum-100)>.001);}
function addRow(ticker,weight){const tr=el('tr');tr.dataset.ticker=ticker;const cell=el('td',ticker);const amount=el('td'),input=el('input');input.type='number';input.min=0;input.max=100;input.step='any';input.value=weight;input.required=true;input.dataset.weight=ticker;input.setAttribute('aria-label',ticker+' weight percent');input.oninput=()=>{updateSum();dirty();};amount.append(input);const remove=el('td'),button=el('button','Remove','removeHolding subtle');button.type='button';button.setAttribute('aria-label','Remove '+ticker);button.onclick=()=>{tr.remove();updateSum();dirty();};remove.append(button);tr.append(cell,amount,remove);$('holdingsEditor').append(tr);}
function setPreset(){const p=catalogue.protocols.find(p=>p.id===$('protocol').value);const weights=(p.presets||catalogue.presets)[$('preset').value];$('holdingsEditor').replaceChildren();for(const [t,w]of Object.entries(weights))addRow(t,100*w);updateSum();}
const STORY_DATE='2025-11-28';
function chooseDates(){const p=catalogue.protocols.find(p=>p.id===$('protocol').value);$('date').replaceChildren(...p.dates.map(d=>new Option(d,d)));const fit=p.dates.filter(d=>d<=STORY_DATE).at(-1);if(fit&&p.dates.at(-1)>=STORY_DATE)$('date').value=fit;}
function configureProtocol(){const p=catalogue.protocols.find(p=>p.id===$('protocol').value);$('model').replaceChildren(...(p.models||catalogue.models).map(m=>new Option(names[m]||m,m)));$('model').value=p.default_model||catalogue.default_model;$('preset').replaceChildren(...Object.keys(p.presets||catalogue.presets).map(k=>new Option(k,k)));$('addTicker').replaceChildren(...(p.tickers||catalogue.tickers).map(t=>new Option(t,t)));setPreset();chooseDates();$('universeScope').textContent=p.companies+'-stock research cohort';$('sourceScope').textContent=p.source_note||'Saved preliminary forecasts; no live market feed.';}
function selection(reveal=false){const weights={};document.querySelectorAll('[data-weight]').forEach(e=>weights[e.dataset.weight]=Number(e.value)/100);return {protocol:$('protocol').value,model:$('model').value,date:$('date').value,weights,target:Number($('target').value)/100,cost_bps:Number($('cost').value),reveal};}
async function load(reveal=false){const current=++version;const body=selection(reveal);result=null;applied=null;portfolioBrief=null;if(agentMode==='portfolio')useContext('portfolio');else available();$('decisionView').classList.add('hidden');$('loadError').textContent='';$('scope').textContent='Calculating portfolio risk and scenario evidence…';$('apply').disabled=true;$('reveal').disabled=true;try{const data=await api('/api/portfolio/evaluate',body);if(current!==version)return;result=data;applied=body;draw();available();}catch(e){if(current===version){$('loadError').textContent=e.message;$('scope').textContent='Correct the experiment inputs and apply again.';}}finally{if(current===version){$('apply').disabled=false;$('reveal').disabled=false;}}}
function draw(){const d=result.decision;$('decisionView').classList.remove('hidden');$('weatherPanel').classList.remove('hidden','stale');$('metricRisk').textContent=pct(d.forecast.volatility);$('metricHistorical').textContent=pct(d.historical.volatility);$('metricEquity').textContent=pct(d.forecast.equity_fraction);$('metricCash').textContent=pct(d.forecast.cash_fraction);$('scope').textContent=`Decision at ${d.date} close, ${d.holdings.length} holdings, ${names[applied.model]}, ${result.revealed?'historical outcomes revealed':'future outcomes hidden'}`;$('executionNote').textContent='Signal: '+d.date+' close. Simulated execution: '+d.execution_date+' close. New holdings earn returns after execution.';
 $('allocationBars').replaceChildren();for(const [label,x,color]of [['Historical-risk rule',d.historical,colors.historical],['Forecast-risk rule',d.forecast,colors.forecast]]){const box=el('div',undefined,'allocation');const head=el('div',undefined,'sectionhead');head.append(el('span',label),el('strong',pct(x.equity_fraction)+' equity'));const track=el('div',undefined,'exposureTrack'),fill=el('div');fill.style.width=(x.equity_fraction*100)+'%';fill.style.background=color;track.append(fill);box.append(head,track,el('p',pct(x.cash_fraction)+' cash, estimated scaled volatility '+pct(x.scaled_volatility),'hint'));$('allocationBars').append(box);}
 $('contributions').replaceChildren();for(const h of [...d.holdings].sort((a,b)=>b.risk_contribution-a.risk_contribution)){const tr=el('tr');tr.append(el('td',h.ticker),el('td',pct(h.weight)),el('td',pct(h.risk_contribution)));$('contributions').append(tr);}
 $('reveal').textContent=result.revealed?'Hide historical results':'Reveal historical results';$('historyView').classList.toggle('hidden',!result.revealed);
 if(result.revealed){const b=result.backtest;$('historyScope').textContent=`Full selected period: ${b.start} to ${b.end}. Net of initial entry and subsequent trading costs; open holdings marked to market at the end.`;$('strategyScores').replaceChildren();$('chartLegend').replaceChildren();for(const [k,s]of Object.entries(b.strategies)){const m=s.metrics,tr=el('tr');tr.append(el('td',s.label),...['total_return','realized_volatility','max_drawdown','risk_target_mae','mean_equity_fraction','turnover','cost_initial_capital'].map(x=>el('td',x==='risk_target_mae'?(m[x]*100).toFixed(2)+' pp':x==='cost_initial_capital'?(m[x]*100).toFixed(2)+'%':pct(m[x]))));$('strategyScores').append(tr);const item=el('span',s.label);item.style.color=colors[k];$('chartLegend').append(item);}$('simulationDetails').textContent=JSON.stringify({assumptions:result.assumptions,metrics:Object.fromEntries(Object.entries(b.strategies).map(([k,s])=>[k,s.metrics]))},null,2);chart(b.strategies);}
 drawWeather();
 drawPortfolioEarnings(result.earnings);
 if(agentMode==='portfolio')useContext('portfolio');
}
function svg(tag,attrs){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);return n;}
function chart(strategies){const paths=Object.values(strategies).map(s=>s.path),values=paths.flatMap(p=>p.map(x=>x.nav));const low=Math.min(1,...values)*.96,high=Math.max(1,...values)*1.04;const width=900,height=260,left=48,right=18,top=18,bottom=32;const X=i=>left+i/(paths[0].length-1)*(width-left-right),Y=v=>top+(high-v)/(high-low)*(height-top-bottom);const root=svg('svg',{viewBox:`0 0 ${width} ${height}`,width:'100%'});for(let i=0;i<4;i++){const val=low+(high-low)*i/3,y=Y(val);root.append(svg('line',{x1:left,y1:y,x2:width-right,y2:y,stroke:'#c6dbf225'}));const text=svg('text',{x:0,y:y+4,fill:'#bbcee5','font-size':12});text.textContent=val.toFixed(2)+'×';root.append(text);}for(const[k,s]of Object.entries(strategies))root.append(svg('polyline',{points:s.path.map((p,i)=>X(i)+','+Y(p.nav)).join(' '),fill:'none',stroke:colors[k],'stroke-width':k==='forecast'?2.7:1.8}));for(const[i,anchor]of [[0,'start'],[paths[0].length-1,'end']]){const text=svg('text',{x:X(i),y:height-5,fill:'#bbcee5','font-size':12,'text-anchor':anchor});text.textContent=paths[0][i].date;root.append(text);}$('wealthChart').replaceChildren(root);}
// Research Agent charts: every value comes from a server evidence card; the model only picks chart ids.
function agentChart(spec){const NS='http://www.w3.org/2000/svg',colors=['#8fbfc8','#d8c3a0'],n=spec.series.length;
const fmt=v=>spec.unit==='%'?v.toFixed(1)+'%':spec.unit==='$B'?(v<0?'−$':'$')+Math.abs(v).toFixed(1)+'B':spec.unit==='pp'?v.toFixed(1)+' pp':spec.unit==='x'?v.toFixed(1)+'x':String(v);
const all=spec.series.flatMap(s=>s.values),lo=Math.min(0,...all),hi=Math.max(0,...all),span=(hi-lo)||1;
const W=560,labelW=150,valueW=70,plotW=W-labelW-valueW,barH=14,gap=3,rowH=n*barH+(n-1)*gap+12,legend=n>1?22:0,H=legend+spec.labels.length*rowH+4;
const x=v=>labelW+(v-lo)/span*plotW,svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.setAttribute('role','img');svg.setAttribute('aria-label',spec.title);
const add=(tag,attrs,text)=>{const e=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;svg.append(e);return e;};
if(n>1)spec.series.forEach((s,i)=>{add('rect',{x:labelW+i*130,y:4,width:10,height:10,rx:2,fill:colors[i]});add('text',{x:labelW+i*130+15,y:13,class:'chartText'},s.name);});
spec.labels.forEach((label,r)=>{const top=legend+r*rowH;add('text',{x:labelW-8,y:top+(rowH-12)/2+4,'text-anchor':'end',class:'chartText'},label);
spec.series.forEach((s,i)=>{const v=s.values[r],y=top+i*(barH+gap),x0=x(Math.min(0,v)),w=Math.max(1,Math.abs(x(v)-x(0)));
add('rect',{x:x0,y,width:w,height:barH,rx:3,fill:colors[i%colors.length]});add('text',{x:x(Math.max(0,v))+5,y:y+barH-3,class:'chartValue'},fmt(v));});});
add('line',{x1:x(0),x2:x(0),y1:legend,y2:H,stroke:'#c2cadd',"stroke-opacity":'.45'});
const box=el('figure',undefined,'agentChart');box.append(el('figcaption','Chart '+spec.id+': '+spec.title,'chartTitle'),svg);box.append(el('span',(spec.note?spec.note+' ':'')+'Source: '+spec.evidence_id+', drawn by the server from the evidence card.','cite'));return box;}
// One layout for every brief (chat and report): each chart sits under the first finding that cites its evidence card.
function renderBrief(box,reply){const charts=[...(reply.charts||[])];box.append(el('p',reply.brief.summary));
for(const f of reply.brief.findings){if(f.heading)box.append(el('h4',f.heading));box.append(el('p',f.text),el('span',f.evidence_ids.join(', '),'cite'));
for(const c of charts.filter(c=>f.evidence_ids.includes(c.evidence_id))){box.append(agentChart(c));charts.splice(charts.indexOf(c),1);}}
for(const c of charts)box.append(agentChart(c));
for(const[title,items]of [['Next steps',reply.brief.next_steps],['Limits',reply.brief.limitations]]){if(!items.length)continue;box.append(el('h3',title));const ul=el('ul');for(const item of items)ul.append(el('li',item));box.append(ul);}}
async function ask(question){const company=agentMode==='company',selection=company?companySelection:applied;if(asking||!selection)return;asking=true;available();const current=agentVersion,body={...selection,question};$('chatStatus').textContent='Requesting an evidence-grounded explanation…';$('messages').append(el('div',question,'message user'));try{const reply=await api(company?'/api/earnings/chat':'/api/portfolio/chat',body);if(current!==agentVersion)return;if(!company)portfolioBrief=reply;const box=el('div',undefined,'message');renderBrief(box,reply);$('messages').append(box);if(company)inspectEvidence({evidence:reply.evidence,provenance:reply.provenance});$('chatStatus').textContent='Explanation received; review cited evidence.';$('aiStatus').textContent='OpenAI reply received, '+reply.model;}catch(e){if(current===agentVersion){$('messages').append(el('div',e.message,'message error'));$('chatStatus').textContent='No AI answer generated.';}}finally{asking=false;available();}}
function exportBrief(){if(!result||!applied)return;const lines=['# Portfolio Risk Lab — experiment brief','',JSON.stringify({selection:applied,...result.context,ai_interpretation:portfolioBrief?.brief||null},null,2)];const url=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/markdown;charset=utf-8'}));const a=el('a');a.href=url;a.download='portfolio-risk-'+applied.date+'.md';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function init(){available();try{catalogue=await api('/api/portfolio/catalogue');for(const p of catalogue.protocols)$('protocol').add(new Option(protocols[p.id]||p.label||p.id,p.id));$('protocol').value=catalogue.default_protocol||'static_matched';configureProtocol();await load();const status=await api('/api/status');aiConfigured=!!status.configured;syncAgentButton();$('aiStatus').textContent=status.configured?'Key configured, first reply not yet verified':'AI not connected, calculations and export are available';}catch(e){$('loadError').textContent=e.message;}}
$('portfolioForm').onsubmit=e=>{e.preventDefault();load(false);};$('preset').onchange=()=>{setPreset();dirty();};$('addHolding').onclick=()=>{const t=$('addTicker').value;if(document.querySelector(`[data-weight="${t}"]`))return;addRow(t,0);updateSum();dirty();};$('protocol').onchange=()=>{configureProtocol();dirty();};for(const id of ['date','model','target','cost'])$(id).addEventListener('input',dirty);$('reveal').onclick=()=>load(!result?.revealed);$('export').onclick=exportBrief;
$('jumpAssistant').onclick=()=>{useContext(location.hash==='#earnings'?'company':'portfolio');openDrawer();};$('chatForm').onsubmit=e=>{e.preventDefault();const q=$('question').value.trim();if(q){$('question').value='';ask(q);}};document.querySelectorAll('[data-question]').forEach(b=>b.onclick=()=>ask(b.dataset.question));
function closeDrawer(){if($('drawerBody').contains($('assistantPanel')))$('agentHost').prepend($('assistantPanel'));$('chatDrawer').classList.add('hidden');$('jumpAssistant').setAttribute('aria-expanded','false');}
function showPage(page){if(!['start','home','earnings','check','agent','about'].includes(page))page='start';if(page==='check')$('checkError').textContent='';closeDrawer();for(const [key,id]of Object.entries({start:'pageStart',home:'pageHome',earnings:'pageEarnings',check:'pageCheck',agent:'pageAgent',about:'pageAbout'}))$(id).classList.toggle('hidden',key!==page);document.querySelectorAll('[data-page]').forEach(b=>{const active=b.dataset.page===page;b.setAttribute('aria-selected',String(active));b.tabIndex=active?0:-1;});currentPage=page;syncAgentButton();history.replaceState(null,'','#'+page);window.scrollTo({top:0});}
function openDrawer(){$('drawerBody').append($('assistantPanel'));$('chatDrawer').classList.remove('hidden');$('jumpAssistant').setAttribute('aria-expanded','true');$('question').focus({preventScroll:true});}
document.querySelectorAll('[data-page]').forEach(b=>{b.onclick=()=>showPage(b.dataset.page);b.onkeydown=e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();const tabs=[...document.querySelectorAll('[data-page]')];let index=tabs.indexOf(b);index=e.key==='Home'?0:e.key==='End'?tabs.length-1:(index+(e.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;tabs[index].click();tabs[index].focus();}};});
$('closeDrawer').onclick=()=>{closeDrawer();$('jumpAssistant').focus();};$('openFullAgent').onclick=()=>showPage('agent');document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('chatDrawer').classList.contains('hidden')){closeDrawer();$('jumpAssistant').focus();}});

function drawPortfolioEarnings(summary){
 $('portfolioEarningsSummary').textContent=`${summary.covered_count} of ${summary.holdings.length} holdings, ${pct(summary.covered_weight)} of stock weight covered as of ${summary.date}. Amounts are issuer-level USD estimates. Accounting scope is shown for each holding.`;
 $('portfolioEarningsRows').replaceChildren(...summary.holdings.map(row=>{
  const tr=el('tr');
  tr.append(el('th',row.ticker),el('td',pct(row.weight)),el('td',money(row.forecast_usd)),
   el('td',money(row.last_quarter_usd)),el('td',row.status==='available'?earningsMethod(row)+', '+row.metric:row.reason));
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
 $('companyReportStatus').textContent='';
 $('companyReport').classList.add('hidden');
 reportAnalysis=null;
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
  $('companyMethod').textContent=e.status==='available'?'Estimated from past quarterly filings, available '+e.issued_on+'.':e.reason;
  $('companyFiling').textContent=e.status==='available'
   ?`Reported ${money(e.last_quarter_usd)} for the ${e.method==='successor_run_rate'?'54-day successor period':'fiscal quarter'} ended ${e.latest_fiscal_end}.`:'';
  $('companyRisk').textContent=pct(r.forecast??null);
  $('companyRiskSource').textContent=r.status==='available'
   ?`Expected price swings over the next 20 trading days. Recent swings: ${pct(r.trailing)} a year.`:r.reason;
  $('companyMethodList').replaceChildren(...[
   e.status==='available'?`Earnings estimate: ${e.metric}, ${earningsMethod(e)}.`:null,
   r.status==='available'?`Volatility model: ${r.model}, ${r.calibrated?'calibrated on validation data':'uncalibrated'}, trading sessions ${r.window}.`:null,
   e.accession?`Latest filing accession ${e.accession}`+(e.supporting_accession?`, also uses ${e.supporting_accession}.`:'.'):null
  ].filter(Boolean).map(t=>el('li',t)));
  const badge=$('companyRiskBadge'), basis=$('companyRiskBasis');
  badge.textContent=r.status==='available'?(r.comparable?'Tested forecast':'Early estimate'):'';badge.title=r.comparable?'Calibrated and evaluated on held-out data':'From a preliminary study; not directly comparable with the tested forecasts';
  badge.className='riskBadge'+(r.status==='available'&&!r.comparable?' caution':'');
  badge.hidden=r.status!=='available';
  basis.textContent=r.status==='available'?r.basis||'':'';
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
   const link=el('a',`Open the latest SEC filing (filed ${e.latest_filing_date}) ↗`);
   if(/^CIK[0-9]+$/.test(e.issuer_id)&&/^[0-9]{10}-[0-9]{2}-[0-9]{6}$/.test(e.accession)){
    link.href='https://www.sec.gov/Archives/edgar/data/'+Number(e.issuer_id.slice(3))+'/'+e.accession.replaceAll('-','')+'/'+e.accession+'-index.htm';
    link.target='_blank';link.rel='noopener noreferrer';
   }
   source.append(link);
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
  $('earningsCoverage').textContent=`${data.issuers} S&P 500 companies (${data.securities.length} share classes) on the ${data.reference_date} roster. ${data.reference_date_forecasts} earnings estimates at that date.`;
  await loadCompany();
 }catch(e){$('earningsError').textContent=e.message;}
}
$('earningsForm').onsubmit=e=>{e.preventDefault();loadCompany();};
function reportChart(host,rows,title){
 host.replaceChildren();
 if(!rows.length)return;
 const figure=el('figure',undefined,'reportChart'), caption=el('figcaption',title), list=el('ul');
 const low=Math.min(0,...rows.map(row=>row.value)),high=Math.max(0,...rows.map(row=>row.value));
 const range=high-low||1,zero=(-low/range)*100;
 for(const row of rows){
  const item=el('li'), date=el(row.source?'a':'span',row.end);
  if(row.source){date.href=row.source;date.target='_blank';date.rel='noopener noreferrer';}
  const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 100 12');svg.setAttribute('preserveAspectRatio','none');
  svg.setAttribute('aria-hidden','true');
  const baseline=document.createElementNS(ns,'line'),bar=document.createElementNS(ns,'rect');
  baseline.setAttribute('x1',zero);baseline.setAttribute('x2',zero);
  baseline.setAttribute('y1',0);baseline.setAttribute('y2',12);
  const end=(row.value-low)/range*100;
  bar.setAttribute('x',Math.min(zero,end));bar.setAttribute('width',Math.max(.4,Math.abs(end-zero)));
  bar.setAttribute('y',2);bar.setAttribute('height',8);bar.setAttribute('rx',1);
  svg.append(baseline,bar);item.append(date,svg,el('strong',money(row.value)));list.append(item);
 }
 figure.append(caption,list);host.append(figure);
}
function reportFiling(issuer,accession){
 if(!/^CIK[0-9]+$/.test(issuer)||!/^[0-9]{10}-[0-9]{2}-[0-9]{6}$/.test(accession))return null;
 return 'https://www.sec.gov/Archives/edgar/data/'+Number(issuer.slice(3))+'/'+accession.replaceAll('-','')+'/'+accession+'-index.htm';
}
function renderCompanyReport(result, evidence){
 const earnings=result.earnings;
 $('companyReportTitle').textContent=earnings.ticker+' financial research report';
 $('reportAsOf').textContent=earnings.company+', historical as of '+earnings.date;
 renderResearchOverview(evidence.research);
 $('reportQuarterNote').textContent=earnings.status==='available'
  ?'Next-quarter estimate: '+money(earnings.forecast_usd)+'. Latest reported period: '+money(earnings.last_quarter_usd)+
   ' (ended '+earnings.latest_fiscal_end+'). Accounting measure: '+earnings.metric+'. Method: '+earningsMethod(earnings)+'.'
  :earnings.reason;
 const prior=evidence.prior;
 $('reportPriorNote').textContent=prior
  ?'The archived estimate issued '+prior.issued_on+' was '+money(prior.forecast_usd)+
   '. The reported amount differed by '+money(prior.difference_usd)+' (reported minus forecast).'+
   (prior.benchmark_usd==null?'':' The contemporaneous four-quarter mean was '+money(prior.benchmark_usd)+'.')
  :'A directly preceding comparable forecast is unavailable.';
 reportChart($('reportQuarterChart'),evidence.quarters,'Reported quarterly earnings');
 const annual=$('reportAnnualTable'), trends=$('reportAnnualTrends');
 annual.replaceChildren();
 const indicators=$('reportAnnualIndicators');
 indicators.replaceChildren(...(evidence.annual_indicators||[]).map(indicator=>{
  const tile=el('div');
  tile.append(el('small',indicator.label),el('strong',indicator.value),el('small',indicator.detail));
  return tile;
 }));
 trends.replaceChildren(...evidence.annual_trends.map(text=>el('li',text)));
 reportChart($('reportAnnualChart'),evidence.annual.flatMap(row=>{
  const fact=row.metrics.net_income;
  return fact?[{end:row.end,value:fact.value,source:reportFiling(earnings.issuer_id,fact.accession)}]:[];
 }), 'Reported annual net income');
 if(!evidence.annual.length){annual.append(el('p','No eligible original full-year 10-K had entered the archive by this date.'));return;}
 const table=el('table'),header=table.createTHead().insertRow(),body=table.createTBody();
 table.createCaption().textContent='Fiscal year comparison';
 header.append(el('th','Financial measure'),...evidence.annual.map(row=>el('th',row.end)));
 for(const [key,label] of Object.entries(evidence.annual_labels)){
  const row=body.insertRow(),heading=el('th',label);
  heading.scope='row';row.append(heading);
  for(const year of evidence.annual){
   const cell=row.insertCell(),fact=year.metrics[key],url=fact&&reportFiling(earnings.issuer_id,fact.accession);
   if(url){
    const link=el('a',money(fact.value));link.href=url;link.target='_blank';link.rel='noopener noreferrer';
    link.title=fact.concept+', filed '+fact.filed;cell.append(link);
   }else cell.textContent=fact?money(fact.value):'—';
  }
 }
 annual.append(table);
}
$('generateCompanyReport').onclick=async()=>{
 if(!companyResult)return;
 const selection=companySelection, result=companyResult;
 const button=$('generateCompanyReport'), status=$('companyReportStatus');
 button.disabled=true;status.textContent='Preparing source-linked financial analysis…';
 try{
  const evidence=await api('/api/earnings/report?'+new URLSearchParams(selection));
  if(result!==companyResult)return;
  renderCompanyReport(result,evidence);
  $('companyReport').classList.remove('hidden');
  $('companyReportTitle').focus({preventScroll:scrollToVerdict});
  if(scrollToVerdict){scrollToVerdict=false;const hero=document.querySelector('.verdictHero');window.scrollTo({top:hero.getBoundingClientRect().top+scrollY-90});}
  status.textContent='';
  reportAnalysis=null;
  const commentary=$('reportAgentCommentary'), commentaryStatus=$('reportAgentStatus');
  $('reportAgentBody').replaceChildren();
  commentary.classList.remove('hidden');
  commentaryStatus.textContent='Writing the analysis…';
  $('exportCompanyReport').disabled=true;
  try{
   const analysis=await api('/api/earnings/report/analysis',selection);
   if(result!==companyResult)return;
   if(!analysis.configured){
    commentary.classList.add('hidden');
    return;
   }
   reportAnalysis=analysis.analysis;
   const output=$('reportAgentBody');
   output.classList.add('message');
   renderBrief(output,analysis);
   commentaryStatus.textContent='';
  }catch(error){
   if(result===companyResult)commentaryStatus.textContent='Analysis unavailable. '+error.message;
  }finally{$('exportCompanyReport').disabled=false;}
 }catch(error){if(result===companyResult)status.textContent=error.message;}
 finally{button.disabled=false;}
};
$('exportCompanyReport').onclick=async()=>{
 if(!companyResult)return;
 const selection=companySelection;
 const button=$('exportCompanyReport'),status=$('companyReportStatus');
 button.disabled=true;
 status.textContent='Preparing earnings research PDF…';
 try{
  const response=await fetch('/api/earnings/report.pdf?'+new URLSearchParams(
   reportAnalysis?{...selection,analysis:reportAnalysis}:selection));
  if(!response.ok){
   const error=await response.json();
   throw new Error(error.error||'Report export failed.');
  }
  const url=URL.createObjectURL(await response.blob());
  const link=el('a');
  link.href=url;
  link.download=selection.ticker+'-earnings-brief-'+selection.date+'.pdf';
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
  if(selection===companySelection&&companyResult)status.textContent='PDF report downloaded.';
 }catch(error){
  if(selection===companySelection&&companyResult)status.textContent=error.message;
 }finally{button.disabled=false;}
};
$('askCompany').onclick=()=>{useContext('company');showPage('agent');$('question').focus();};
$('askPortfolioEarnings').onclick=()=>{useContext('portfolio');showPage('agent');$('question').focus();};
$('usePortfolioContext').onclick=()=>useContext('portfolio');
$('useCompanyContext').onclick=()=>useContext('company');

showPage(location.hash.slice(1)||"start");init();initEarnings();

// ---- Risk weather: the forecast basket volatility translated into dollars for a retail investor.
const MONTH=Math.sqrt(21/252), BAD_Z=1.645;
const dollars=new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:0});
function weatherFor(vol){
 if(vol<0.12)return ['sun','Calm','Moves less than the broad stock market usually does.'];
 if(vol<0.18)return ['cloud','Partly cloudy','About as bumpy as the broad stock market.'];
 if(vol<0.28)return ['rain','Rainy','Noticeably bumpier than the broad stock market.'];
 return ['storm','Stormy','Large swings are normal for this basket.'];
}
function monthRisk(vol,value){const m=vol*MONTH;return {typical:value*(Math.exp(m)-1),bad:value*(1-Math.exp(-BAD_Z*m))};}
function drawWeatherNumbers(){
 if(!result)return;
 const d=result.decision, vol=d.forecast.volatility;
 const value=Math.max(0,Number($('weatherValue').value)||0), share=Number($('weatherStocks').value)/100;
 const full=monthRisk(vol,value), mixed=monthRisk(vol*share,value);
 $('weatherTypical').textContent='±'+dollars.format(mixed.typical);
 $('weatherBad').textContent='−'+dollars.format(mixed.bad);
 $('weatherStocksOut').textContent=Math.round(share*100)+'%';
 const [,label]=weatherFor(vol*share);
 $('weatherSliderLine').textContent=share>=1?'All in stocks. Move the slider to see the numbers above with some cash.':
  `${label} with ${Math.round(share*100)}% in stocks. All in stocks would be ±${dollars.format(full.typical)} and −${dollars.format(full.bad)}. Cash earns 0% here, so less risk also means less expected return.`;
}
function drawWeather(){
 const d=result.decision, vol=d.forecast.volatility, [icon,label,line]=weatherFor(vol);
 $('weatherIcon').className='weatherIcon '+icon;
 $('weatherTitle').textContent=`${label}, ${pct(vol)} a year`;
 $('weatherLine').textContent=`${line} Model forecast for ${d.date}, counting how the holdings move together.`;$('weatherLine').title='Model: '+(names[applied.model]||applied.model);
 const top=[...d.holdings].sort((a,b)=>b.risk_contribution-a.risk_contribution)[0];
 $('weatherDriver').textContent=top?top.ticker:'—';
 $('weatherDriverNote').textContent=top?`${pct(top.risk_contribution)} of the risk from ${pct(top.weight)} of the money`:'';
 $('weatherStocks').value=100;
 drawWeatherNumbers();
 const verdict=$('weatherVerdictText');
 if(!result.revealed){verdict.textContent='Reveal the historical results below to compare the forecast-driven rule with a fixed stock share chosen in advance on risk, return and cost.';return;}
 const s=result.backtest.strategies, ai=s.forecast, simple=s.fixed_validation||s.fixed_half;
 if(!ai||!simple){verdict.textContent='This replay has no simple-rule comparison.';return;}
 const am=ai.metrics, sm=simple.metrics, target=applied.target;
 const closer=am.risk_target_mae<sm.risk_target_mae;
 verdict.textContent=`Over ${result.backtest.start} to ${result.backtest.end}, the forecast rule missed the ${pct(target)} risk target by ${(am.risk_target_mae*100).toFixed(2)} pp on average; the ${simple.label.toLowerCase()} missed by ${(sm.risk_target_mae*100).toFixed(2)} pp. `+
  `Net return: ${pct(am.total_return)} vs ${pct(sm.total_return)}. `+
  (Math.abs(am.risk_target_mae-sm.risk_target_mae)<0.005?'No clear difference in this basket and period. Before relying on a forecast, compare it with a simple fixed share on risk, return and cost.':
   closer?'The forecast tracked the target more closely in this basket. Across the study\'s baskets and periods, no forecast-driven rule (Ridge, LSTM or Transformer) tracked the risk target reliably better than a fixed stock share.':
   'The fixed share tracked the target more closely in this basket. Across the study\'s baskets and periods, no forecast-driven rule (Ridge, LSTM or Transformer) tracked the risk target reliably better than a fixed stock share.');
}
$('weatherValue').oninput=drawWeatherNumbers;
$('weatherStocks').oninput=drawWeatherNumbers;
$('weatherUseRule').onclick=()=>{if(!result)return;$('weatherStocks').value=Math.round(result.decision.forecast.equity_fraction*20)*5;drawWeatherNumbers();};

// ---- Check AI: ask a chatbot (or paste its answer) and grade each annual figure against SEC 10-K values.
const checkMetricLabel={revenue:'Revenue',operating_income:'Operating income',net_income:'Net income',operating_cash:'Operating cash flow',capex:'Capital expenditure',free_cash_flow:'Free cash flow',operating_margin:'Operating margin',net_margin:'Net margin',revenue_growth:'Revenue growth'};
const verdictText={correct:'Correct',close:'Close',wrong:'Wrong',unverifiable:'Can’t verify'};
function checkMode(){return document.querySelector('input[name=checkMode]:checked').value;}
function defaultQuestion(){const t=$('checkTicker').value.trim().toUpperCase()||'AAPL';return `What were ${t}'s revenue, net income and operating margin in fiscal 2023 and fiscal 2024, and how much did revenue grow in fiscal 2024?`;}
function syncCheckMode(){const ask=checkMode()==='ask';$('checkError').textContent='';$('checkQuestionLabel').classList.toggle('hidden',!ask);$('checkTextLabel').classList.toggle('hidden',ask);$('checkModel').disabled=!ask;$('checkModel').closest('label').classList.toggle('hidden',!ask);$('checkSubmit').textContent=ask?'Ask and check':'Check this answer';}
document.querySelectorAll('input[name=checkMode]').forEach(r=>r.onchange=syncCheckMode);
$('checkTicker').addEventListener('change',()=>{if(!$('checkQuestion').dataset.edited)$('checkQuestion').value=defaultQuestion();});
$('checkQuestion').addEventListener('input',()=>{$('checkQuestion').dataset.edited='1';});
$('checkQuestion').value=defaultQuestion();syncCheckMode();
function checkValue(row,key){
 const v=row[key];if(v==null)return '—';
 return row.kind==='percent'?v.toFixed(1)+'%':money(v);
}
function drawCheck(data){
 const s=data.summary;
 $('checkCompany').textContent=`${data.company} (${data.ticker})`+(data.asked?`, answered by ${data.asked.model}`:', pasted answer');
 $('checkScore').textContent=s.checked?`${s.correct} of ${s.checked} checkable numbers correct`:'No checkable annual figures found';
 $('checkTally').replaceChildren(...['correct','close','wrong','unverifiable'].map(k=>el('span',`${verdictText[k]} ${s[k]}`,'verdictChip '+k)));
 $('checkAnswerSummary').textContent=data.asked?`Chatbot answer to: “${data.asked.question}”`:'Pasted answer';
 $('checkRows').replaceChildren(...data.claims.map(row=>{
  const tr=el('tr');
  const signed=(v,unit)=>{const t=Math.abs(v).toFixed(1);return (t==='0.0'?'':v>0?'+':'−')+t+unit;};
  const off=row.error_pct!=null?signed(row.error_pct*100,'%'):row.error_pp!=null?signed(row.error_pp,' pp'):'—';
  const sec=el('td');
  if(row.source){const a=el('a',checkValue(row,'actual'));a.href=row.source;a.target='_blank';a.rel='noopener noreferrer';sec.append(a);}else sec.textContent=row.reason||'—';
  tr.append(el('td','“'+row.quote+'”','checkQuote'),el('td',`${checkMetricLabel[row.metric]||'Other'}, FY${row.fiscal_year}`),el('td',checkValue(row,'claimed')),sec,el('td',off),el('td',verdictText[row.verdict],'verdict '+row.verdict));
  return tr;}));
 renderScorecard(data);
 $('checkMethod').textContent=data.method+` SEC fiscal years on file: ${s.available_years[0]}–${s.available_years.at(-1)}. Claims extracted by ${data.extractor}; verdicts are computed, not generated.`+(data.extractor.startsWith('the offline')?' On 25 hand-labeled sentences the offline extractor was right on 88% of the figures it pulled out and found 81% of labeled figures; it can miss losses written as "lost" and can mistake quarterly or per-share figures for annual ones.':'')+(data.asked?' The live prompt tells the chatbot to answer without refusing, so this demonstrates the checking step, not a measured AI error rate.':' One pasted answer shows the checking step; it is not a measured AI error rate.');
 $('checkResult').classList.remove('hidden');$('checkScore').focus();
}
$('checkForm').onsubmit=async e=>{
 e.preventDefault();
 const ask=checkMode()==='ask', ticker=$('checkTicker').value.trim().toUpperCase();
 const body={ticker,answer_model:$('checkModel').value,...(ask?{question:$('checkQuestion').value.trim()}:{text:$('checkText').value.trim()})};
 $('checkError').textContent='';
 if(!(body.question||body.text)){$('checkError').textContent=ask?'Enter a question first.':'Paste an answer first.';return;}
 $('checkSubmit').disabled=true;$('checkStatus').textContent=ask?`Asking ${body.answer_model}, then checking every figure against SEC filings…`:'Checking every figure against SEC filings…';
 try{drawCheck(await api('/api/factcheck',body));$('checkStatus').textContent='';}
 catch(err){$('checkError').textContent=err.message;$('checkStatus').textContent='';}
 finally{$('checkSubmit').disabled=false;}
};

// ---- Research overview: verdict, key data, risk in dollars and sector peers (same numbers as the PDF).
function renderResearchOverview(r){
 $('reportOverview').classList.toggle('hidden',!r);
 if(!r)return;
 $('reportHeadline').textContent=r.headline;
 sourceIssuer=r.issuer;sourceMap=r.sources||{};
 const filings=new Set(Object.values(sourceMap).flat().map(f=>f.accession).filter(Boolean));
 $('reportVerified').textContent=filings.size?`✓ Traced to ${filings.size} SEC filing${filings.size>1?'s':''}`:'';
 $('reportVerdict').replaceChildren(...r.verdict.map(v=>{const has=(sourceMap[v.area]||[]).length;const card=el(has?'button':'div',undefined,'verdictCard tone-'+String(v.tag).toLowerCase().replace(/\s+/g,'-'));if(has){card.type='button';card.dataset.source=v.area;card.setAttribute('aria-label',v.area+', '+v.tag+': show the source');}const head=el('div',undefined,'verdictCardHead');head.append(el('span',v.area,'verdictArea'),el('span',v.tag,'verdictTag'));const foot=el('div',undefined,'verdictFoot');foot.append(el('span',has?sourceCaption(v.area).replace(/^Source: /,'').replace(/ filed /g,' · ').replace('daily closing prices','Daily closes'):'No filed figure','verdictCite'));if(has)foot.append(el('strong','Source ›'));card.append(head,el('p',v.sentence),foot);return card;}));
 const val=r.valuation, ret=r.one_year_return;
 const tiles=[['Last close',val?'$'+val.price.toFixed(2):'—',val?val.price_date:'No recent price'],['Market value',val?money(val.market_cap):'—',val?'Shares: '+val.shares_basis:''],['P/E',val&&val.pe?val.pe.toFixed(1)+'x':'—','Price ÷ last year earnings'],['P/S',val&&val.ps?val.ps.toFixed(1)+'x':'—','Price ÷ last year sales'],['1-year return',ret==null?'—':(ret>0?'+':'')+(ret*100).toFixed(1)+'%','Including dividends'],['Beta (1 year)',r.beta==null?'—':r.beta.toFixed(2),r.beta==null?'Not enough price history':`Moves about ${r.beta.toFixed(1)}x the average stock`]];
 $('reportKeyData').replaceChildren(...tiles.map(([label,value,note])=>{const has=(sourceMap[label]||[]).length;const d=el(has?'button':'div',undefined,has?'keyTile sourced':'keyTile');if(has){d.type='button';d.dataset.source=label;}d.append(el('small',label),el('strong',value),el('span',note,'hint'));const cite=has&&sourceCaption(label);if(cite)d.append(el('span',cite,'tileCite'));return d;}));
 const k=r.risk;
 if(k){
  $('reportRiskLine').textContent=`Future scenario, from ${k.source} of ${pct(k.annual)} a year. On $${k.stake.toLocaleString()} invested, a typical month moves about ±$${Math.round(k.typical_usd).toLocaleString()}. A bad-month scenario under the model's assumptions loses about $${Math.round(k.bad_month_usd).toLocaleString()} (5% level, normal approximation; not a loss limit).`;
  $('reportRiskMark').style.left=k.percentile==null?'50%':(k.percentile*100)+'%';
  $('reportRiskScale').textContent=k.percentile==null?'':`Recent-swing ranking: 20-day volatility of ${pct(k.trailing)} among ${k.universe} companies on the Dec 31, 2025 S&P 500 list that traded that day, calmest on the left. Median ${pct(k.market_median)}.`;
 }else{$('reportRiskLine').textContent='Recent daily prices are unavailable for this security.';$('reportRiskScale').textContent='';}
 const p=r.peers;
 $('reportPeerTitle').textContent=p?`How it compares with ${p.count} ${p.sector} companies`:'Sector peers';
 const ranks=p?[['growth','revenue growth'],['margin','operating margin'],['vol','calmest price'],['pe','lowest P/E']].filter(([key])=>p.rank[key]).map(([key,label])=>`${label} #${p.rank[key].position}/${p.rank[key].of}`):[];
 $('reportPeerRank').textContent=p?'Sector rank: '+ranks.join(', ')+`. Closest peers by ${p.size_basis}.`:'';
 const cell=(v,kind)=>v==null?'—':kind==='g'?(v>0?'+':'')+(v*100).toFixed(1)+'%':kind==='x'?v.toFixed(1)+'x':kind==='b'?v.toFixed(2):(v*100).toFixed(1)+'%';
 $('reportPeers').replaceChildren(...(p?[...p.table.map(row=>[row.ticker,row.company,row,row.self]),['','Sector median',p.median,false]]:[]).map(([t,c,row,mine])=>{const tr=el('tr',undefined,mine?'peerSelf':t===''?'peerMedian':'');tr.append(el('td',t),el('td',c),el('td',cell(row.growth,'g')),el('td',cell(row.margin)),el('td',cell(row.vol)),el('td',cell(row.beta,'b')),el('td',cell(row.pe,'x')));return tr;}));
 $('reportNotes').textContent=r.notes.join(' ')+' Tags are descriptive rules, not buy or sell recommendations.';
}

const COMMON_WORDS=new Set(['check','first','general','american','international','united','global','national','check','best','public','first','realty','southern','western','home','target','match','progressive','ball','state','check','general','bank']);
function findTicker(text){
 const options=[...$('earningsSymbols').options],tickers=new Set(options.map(o=>o.value));
 for(const word of text.match(/\b[A-Z][A-Z.\-]{1,5}\b/g)||[])if(tickers.has(word)&&!['AI','IT','ON','ALL','ARE','NOW','CAN'].includes(word))return word;
 const lower=text.toLowerCase();
 for(const o of options){const first=o.textContent.toLowerCase().replace(/[^a-z ]/g,'').split(' ')[0];if(first.length>3&&!COMMON_WORDS.has(first)&&new RegExp('\\b'+first+'\\b').test(lower))return o.value;}
 return '';
}
function routeQuestion(text){
 const q=text.trim(),lower=q.toLowerCase(),ticker=findTicker(q);
 if(/\b(ai|chatgpt|gpt|claude|gemini|llm|copilot|fact.?check|verify|true|right|accurate)\b/.test(lower)||/\d[\d.,]*\s*(trillion|billion|million|bn|%|percent|[bmt]\b)/i.test(q))return{page:'check',ticker};
 if(/\b(portfolio|holdings|basket|my money|month|weather|lose|drawdown)\b/.test(lower)&&!ticker)return{page:'weather'};
 if(ticker)return{page:'earnings',ticker};
 if(/\b(portfolio|risk|volatil)/.test(lower))return{page:'weather'};
 return{page:'agent'};
}
function openFeature(route,text=''){
 if(route.page==='earnings'){showPage('earnings');if(route.ticker){$('earningsTicker').value=route.ticker;loadCompany().then(()=>{if(!$('generateCompanyReport').disabled){scrollToVerdict=true;$('generateCompanyReport').click();}});}}
 else if(route.page==='weather'){showPage('home');const panel=$('weatherPanel');if(!panel.classList.contains('hidden'))window.scrollTo({top:panel.getBoundingClientRect().top+scrollY-90});}
 else if(route.page==='check'){showPage('check');if(route.ticker){$('checkTicker').value=route.ticker;$('checkTicker').dispatchEvent(new Event('change'));}if(text&&/\d/.test(text)){document.querySelector('input[name="checkMode"][value="paste"]').checked=true;syncCheckMode();$('checkText').value=text;}else if(route.ticker&&SAMPLE_ANSWERS[route.ticker]){loadSample();$('checkForm').requestSubmit();}}
 else if(aiConfigured){showPage('agent');if(text)ask(text);}
 else{showPage('start');$('startRoute').textContent=NO_ROUTE;$('startQuestion').focus();}
}
const ROUTE_NAMES={earnings:'Company Outlook',weather:'Risk Weather',check:'Check AI',agent:'Research Agent'};
$('startQuestion').addEventListener('input',()=>{const q=$('startQuestion').value.trim();if(!q){$('startRoute').textContent='Name a company for its outlook and report, ask about your portfolio\'s risk, or paste an AI claim to check.';return;}const r=routeQuestion(q);$('startRoute').textContent=r.page==='agent'&&!aiConfigured?NO_ROUTE:`Opens ${ROUTE_NAMES[r.page]}${r.ticker?' for '+r.ticker:''}.`;});
$('startForm').onsubmit=e=>{e.preventDefault();const q=$('startQuestion').value.trim();if(!q){$('startQuestion').focus();return;}openFeature(routeQuestion(q),q);};
document.querySelectorAll('[data-start]').forEach(b=>b.onclick=()=>{$('startQuestion').value=b.dataset.start;$('startQuestion').dispatchEvent(new Event('input'));openFeature(routeQuestion(b.dataset.start),b.dataset.start);});
document.querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>openFeature({page:b.dataset.open}));
$('brandHome').onclick=e=>{e.preventDefault();showPage('start');};
window.addEventListener('hashchange',()=>showPage(location.hash.slice(1)||'start'));

// ---- Source popover: show the filed facts behind an overview figure.
let sourceIssuer=null,sourceMap={},sourceOpener=null;
document.body.append($('sourcePop'));
function sourceValue(f){
 if(f.unit==='usd')return money(f.value);
 if(f.unit==='price')return '$'+Number(f.value).toFixed(2);
 if(f.unit==='shares')return (f.value/1e9).toFixed(2)+'bn shares';
 return String(f.value);
}
// Short provenance shown beside a figure, so the source is visible without opening the popover.
function sourceCaption(key){
 const facts=sourceMap[key]||[];if(!facts.length)return '';
 const parts=[],forms=facts.filter(f=>f.accession&&f.form);
 for(const form of new Set(forms.map(f=>f.form))){const latest=forms.filter(f=>f.form===form).map(f=>f.filed).filter(Boolean).sort().at(-1);parts.push(form+(latest?' filed '+latest:''));}
 if(facts.some(f=>f.accession&&!f.form))parts.push('share count from filing cover');
 if(facts.some(f=>!f.accession))parts.push(parts.length?'daily prices':'daily closing prices');
 return 'Source: '+parts.join(' · ');
}
function openSource(key,anchor){
 const facts=sourceMap[key]||[];if(!facts.length)return;
 sourceOpener=anchor;$('sourcePopTitle').textContent=key+': where it comes from';
 $('sourcePopList').replaceChildren(...facts.map(f=>{const li=el('li');li.append(el('span',f.label,'sourceLabel'),el('strong',sourceValue(f)));const meta=[f.form,f.filed?(f.unit==='price'?'close on '+f.filed:'filed '+f.filed):'',f.accession].filter(Boolean).join(', ');if(meta)li.append(el('small',meta));const url=f.accession&&reportFiling(sourceIssuer,f.accession);if(url){const a=el('a','Open filing on SEC ↗');a.href=url;a.target='_blank';a.rel='noopener noreferrer';li.append(a);}return li;}));
 const filed=facts.some(f=>f.accession&&f.form),priced=facts.some(f=>!f.form);$('sourcePopNote').textContent=filed&&priced?'Filed values come from SEC filings dated before the report date; prices are closing prices on or before it.':filed?'Originally filed values, from SEC filings dated before the report date.':'Based on daily closing prices on or before the report date, not on an SEC filing.';
 const pop=$('sourcePop');pop.classList.remove('hidden');
 const box=anchor.getBoundingClientRect(),w=Math.min(380,innerWidth-24);
 pop.style.width=w+'px';pop.style.left=Math.max(12,Math.min(box.left,innerWidth-w-12))+scrollX+'px';
 pop.style.top=box.bottom+scrollY+8+'px';
 $('sourcePopClose').focus({preventScroll:true});
}
function closeSource(){if($('sourcePop').classList.contains('hidden'))return;$('sourcePop').classList.add('hidden');if(sourceOpener)sourceOpener.focus({preventScroll:true});sourceOpener=null;}
$('reportOverview').addEventListener('click',e=>{const t=e.target.closest('[data-source]');if(t){e.stopPropagation();openSource(t.dataset.source,t);}});
$('sourcePopClose').onclick=closeSource;
document.addEventListener('click',e=>{if(!$('sourcePop').contains(e.target)&&!e.target.closest('[data-source]'))closeSource();});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeSource();});

// ---- Check AI scorecard: one card per figure, verdict first.
const SAMPLE_ANSWERS={NVDA:"NVIDIA's revenue in fiscal 2025 was $130.5 billion, up 126% from the prior year. Net income was $60.1 billion and the operating margin was 62%. In fiscal 2024, revenue was $60.9 billion.",AAPL:"Apple's revenue in fiscal 2024 was $425 billion, up 7% from the prior year. Net income was $101.2 billion and the operating margin was 31.5%. In fiscal 2023, revenue was $383.3 billion."};
function loadSample(){let t=$('checkTicker').value.trim().toUpperCase();if(!SAMPLE_ANSWERS[t]){t='NVDA';$('checkTicker').value=t;}document.querySelector('input[name=checkMode][value=paste]').checked=true;syncCheckMode();$('checkText').value=SAMPLE_ANSWERS[t];}
$('checkSample').onclick=()=>{loadSample();$('checkText').focus();};
function renderScorecard(data){
 const s=data.summary,share=s.checked?s.correct/s.checked:0;
 $('checkScoreNum').textContent=s.correct;$('checkScoreOf').textContent='of '+s.checked;
 $('checkRing').style.setProperty('--share',(share*360)+'deg');
 $('checkRing').className='scoreRing '+(s.checked===0?'none':share>=.8?'good':share>=.5?'mixed':'bad');
 $('checkScore').textContent=s.checked?`${s.correct} of ${s.checked} numbers match the SEC filing`:'No checkable annual figures found';
 const signed=(v,unit)=>{const t=Math.abs(v).toFixed(1);return (t==='0.0'?'±0.0':(v>0?'+':'−')+t)+unit;};
 // Locate each claim's quote in the answer; later overlapping quotes start where the earlier one ended.
 const text=data.answer||'',lower=text.toLowerCase();let from=0;
 const spans=data.claims.map((row,i)=>{const q=(row.quote||'').trim().toLowerCase();if(!q)return null;let at=lower.indexOf(q,from);if(at<0)at=lower.indexOf(q);if(at<0)return null;from=at+1;return {i,start:at,end:at+q.length};}).filter(Boolean).sort((x,y)=>x.start-y.start||x.end-y.end);
 const doc=[];let pos=0;
 spans.forEach(sp=>{let start=Math.max(sp.start,pos);while(start<sp.end&&/[\s,;:]/.test(text[start]))start++;if(start>=sp.end)return;if(start>pos)doc.push(text.slice(pos,start));const m=el('mark',text.slice(start,sp.end),'anno '+data.claims[sp.i].verdict);m.dataset.note=sp.i;m.tabIndex=0;m.append(el('sup',String(sp.i+1)));doc.push(m);pos=sp.end;});
 doc.push(text.slice(pos));
 $('checkAnswer').replaceChildren(...doc);
 const found=new Set(spans.map(sp=>sp.i));
 $('checkNotes').replaceChildren(...data.claims.map((row,i)=>{
  const li=el('li',undefined,'annoNote '+row.verdict);li.dataset.note=i;
  const head=el('div',undefined,'annoHead');head.append(el('span',String(i+1),'annoNum'),el('span',`${checkMetricLabel[row.metric]||'Other'}, FY${row.fiscal_year}`,'annoMetric'),el('span',verdictText[row.verdict],'annoVerdict'));
  const nums=el('p',undefined,'annoNums');nums.append('AI ',el('strong',checkValue(row,'claimed')),' · SEC ');
  if(row.source){const a=el('a',checkValue(row,'actual')+' ↗');a.href=row.source;a.target='_blank';a.rel='noopener noreferrer';nums.append(a);}else nums.append('—');
  const off=row.error_pct!=null?signed(row.error_pct*100,'%'):row.error_pp!=null?signed(row.error_pp,' pp'):null;
  if(off)nums.append(' · off ',el('strong',off));
  li.append(head,nums);
  if(!row.source&&row.reason)li.append(el('p',row.reason,'hint'));
  if(!found.has(i))li.append(el('p','“'+row.quote+'”','hint'));
  return li;}));
}

function linkNote(e,on){const t=e.target.closest('[data-note]');if(!t)return;document.querySelectorAll(`#checkResult [data-note="${t.dataset.note}"]`).forEach(n=>n.classList.toggle('active',on));}
['mouseover','focusin'].forEach(k=>$('checkResult').addEventListener(k,e=>linkNote(e,true)));
['mouseout','focusout'].forEach(k=>$('checkResult').addEventListener(k,e=>linkNote(e,false)));

$('countsLink').onclick=e=>{e.preventDefault();showPage('about');$('countsNote').scrollIntoView({block:'center'});};

// ---- Research Agent needs a model key; without one, keep its entry points out of the way.
var aiConfigured=false,currentPage=location.hash.slice(1)||'start';
const NO_ROUTE='Try a ticker such as AAPL, a question about your portfolio\'s risk, or paste an AI answer with numbers to check.';
function syncAgentButton(){$('tabAgent').hidden=!aiConfigured;$('jumpAssistant').classList.toggle('hidden',!aiConfigured||!['home','earnings','check'].includes(currentPage));$('askCompany').hidden=!aiConfigured;$('askPortfolioEarnings').hidden=!aiConfigured;}

var scrollToVerdict=false;
