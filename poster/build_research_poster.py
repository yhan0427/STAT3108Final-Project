"""Current research poster from completed, reconciled forecast and decision artifacts."""
from pathlib import Path
import json
import os

import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/pdf/portfolio_risk_lab_research_poster.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 2592, 1728
INK, BLUE, TEAL, MUTED, PALE, LINE = '#142D48', '#285C86', '#13828C', '#50667B', '#EDF3F7', '#D5E1EB'
font_pairs=[
    (Path(os.environ.get('PORTFOLIO_POSTER_FONT_DIR','/usr/share/fonts/truetype/liberation2')),'LiberationSans-Regular.ttf','LiberationSans-Bold.ttf'),
    (Path('/System/Library/Fonts/Supplemental'),'Arial.ttf','Arial Bold.ttf'),
]
for folder,regular,bold in font_pairs:
    if (folder/regular).exists() and (folder/bold).exists():
        pdfmetrics.registerFont(TTFont('PosterSans',str(folder/regular)))
        pdfmetrics.registerFont(TTFont('PosterSans-Bold',str(folder/bold)))
        break
else:
    raise RuntimeError('Supply Arial or Liberation Sans with PORTFOLIO_POSTER_FONT_DIR')
pdfmetrics.registerFontFamily('PosterSans',normal='PosterSans',bold='PosterSans-Bold')
c = canvas.Canvas(str(OUT), pagesize=(W, H))
c.setTitle('Portfolio Risk Lab - Information Value and Decision Value')
c.setAuthor('Han')


def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color)); c.rect(x, H-y-h, w, h, fill=1, stroke=0)


def text(value, x, y, size=24, color=INK, bold=False):
    c.setFillColor(HexColor(color)); c.setFont('PosterSans-Bold' if bold else 'PosterSans', size)
    if c.stringWidth(value, 'PosterSans-Bold' if bold else 'PosterSans', size) > W-x-50:
        raise ValueError('Unwrapped poster heading too wide')
    c.drawString(x, H-y-size, value)


def para(value, x, y, width, size=23, maxh=200, color=INK):
    p=Paragraph(value, ParagraphStyle('p', fontName='PosterSans', fontSize=size,
        leading=size*1.28, textColor=HexColor(color), spaceAfter=0))
    _,height=p.wrap(width,maxh)
    if height > maxh:raise ValueError((value[:70],height,maxh))
    p.drawOn(c,x,H-y-height)
    return height


def section(number, title, x, y, width):
    text(number,x,y,21,TEAL,True); text(title,x+45,y-3,28,INK,True)
    rect(x,y+42,width,2,LINE)


forecast=json.loads((ROOT/'results/MULTIMODAL_TRANSFER_AUDIT_20_V1.json').read_text())
checks=json.loads((ROOT/'results/MULTIMODAL_TRANSFER_CHECKS_20_V1.json').read_text())
if forecast['fitted_anything'] or checks['max_metric_difference']>1e-10:
    raise ValueError('Poster requires verified frozen transfer')
decisions=pd.read_csv(ROOT/'results/TRANSFER_PORTFOLIO_20_V1.csv')
case=decisions.loc[decisions.model.eq('Ridge_financial_calibrated') & decisions.cost_bps.eq(10) & decisions.cash_annual.eq(0)]

rect(0,0,W,H,'#FFFFFF');rect(0,0,W,13,INK)
text('HAN  |  STAT UN3108 - APPLIED DEEP LEARNING AND AI',64,36,22,MUTED)
text('Portfolio Risk Lab',64,88,72,INK,True)
text('Do better inputs produce better forecasts - and better decisions?',64,185,37,INK,True)
repo='https://github.com/yhan0427/STAT3108Final-Project'
qr=QrCodeWidget(repo);bounds=qr.getBounds();d=Drawing(108,108,transform=[108/(bounds[2]-bounds[0]),0,0,108/(bounds[3]-bounds[1]),0,0]);d.add(qr)
renderPDF.draw(d,c,2420,H-34-108)
text('Code + evidence',2412,145,15,MUTED)
rect(64,263,2464,95,PALE)
para('<b>Finding:</b> financial values improve calibrated Ridge beyond disclosure-age controls in two company cohorts. '
     'Frozen language representations and dynamic allocation do not establish reliable incremental value.',
     86,280,2420,29,76)
text('EXPLORATORY HISTORICAL EVIDENCE  |  2024-2025  |  NOVEMBER 2026 RESEARCH UPDATE',64,377,18,MUTED)

LEFT, LW, RIGHT, RW = 64, 700, 830, 1698
section('01','Data and scope',LEFT,420,LW)
para('<b>Reference panel:</b> 491 histories; 1,428,780 company-dates. Fixed 2025-12-31 cohort, not historical index membership.<br/><br/>'
     '<b>Multimodal:</b> 120 selected non-financial issuers; 80 fitting, 40 held, 38 eligible. '
     '1,188 document vectors after identity guards. Missing text does not remove companies.',
     LEFT,480,LW,24,225)

section('02','Time and company separation',LEFT,725,LW)
para('<b>Fit:</b> 2015-2021. <b>Validate:</b> 2022-2023.<br/>'
     '<b>Inspected evaluation:</b> 2024-2025.<br/><br/>'
     'Purge boundary-crossing labels. Fit scalers/PCA on fitting data; select epochs, regularization and calibration on non-held validation.<br/><br/>'
     'Signal after close t; execute close t+1. Predict annualized log-return volatility over t+2 through t+21.',
     LEFT,785,LW,23,245)

section('03','Models and content controls',LEFT,1060,LW)
para('Ridge and three-seed LSTM use 60-by-10 market histories and identical 52-coordinate static inputs across information groups. Compare content against age, missingness and length controls.<br/><br/>'
     'FinBERT is frozen [1]. PCA fits 475 unique training documents. Additional-company transfer reuses all parameters.<br/><br/>'
     '<b>2026 Transformer:</b> Timestral 5M [2] uses 512 trailing volatilities. QLIKE 0.320 versus market Ridge 0.303; intervals cross zero. Retrospective transfer with different inputs.',LEFT,1120,LW,22,282)

section('04','A decision application',LEFT,1430,LW)
para('Choose holdings and a risk target; compare equity/cash rules; reveal costs and outcomes. Optional AI explains computed evidence.<br/><br/>'
     'Shared trailing shrinkage correlations [3]; equity capped at 100%; next-close execution; self-financing costs.',LEFT,1490,LW,22,145)

section('05','Information value across companies',RIGHT,420,RW)
para('The same frozen models are scored on two distinct 19-company cohorts. '
     'Intervals resample whole dates; negative loss differences favor added content.',RIGHT,480,RW,23,61)
graphic=ROOT/'results/MULTIMODAL_TRANSFER_20_V1.png'
reader=ImageReader(str(graphic));iw,ih=reader.getSize();gw=1570;gh=gw*ih/iw
c.drawImage(reader,RIGHT+(RW-gw)/2,H-545-gh,width=gw,height=gh,mask='auto')
para('<b>Interpretation:</b> Ridge financial gains persist beyond age alone; LSTM does not show the same benefit. '
     'Embedding increments remain uncertain in the additional cohort. This is predictive information value, not a causal claim.',
     RIGHT,1260,RW,21,55)

section('06','Forecast improvement is not allocation value',RIGHT,1332,RW)
widths=[440,230,230,230,200,190,178]
headers=['Ridge + financial','Risk error<br/>(pp)','Net return<br/>(%)','Drawdown<br/>(%)','Avg equity<br/>(%)','Turnover<br/>(% NAV)','Costs<br/>(% initial)']
table_y=1390
for i,(value,width) in enumerate(zip(headers,widths)):
    x=RIGHT+sum(widths[:i]);rect(x,table_y,width,62,PALE);para(value,x+8,table_y+8,width-16,18,48)
for j,(basket,label,strategy) in enumerate([
    ('Transfer nonfinancial sectors','10 sectors: fixed','fixed_validation'),
    ('Transfer nonfinancial sectors','10 sectors: forecast','forecast'),
    ('Transfer technology pair','Tech pair: fixed','fixed_validation'),
    ('Transfer technology pair','Tech pair: forecast','forecast')]):
    row=case.loc[case.basket.eq(basket) & case.strategy.eq(strategy)].iloc[0]
    values=[label,f'{100*row.risk_target_mae:.2f}',f'{100*row.total_return:.1f}',f'{100*row.max_drawdown:.1f}',
            f'{100*row.mean_equity_fraction:.1f}',f'{100*row.turnover:.1f}',f'{100*row.cost_initial_capital:.2f}']
    y=table_y+62+j*40
    for i,(value,width) in enumerate(zip(values,widths)):
        x=RIGHT+sum(widths[:i]);rect(x,y,width,40,'#FFFFFF' if j%2==0 else PALE);para(value,x+8,y+6,width-16,20,28)
para('10% target; 10 bps costs; zero cash yield. Validation-fixed equity. Risk-error intervals cross zero; complete grid: 1,824 outcomes. Turnover is cumulative.',
     RIGHT,1620,RW,17,28)

rect(64,1654,2464,2,LINE)
para('<b>Limits:</b> previously inspected firms/years; fixed-reference survivorship; source/extraction failures; '
     'revised prices and simplified execution. Intervals omit firm-population/retraining uncertainty and multiplicity adjustment. '
     '<b>2026 prices remain sealed.</b> Timestral pretraining overlap is unresolved; a local seal does not establish pretrained-model novelty.',
     64,1665,1510,14,54)
para('<b>Sources:</b> [1] Araci (2019), arXiv:1908.10063. [2] Mistral Timestral-5M pinned model card. '
     '[3] Ledoit &amp; Wolf (2004), J. Multivariate Analysis 88, 365-411.<br/>'
     '<b>Evidence:</b> MULTIMODAL_TRANSFER_20_V1; MATCHED_TIMESTRAL_V1; public code/aggregate audits. AI coding assistance disclosed.',
     1620,1665,908,14,54)
c.showPage();c.save();print(OUT)
