# Temporal source preflight

A historical source bundle uses a separate directory for market and Company Facts files. Its receipt records the fixed issuer identifiers, provider symbols, cutoff and SHA-256 hashes. The replay reads price and accounting data through the same receipt, predicts for both cohorts with frozen models, and only then calculates labels. The historical commands require pre-2026 market dates.

```bash
.venv/bin/python scripts/stage_temporal_rehearsal.py /private/tmp/portfolio-temporal-rehearsal
.venv/bin/python scripts/rehearse_primary_from_sources.py --snapshot /private/tmp/portfolio-temporal-rehearsal
```

## Candidate source rules before opening

- Use a separate market snapshot with the same adjusted-close, daily range and volume definitions as the historical source. Validate every session against the declared calendar and compare all ten overlapping market features. A missing price, missing expected session or unexplained revision stops the fixed 38-company primary run. Keep the diagnostic and the original and staged snapshots separate. Never fill missing traded prices, stitch incompatible price levels or replace a company.
- Bind each security to its reference-date issuer, share class, trading symbol and provider symbol. For a documented one-for-one conversion with continuing trading, verify the conversion and provider mapping before using both sides. A ticker match or current CIK alone does not establish security continuity. Unresolved identity or business-history questions stop the primary run.
- A missing, mismatched or unreadable Company Facts response stops the source run for resolution. Within a valid response, a stale or unavailable individual accounting value remains missing under the frozen preprocessing. Apply the strict filing-date lag and 180-day staleness cap. Distinguish an unavailable field from an unacquired source.
- Inventory original annual filings independently of section extraction. A verified but rejected or stale document remains explicit missing text under the frozen rules. An incomplete filing inventory or unverified document-to-vector mapping stops text comparisons. Preserve all predetermined portfolio baskets. Never replace a holding after viewing the evaluation.

## Corporate event review

All 38 cached SEC submissions list the original reference ticker. This is a metadata match only. Selected Form 25 and Item 2.01, 3.01, 3.03 and 5.01 reports surfaced these events for further identity review.

| Issuer | Evidence and implication for continuity |
|---|---|
| DDOG | The Delaware-to-Nevada conversion took effect April 21. The issuer documents one-for-one conversion and continuing Nasdaq trading as DDOG. Confirm the provider maps the modeled Class A series across the event. [Form 8-K](https://www.sec.gov/Archives/edgar/data/1561550/000119312526168261/d81305d8k.htm) |
| OXY | The company closed the OxyChem divestiture January 2. This creates a change in business scope to review before freezing the accounting and return context policy. The separate March notice references a supplemental indenture. [Annual report](https://www.sec.gov/Archives/edgar/data/797468/000162828026009059/oxy-20251231.htm) and [March filing index](https://www.sec.gov/Archives/edgar/data/797468/000095015726000265/0000950157-26-000265-index.html) |
| IP | The disclosed sale concerned the Global Cellulose Fibers business. The filing continues to identify IP common stock on the NYSE. Review accounting continuity around the divestiture and later proposed separation. [Form 8-K](https://www.sec.gov/Archives/edgar/data/51434/000162828026003279/ip-20260123.htm) |
| YUM | The disclosed sale was of Pizza Hut business rights in China. Record the business event and verify the common equity identity separately. [Form 8-K](https://www.sec.gov/Archives/edgar/data/1041061/000110465926092305/tm2622152d1_8k.htm) |
| META and SMCI | The flagged notices concern preferred securities and related rights. Continue to distinguish the common equity from the preferred or depositary listings. [META Form 8-K](https://www.sec.gov/Archives/edgar/data/1326801/000119312526438017/d183592d8k.htm) and [SMCI Form 8-K](https://www.sec.gov/Archives/edgar/data/1375365/000119312526270430/d151436d8k.htm) |
| RVTY and TTD | The Revvity Form 25 concerns notes. The Trade Desk notice describes Nasdaq committee composition compliance. Neither document by itself establishes an interruption of common-stock trading. [Revvity Form 25](https://www.sec.gov/Archives/edgar/data/876661/000087666126000629/primary_doc.xml) and [Trade Desk Form 8-K](https://www.sec.gov/Archives/edgar/data/1671933/000167193326000025/ttd-20260319.htm) |

The screen uses cached submissions and does not certify full exchange/provider coverage, extraordinary closures or every issuer action. Resolve the flagged business and provider mappings before registration. The current historical runner covers the primary structured comparisons. Fresh 10-K extraction, review and encoding are still pending for the text comparisons.
