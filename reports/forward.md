# Forward test (live paper trading)

## Hypothesis (stated before any forward decision existed)

The historical study found that the same model, given real tickers and dates, behaved very differently from
the same model given anonymised prices (2022: +11.9% real vs +1.6% anon; 8/8 vs 0/8 all-cash draws on
2022-06-13), and read that gap as **leakage**: the model remembers the period. After the model's training
cutoff there is nothing to remember. So:

* **H1 (leakage)**: if the historical gap was leakage, the forward real-minus-anon gap should **collapse
  toward zero** (and its sign/size should stop being systematic).
* **H0 (not only leakage)**: if the gap persists forward, the real prompt changes behaviour for reasons
  other than memory of the period (e.g. general sector priors or prompt-token effects), and the leakage
  reading of the historical gap is weakened.

Nothing is tuned: model id, prompt format, weekly cadence, seed and costs are pinned in `forward/config.json`
(same as the historical study). Each decision is appended to `forward/decisions.jsonl` (hash-chained) and committed
before the next US open; `git log --format='%H %cI' -- forward/decisions.jsonl` gives the commit timestamps.
The model's training cutoff is the vendor's to state; this repo does not assume one.

Start: **2026-11-05**; model `gemini-3.5-flash-lite` (provider gemini), cadence weekly, T=0.0, seed 0, costs 10+5 bps/side, rf=0. Hash chain verified over 8 records.

Bars: 2026-11-05 .. 2026-11-27 (16); decisions: 4 anon / 4 real; model id actually served: gemini-3.5-flash-lite.

## Equity since start

| strategy (rf=0) | CAGR | TotalRet | Vol | Sharpe | Sortino | MaxDD | DD_days | Calmar | Turnover | Exposure | WinRate | Trades | Costs | Costs_bps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM anon | 89.0% | 3.9% | 13.1% | 4.93 | 8.88 | -2.8% | 8 | 32.24 | 11.03 | 93.5% | 80.0% | 19 | 2,112 | 21 |
| LLM real | 18.8% | 1.0% | 15.3% | 1.20 | 1.66 | -4.5% | 9 | 4.18 | 12.29 | 85.0% | 68.8% | 31 | 2,367 | 24 |
| EW-15 (monthly rebal) | -25.2% | -1.7% | 19.1% | -1.43 | -1.94 | -7.2% | 9 | -3.49 | 7.85 | 93.6% |  | 15 | 1,495 | 15 |
| SPY | -16.0% | -1.0% | 31.4% | -0.41 | -0.66 | -9.2% | 11 | -1.74 | 7.86 | 93.7% |  | 1 | 1,497 | 15 |

![forward equity](fig/forward.png)

## Anon vs real gap

Mean daily return difference (real - anon), annualised: **-46.2%** over 15 days.
95% CI withheld until n >= 60 trading days (n = 15); any reading now is noise.

For scale, the historical 2022 gap was +10.3 pp over one year (real +11.9% vs anon +1.6%), same models/prompt.

## Decisions (exposure, number of names held)

| date | anon exp | anon names | real exp | real names | decided at (UTC) |
|---|---|---|---|---|---|
| 2026-11-05 | 1.00 | 5 | 0.90 | 6 | 2026-11-06T02:38:24+00:00 |
| 2026-11-09 | 1.00 | 5 | 0.90 | 6 | 2026-11-10T04:12:54+00:00 |
| 2026-11-16 | 1.00 | 5 | 0.95 | 10 | 2026-11-17T04:40:28+00:00 |
| 2026-11-23 | 1.00 | 4 | 0.85 | 9 | 2026-11-24T06:11:18+00:00 |

