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

Start: **2026-11-05**; model `gemini-3.5-flash-lite` (provider gemini), cadence weekly, T=0.0, seed 0, costs 10+5 bps/side, rf=0. Hash chain verified over 14 records.

Bars: 2026-11-05 .. 2026-12-21 (32); decisions: 7 anon / 7 real; model id actually served: gemini-3.5-flash-lite.

## Equity since start

| strategy (rf=0) | CAGR | TotalRet | Vol | Sharpe | Sortino | MaxDD | DD_days | Calmar | Turnover | Exposure | WinRate | Trades | Costs | Costs_bps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM anon | -6.3% | -0.8% | 13.8% | -0.40 | -0.56 | -6.0% | 24 | -1.06 | 5.59 | 96.7% | 87.5% | 25 | 2,139 | 21 |
| LLM real | -20.2% | -2.7% | 13.4% | -1.62 | -2.06 | -7.6% | 25 | -2.67 | 6.61 | 85.2% | 57.1% | 46 | 2,544 | 25 |
| EW-15 (monthly rebal) | -35.2% | -5.2% | 18.7% | -2.23 | -2.94 | -11.6% | 25 | -3.05 | 4.12 | 96.4% | 80.0% | 29 | 1,570 | 16 |
| SPY | -4.8% | -0.6% | 26.6% | -0.06 | -0.09 | -9.4% | 27 | -0.51 | 3.93 | 96.8% |  | 1 | 1,497 | 15 |

![forward equity](fig/forward.png)

## Anon vs real gap

Mean daily return difference (real - anon), annualised: **-16.1%** over 31 days.
95% CI withheld until n >= 60 trading days (n = 31); any reading now is noise.

For scale, the historical 2022 gap was +10.3 pp over one year (real +11.9% vs anon +1.6%), same models/prompt.

## Decisions (exposure, number of names held)

| date | anon exp | anon names | real exp | real names | decided at (UTC) |
|---|---|---|---|---|---|
| 2026-11-05 | 1.00 | 5 | 0.90 | 6 | 2026-11-06T02:38:24+00:00 |
| 2026-11-09 | 1.00 | 5 | 0.90 | 6 | 2026-11-10T04:12:54+00:00 |
| 2026-11-16 | 1.00 | 5 | 0.95 | 10 | 2026-11-17T04:40:28+00:00 |
| 2026-11-23 | 1.00 | 4 | 0.85 | 9 | 2026-11-24T06:11:18+00:00 |
| 2026-11-30 | 1.00 | 4 | 0.85 | 9 | 2026-12-01T11:00:58+00:00 |
| 2026-12-07 | 1.00 | 4 | 0.86 | 8 | 2026-12-08T07:47:19+00:00 |
| 2026-12-21 | 1.00 | 4 | 0.84 | 8 | 2026-12-22T03:24:20+00:00 |

