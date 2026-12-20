# Week 4 — duplicate-deal tournament

| Hero | Exploitability | vs Random | vs Always-Call | vs Always-Raise | vs TAG | vs CFR+ |
|---|---|---|---|---|---|---|
| Deep CFR (seed 0) | 0.203 | +0.793 ± 0.035 | +0.700 ± 0.020 | +0.484 ± 0.050 | +0.097 ± 0.025 | -0.053 ± 0.022 |
| Deep CFR (seed 1) | 0.18 | +0.783 ± 0.034 | +0.622 ± 0.020 | +0.715 ± 0.049 | +0.111 ± 0.024 | -0.035 ± 0.022 |
| Deep CFR (seed 2) | 0.147 | +0.763 ± 0.034 | +0.713 ± 0.019 | +0.500 ± 0.050 | +0.120 ± 0.024 | -0.051 ± 0.022 |
| CFR+ | 3.24e-05 | +0.702 ± 0.035 | +0.641 ± 0.020 | +0.313 ± 0.051 | +0.123 ± 0.022 | n/a |

Chips per hand (ante = 1 chip), 40,000 hands per cell, matchup cells report the mean ± 95% CI half-width.
Exact matchup value inside the sampled 95% CI: 18/19 matches (94.7%, consistent with nominal coverage).
Variance reduction from duplicate deals: 34% - 71% (median 60%).
