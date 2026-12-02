# Stock Independence on the B3 Equity Market via Frequent Itemset Mining

An applied **Data Mining** study using **FP-Growth** and association rules to identify which Brazilian stocks (B3) fall together during market selloffs, which cross-sector pairs share hidden macro risks, and how far market-basket mining goes beyond linear correlation.

*Originally developed during graduate Data Mining coursework in the Graduate Program in Computer Science (PPG — Programa de Pós-Graduação em Ciência da Computação) at **DCC–UFMG** (Department of Computer Science, Federal University of Minas Gerais), and expanded into a reproducible multi-year study.*

---

## Executive Summary

When building an equity portfolio, standard linear correlation (`df.corr()`) hides critical structure: it blends quiet days with sharp selloffs, averages upside and downside behavior into one number, and stops at pairs instead of multi-stock clusters.

This study applies **Frequent Itemset Mining (`FP-Growth`)** to **1,720 trading days (2020–2026)** across **53 liquid B3 stocks** relative to the Ibovespa ETF (`BOVA11`), surfacing clear practical takeaways:

- **Redundant risks jump straight out:** Holding/operating twins (`GGBR4–GOAU4`, `ITSA4–ITUB4`), pulp exporters (`KLBN11–SUZB3`), power utilities (`ENGI11–EQTL3`), and homebuilders (`CYRE3–EZTC3`) drop together **4.1× to 6.7× more often than chance**. Pairing them does little to diversify downside risk—though it is useful when intentionally seeking concentrated sector exposure or peer confirmation.
- **Sector labels hide shared macro bets:** **70.0%** of mined co-down rules link stocks in *different* sectors (such as utilities, telecom, malls, and financials), reflecting shared sensitivity to Brazilian interest rates.
- **Natural macro-factor offsets exist—with a caveat:** Opposite-direction rules (`224` pairs) show domestic rate-sensitive stocks (`BPAC11`, `BBDC4`, `MULT3`, `CYRE3`) often outperforming `BOVA11` on days USD-linked exporters (`VALE3`, `PRIO3`) underperform, offering a relative macro hedge across FX/rate swings (though not immunity to systemic crashes).
- **Patterns persist out-of-sample:** **88.6%** of co-down rules learned in `2020–2023` stayed above `lift > 1.0` in `2024–2026`.
- **Diversifying active risk vs. total risk:** Selecting stocks with minimal co-down lift cuts out-of-sample **active volatility vs. `BOVA11` (`12.24%` vs. `18.73%`)** and reduces excess correlation to **-0.006**, while reminding us that lowering **total** volatility still requires controlling individual stock risk.

> **Read the full interactive analysis:** For complete tables, asymmetry checks, and annotated code walkthroughs, open [**`notebooks/stock_independence_analysis.ipynb`**](notebooks/stock_independence_analysis.ipynb).

---

## Methodology in Brief

1. **Universe & Benchmark Adjustment:** Corporate-action-adjusted daily close prices (`2020-01-03` to `2026-12-01`) for **53 liquid B3 equities** across 9 sectors (strictly one share class per issuer, keeping distinct holding/operating firms `ITSA4`/`ITUB4` and `GOAU4`/`GGBR4` as built-in positive controls) plus `BOVA11`. Subtracting `BOVA11`'s daily return isolates stock-specific co-movement from market-wide swings.
2. **Tail-Focused Daily Baskets (`1 day = 1 transaction`):** Each stock's daily excess return is standardized ($z$-score) so low-volatility utilities and volatile cyclicals sit on the same scale. Only material tail moves (`|z| >= 1.0`) enter each day's market basket as `TICKER_DOWN` ($z \le -1.0$) or `TICKER_UP` ($z \ge +1.0$), yielding an average of **12.07 active items per trading day**.
3. **Association Rule Mining (`FP-Growth`):** Itemsets of length `<= 3` appearing on at least `2.5%` of trading days (`min_support = 0.025`) are mined and filtered to rules with `lift >= 1.5`, evaluated alongside linear correlation baselines and chronological out-of-sample validation.

### What the Math Means in Plain English

| Metric | Intuitive Meaning | Practical Question It Answers |
| :--- | :--- | :--- |
| **Support** | Fraction of all trading days where two stocks both had tail moves. | *Does this co-movement happen often enough to matter (`>= 2.5%` of days)?* |
| **Confidence (`A -> B`)** | Percentage of `A`'s tail days where `B` also moved sharply. | *When Stock A drops sharply vs. the market, how reliably does Stock B drop too?* |
| **Lift** | Ratio of observed co-occurrence to random independence (`Lift = 1.0`). | *How many times more often do they fall together than by pure chance?* |
| **Kulczynski** | Balanced average of `Confidence(A -> B)` and `Confidence(B -> A)`. | *Is the link genuinely mutual, or distorted by one stock having rarer tail moves?* |
| **Zhang's Metric** | Normalized score from `-1` (never together) to `+1` (always together). | *Does positive co-movement hold after accounting for each stock's baseline frequency?* |

---

## Empirical Results & Practical Interpretation

Running `FP-Growth` (`min_support = 0.025`, `max_len = 3`, `lift >= 1.5`) yields **813 frequent itemsets** and **1,562 association rules**: **213 pairwise `co_down` rules** (**70.0% cross-sector**), **233 pairwise `co_up` rules**, **224 distinct opposite-direction pairs**, and **12 `co_down` trios**.

### 1. Co-Down Pairs & Dependency Network

Natural holding-company controls (`GGBR4–GOAU4` at `lift = 6.71`, `ITSA4–ITUB4` at `5.47`) top the table, validating the miner alongside strong same-sector and cross-sector clusters:

| Pair | Sectors | Support | Lift | Confidence | Kulczynski | Practical Takeaway |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `GGBR4` – `GOAU4` | Mining & Materials | 0.0953 | 6.712 | 0.804 | 0.800 | Positive control (holding/operating pair); redundant exposure. |
| `ITSA4` – `ITUB4` | Financials | 0.0738 | 5.470 | 0.662 | 0.636 | Positive control; avoid holding both for diversification. |
| `KLBN11` – `SUZB3` | Mining & Materials | 0.0622 | 5.031 | 0.588 | 0.560 | Pulp & USD twins; effective for concentrated commodity bets. |
| `ENGI11` – `EQTL3` | Utilities | 0.0535 | 4.550 | 0.497 | 0.493 | Power distribution peers; shared regulatory/rate sensitivity. |
| `BBDC4` – `ITUB4` | Financials | 0.0477 | 4.373 | 0.488 | 0.458 | Large private banks moving tightly together on credit/rate news. |
| `CYRE3` – `EZTC3` | Real Estate | 0.0570 | 4.139 | 0.508 | 0.486 | Homebuilders sensitive to long-end domestic yield moves. |
| `TIMS3` – `VIVT3` | Telecom & Tech | 0.0634 | 4.133 | 0.517 | 0.512 | Defensive telecom duopoly moving together on yield/dividend flows. |

**Diversification vs. momentum use:** When building a diversified portfolio, high-lift pairs represent overlapping bets that offer little cushion when one side stumbles. Conversely, when a macro theme (such as falling interest rates or rising pulp prices) is accelerating, tightly coupled clusters confirm genuine sector-wide participation.

![Co-down dependency network colored by sector](figures/co_down_network.png)

### 2. Higher-Order Clusters (Co-Down Trios)

Unlike pairwise correlation tables, itemset mining directly detects **3-stock simultaneous tail cascades**:
- `CSNA3, GGBR4, GOAU4` (`Mining & Materials`): support `0.0401`, max rule lift **7.68**, max confidence **92.0%**
- `GGBR4, GOAU4, USIM5` (`Mining & Materials`): support `0.0390`, max rule lift **7.66**, max confidence **91.8%**
- `BBDC4, ITSA4, ITUB4` (`Financials`): support `0.0355`, max rule lift **7.59**, max confidence **84.7%**
- `GGBR4, GOAU4, VALE3` (`Mining & Materials`): support `0.0366`, max rule lift **7.18**, max confidence **85.1%**
- `EGIE3, ENGI11, EQTL3` (`Utilities`): support `0.0267`, max rule lift **7.01**, max confidence **75.4%**

### 3. Opposite-Direction Rules (`{A_DOWN} => {B_UP}`): Relative Hedges or Index Artifacts?

Mining both directions surfaces **224** opposite-direction excess rules—for example `BPAC11_DOWN -> VALE3_UP` (`lift = 2.61`), `PRIO3_DOWN -> BBDC4_UP` (`2.56`), `PRIO3_DOWN -> MULT3_UP` (`2.55`), and `MULT3_DOWN -> VALE3_UP` (`2.51`).

- **Real hedge utility:** Pairing domestic interest-rate cyclicals (`BPAC11`, `BBDC4`, `MULT3`, `CYRE3`) with USD-linked commodity exporters (`VALE3`, `PRIO3`, `SUZB3`) provides a meaningful **relative offset** when currency or rate regimes shift—one leg tends to outperform `BOVA11` when the other lags.
- **Important caveat:** Because returns are measured *in excess of `BOVA11`*, sharp moves in index heavyweights (`VALE3`, `PETR4`, `ITUB4`) pull the index itself and mechanically push unrelated stocks' excess returns in the opposite direction. These pairs balance *relative* macro exposure, not necessarily absolute losses during systemic crises.

### 4. Baseline Comparison: Co-Down Lift vs. Linear Correlation

Across all 1,378 pairs, co-down lift aligns strongly with linear Pearson correlation (**Spearman $\rho = 0.870$**), and downside vs. upside co-movement lifts correlate at **Spearman $\rho = 0.809$**. Itemset mining adds sharpest value on **tail-specific cross-sector links** (`TAEE11–VIVT3`, `BPAC11–CYRE3`) and pairs whose overall linear correlation looks modest (`r < 0.20`) yet still co-fall `2×+` more often than chance.

Ranking individual stocks by fewest strong co-down links highlights **idiosyncratic, company-catalyst-driven names** (`BRKM5`, `HAPV3`, `UGPA3` with `0` mined links; `CSAN3`, `TUPY3` with `1`; `PETR4` with `2`) vs. **heavily synchronized domestic sector hubs** (`CPFE3`: 19 links, `TAEE11`: 18, `VIVT3`: 17, `EZTC3`: 16, `TIMS3`: 16). Low sector coupling does **not** imply low single-stock risk—only lower synchronization with sector selloffs.

![Co-down lift vs linear Pearson correlation](figures/lift_vs_correlation.png)

### 5. Out-of-Sample Temporal Stability & Portfolio Risk Check

Splitting chronologically into **Train** (`2020-01-03` to `2023-12-28`, `992` days) and **Test** (`2024-01-02` to `2026-12-01`, `728` days) with standardization fit strictly on Train:
- **88.6%** of the `350` train co-down rules stayed above `lift > 1.0` out-of-sample (**68.0%** stayed `>= 1.5`).
- Mean out-of-sample lift for train-mined pairs was **2.127** vs. **1.223** for all other pairs (**Spearman $\rho = 0.459$**).

Comparing 8-stock equal-weight portfolios in the out-of-sample period (`2024–2026`) clarifies what excess-return independence achieves in practice:

| Portfolio (`2024-01-02` to `2026-12-01`) | Total Ann. Vol | Active Vol vs. `BOVA11` | Max Drawdown | 5% Daily VaR | Mean Raw Corr | Mean Excess Corr |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Independent (Min-Lift, 8 stocks)` | 27.18% | **12.24%** | -33.42% | -2.19% | 0.392 | **-0.006** |
| `Random Equal-Weight (mean of 500)` | 24.64% | 12.70% | -28.29% | -2.07% | 0.344 | 0.030 |
| `Dependent (High-Lift Cluster, 8 stocks)` | 21.23% | 18.73% | -23.01% | -2.23% | 0.344 | 0.293 |
| `BOVA11 (Ibovespa ETF Benchmark)` | 19.17% | 0.00% | -21.44% | -1.51% | — | — |

- **What it achieves:** Selecting stocks with minimum co-down lift (`PETR4, B3SA3, ITUB4, KLBN11, CSAN3, ENGI11, CSNA3, LWSA3`) slashes out-of-sample **active tracking error (`12.24%` vs. `18.73%`)** and drives excess pairwise correlation from **0.293 down to -0.006**—eliminating accidental sector concentration vs. the market.
- **What it does not replace:** It did **not** minimize **total raw volatility** (`27.18%` vs. `21.23%` for the USD-exporter `Dependent` cluster `GGBR4, GOAU4, USIM5, CSNA3, VALE3, SUZB3, KLBN11, SLCE3`), because mining market-adjusted returns ignores individual stock volatility and raw market beta.

![Out-of-sample lift persistence and total vs active volatility](figures/temporal_stability.png)

> **Dive deeper:** All supporting code, full rule rankings, and interactive diagnostic tables are documented step-by-step in [**`notebooks/stock_independence_analysis.ipynb`**](notebooks/stock_independence_analysis.ipynb).

---

## Limitations & Caveats

- **Survivorship bias:** The universe consists of currently listed liquid B3 issuers meeting `>= 90%` coverage back to 2020 rather than point-in-time historical Ibovespa constituents.
- **Benchmark-subtraction distortion:** Heavyweights (`PETR4`, `VALE3`, `ITUB4`) form substantial shares of `BOVA11`, mechanically affecting their excess-return behavior against smaller stocks.
- **Hyperparameter sensitivity:** Itemset counts vary with the standardized tail cutoff (`1.0σ`) and minimum support (`0.025`).
- **Diagnostic portfolio check only:** The equal-weight check omits transaction costs, turnover, rebalancing, and volatility sizing, and is not an investable strategy.

---

## Evolution from the Original 2020 Coursework Prototype

This repository substantially updates the original 2020 Google Colab prototype created during the DCC–UFMG Graduate Program in Computer Science (PPG) Data Mining course ([archived notebook in `DS_projects`](https://github.com/rodrigossilveira/DS_projects/blob/main/Stocks_independence_by_itemset_mining.ipynb)).

- **Does the original coursework's core conclusion still hold?** **Yes—with sharper empirical boundaries.** Frequent itemset mining recovers persistent, economically meaningful dependency structure on B3 once the original data and discretization issues are fixed, while out-of-sample testing clarifies that market-adjusted independence controls *active benchmark risk* rather than total portfolio volatility.
- **Why this version replaced the old Colab notebook:**
  1. **Adjusted multi-year series (`yfinance` + offline Parquet) vs. raw `COTAHIST_A2020.TXT`:** Replaced a single pandemic-shock year of manual Google Drive fixed-width files (unadjusted for splits/dividends and missing liquidity filters) with 6+ years of adjusted prices (`625.4 KB` snapshot in `data/b3_adj_close.parquet`).
  2. **Fixing the `±1.5` (`±150%`) threshold bug & 5-row dilution:** The 2020 notebook discretized decimal excess returns using `> 1.5` and `<= -1.5` (likely intending `0.015` for ±1.5%), leaving **0.00%** of observations in either extreme bucket while splitting each day into 5 rows diluted support by `5×`.

| Legacy 2020 Bucket | Condition (Decimal Excess Return) | Valid Stock-Days | Share (%) | Effective 5-Row Support (%) |
| :--- | :--- | ---: | ---: | ---: |
| Extreme Up | `> +1.5 (+150%)` | 0 | 0.00% | 0.00% |
| Moderate Up | `(0.005, +1.5]` | 32,391 | 35.54% | 7.11% |
| Neutral | `(-0.005, +0.005]` | 24,381 | 26.75% | 5.35% |
| Moderate Down | `(-1.5, -0.005]` | 34,363 | 37.71% | 7.54% |
| Extreme Down | `<= -1.5 (-150%)` | 0 | 0.00% | 0.00% |

![Discretization evolution vs legacy 2020 thresholds](figures/excess_return_discretization.png)

---

## Repository Structure

```text
stock-independence-itemset-mining/
├── README.md
├── pyproject.toml
├── uv.lock
├── data/
│   ├── tickers_metadata.csv                 # Curated B3 equity universe & sectors
│   └── b3_adj_close.parquet                 # Offline adjusted price snapshot (625.4 KB)
├── src/stock_independence/
│   ├── data.py                              # Yahoo Finance ingestion, coverage filter, Parquet I/O
│   ├── transactions.py                      # Excess returns, leakage-free z-scores, transaction encoding
│   ├── mining.py                            # FP-Growth itemsets, rules, trios, independence ranking
│   ├── evaluation.py                        # Correlation baseline, temporal split, portfolio risk metrics
│   └── plotting.py                          # Tail encoding, network, scatter, and stability figures
├── scripts/
│   └── run_pipeline.py                      # CLI entry point to reproduce figures and JSON summary
├── notebooks/
│   └── stock_independence_analysis.ipynb    # Executed first-time-reader narrative walkthrough
├── tests/                                   # Offline unit tests (transactions, mining, evaluation)
└── figures/                                 # Exported PNG plots referenced above
```

---

## Quickstart (Reproducible Offline by Default)

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
cd stock-independence-itemset-mining

# 1. Create virtual environment and install dependencies
uv sync

# 2. Run unit tests (completely offline)
uv run pytest -v

# 3. Reproduce all figures and summary JSON from the offline Parquet snapshot
uv run python scripts/run_pipeline.py

# 4. (Optional) Refresh price snapshot from Yahoo Finance
uv run python scripts/run_pipeline.py --refresh-data
```
