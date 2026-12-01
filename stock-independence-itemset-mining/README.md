# Stock Independence on the B3 Equity Market via Frequent Itemset Mining

An applied **Data Mining** study that uses **FP-Growth** and association rule metrics (`lift`, `confidence`, `Kulczynski`, `Zhang's metric`) to uncover asymmetric downside co-movements, cross-sector couplings, and multi-stock dependency clusters across Brazilian equities (B3).

> **Project origin & scope:** This project originated during my graduate **Data Mining** coursework (PPG) as a 2020 Google Colab prototype ([legacy notebook in `DS_projects`](https://github.com/rodrigossilveira/DS_projects/blob/main/Stocks_independence_by_itemset_mining.ipynb)). It has been rebuilt here as a clean, reproducible portfolio study—fixing the prototype's methodological bugs, expanding to multi-year adjusted data, benchmarking against linear correlation, and documenting both what works and where the approach falls short. It is an exploratory Data Mining study, not a production quantitative trading system.

---

## Why This Version Replaced the 2020 Colab Prototype

### 1. Adjusted B3 Series (`yfinance` + Parquet Snapshot) vs. Raw `COTAHIST`
The 2020 notebook read a single year (`COTAHIST_A2020.TXT`) via manual Google Drive upload using fixed-width column offsets without adjusting for corporate actions (splits, reverse splits, dividends) or liquidity.

This version switches to **adjusted close-to-close daily prices** from `yfinance` (`auto_adjust=True`) for liquid B3 equities across 9 sectors plus `BOVA11` as the Ibovespa market benchmark (`2020-01-03` to `2026-12-01`, **1,720 trading days**, **53 surviving stocks + `BOVA11`**). To guarantee permanent offline reproducibility, the cleaned panel is committed as a compact **625.4 KB Parquet snapshot** (`data/b3_adj_close.parquet`).
- **Universe rules:** Strictly **one share class per issuer** (e.g., `PETR4` without `PETR3`) to prevent trivial duplicate rules. Distinct listed holding/operating pairs (`ITSA4`/`ITUB4` and `GOAU4`/`GGBR4`) are intentionally retained as natural **positive controls**. Tickers with `< 90%` full-window trading coverage (such as post-2020 IPOs `ASAI3` and `RDOR3`) are filtered out programmatically.

### 2. Fixing the 2020 Discretization Bug (`1.5` vs. `0.015`) & 5-Row Dilution
Auditing the original 2020 notebook exposed two issues in how daily excess returns were turned into transactions:
1. **Scale bug in thresholds:** Decimal returns were cut at `> 1.5` and `<= -1.5` (meaning **±150% in a single day**, likely intended as `±0.015 = ±1.5%`), leaving **0.00%** of observations in either extreme bucket.
2. **5-row-per-day split + neutral flooding:** Splitting each trading day into 5 rows diluted all itemset supports by 5× and kept `26.75%` of all stock-days in the `Neutral` bucket.

| Legacy 2020 Bucket | Condition (Decimal Excess Return) | Valid Stock-Days | Share (%) | Effective 5-Row Support (%) |
| :--- | :--- | ---: | ---: | ---: |
| Extreme Up | `> +1.5 (+150%)` | 0 | 0.00% | 0.00% |
| Moderate Up | `(0.005, +1.5]` | 32,391 | 35.54% | 7.11% |
| Neutral | `(-0.005, +0.005]` | 24,381 | 26.75% | 5.35% |
| Moderate Down | `(-1.5, -0.005]` | 34,363 | 37.71% | 7.54% |
| Extreme Down | `<= -1.5 (-150%)` | 0 | 0.00% | 0.00% |

**Updated encoding:** Each trading day is **one transaction** containing only volatility-standardized tail deviations (`|z| >= 1.0`) of daily excess return relative to `BOVA11`:
- `TICKER_DOWN`: $z_{i,t} \le -1.0$
- `TICKER_UP`: $z_{i,t} \ge +1.0$

This yields an average of **12.07 active tail items per trading day**, placing low-volatility utilities and high-volatility cyclicals on a comparable scale.

![Standardized z-score encoding vs legacy 5-bucket scheme](figures/excess_return_discretization.png)

---

## Key Empirical Findings (`2020–2026`)

Running `FP-Growth` (`min_support = 0.025`, `max_len = 3`) and `association_rules` (`lift >= 1.5`) produces:
- **813** frequent itemsets and **1,562** association rules
- **213** pairwise `co_down` rules (**70.0% cross-sector**), **233** pairwise `co_up` rules, **224** distinct opposite-direction item-pairs, and **12** `co_down` trios

### Top Co-Down Pairs & Dependency Network

Natural holding-company controls (`GGBR4–GOAU4`, `ITSA4–ITUB4`) appear directly at the top alongside real economic clusters across pulp & paper, utilities, banking, real estate, and telecom:

| Pair | Sectors | Support | Lift | Confidence | Kulczynski |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `GGBR4` – `GOAU4` | Mining & Materials / Mining & Materials | 0.0953 | 6.712 | 0.804 | 0.800 |
| `ITSA4` – `ITUB4` | Financials / Financials | 0.0738 | 5.470 | 0.662 | 0.636 |
| `KLBN11` – `SUZB3` | Mining & Materials / Mining & Materials | 0.0622 | 5.031 | 0.588 | 0.560 |
| `ENGI11` – `EQTL3` | Utilities / Utilities | 0.0535 | 4.550 | 0.497 | 0.493 |
| `BBDC4` – `ITUB4` | Financials / Financials | 0.0477 | 4.373 | 0.488 | 0.458 |
| `CYRE3` – `EZTC3` | Real Estate / Real Estate | 0.0570 | 4.139 | 0.508 | 0.486 |
| `TIMS3` – `VIVT3` | Telecom & Tech / Telecom & Tech | 0.0634 | 4.133 | 0.517 | 0.512 |

![Co-down dependency network colored by sector](figures/co_down_network.png)

### Higher-Order Clusters (Co-Down Trios)
Frequent itemset mining surfaces simultaneous **3-stock** tail selloffs directly without post-hoc clustering:
- `CSNA3, GGBR4, GOAU4` (`Mining & Materials`): support `0.0401`, max rule lift **7.68**, max confidence **92.0%**
- `GGBR4, GOAU4, USIM5` (`Mining & Materials`): support `0.0390`, max rule lift **7.66**, max confidence **91.8%**
- `BBDC4, ITSA4, ITUB4` (`Financials`): support `0.0355`, max rule lift **7.59**, max confidence **84.7%**
- `GGBR4, GOAU4, VALE3` (`Mining & Materials`): support `0.0366`, max rule lift **7.18**, max confidence **85.1%**
- `EGIE3, ENGI11, EQTL3` (`Utilities`): support `0.0267`, max rule lift **7.01**, max confidence **75.4%**

### Opposite-Direction Excess Rules (`{A_DOWN} => {B_UP}`)
Mining both directions surfaces **224** opposite-direction excess rules (top example: `BPAC11_DOWN -> VALE3_UP` at lift `2.61`, `PRIO3_DOWN -> BBDC4_UP` at `2.56`, `MULT3_DOWN -> VALE3_UP` at `2.51`). These reflect two effects:
1. **Brazilian macro rotation:** domestic interest-rate-sensitive equities (`BPAC11`, `BBDC4`, `MULT3`, `CYRE3`) often diverge in excess returns from USD-linked commodity exporters (`VALE3`, `PRIO3`, `SUZB3`).
2. **Benchmark-centering artifact:** because `BOVA11` is market-cap weighted, large swings in heavyweights (`VALE3`, `PETR4`, `ITUB4`) pull the index itself, shifting unrelated stocks' excess return (`stock - BOVA11`) in the opposite sign.

### Baseline Comparison: Co-Down Lift vs. Linear Correlation
Across all 1,378 stock pairs, co-down lift strongly tracks excess-return Pearson correlation (**Spearman $\rho = 0.870$**), while downside and upside co-movement lifts correlate at **Spearman $\rho = 0.809$**. Still, **70.0%** of mined co-down rules link stocks across different sectors (e.g., `TAEE11–VIVT3`, `BPAC11–CYRE3`), exposing shared rate-sensitivity and tail co-movements missed by sector labels alone.

In the individual stock ranking (`score_stock_independence`), `BRKM5`, `HAPV3`, and `UGPA3` show `0` mined co-down links, whereas domestic rate/income clusters (`CPFE3`: 19 links, `TAEE11`: 18, `VIVT3`: 17, `EZTC3`: 16, `TIMS3`: 16) are the most heavily coupled.

![Co-down lift vs linear Pearson correlation](figures/lift_vs_correlation.png)

---

## Out-of-Sample Temporal Stability & Illustrative Portfolio Check

Splitting chronologically into **Train** (`2020-01-03` to `2023-12-28`, `992` days) and **Test** (`2024-01-02` to `2026-12-01`, `728` days) with standardization parameters fit strictly on Train:
- **88.6%** of the `350` co-down rules mined in `2020–2023` stayed above `lift > 1.0` out-of-sample (**68.0%** stayed `>= 1.5`).
- Mean out-of-sample lift for train-mined pairs was **2.127** vs. **1.223** for all other pairs (**Spearman $\rho = 0.459$**).

To test what greedy min-lift selection actually achieves, we compared 8-stock equal-weight portfolios in the out-of-sample window (`2024–2026`):

| Portfolio (`2024-01-02` to `2026-12-01`) | Total Ann. Vol | Active Vol vs. `BOVA11` | Max Drawdown | 5% Daily VaR | Mean Raw Corr | Mean Excess Corr |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Independent (Min-Lift, 8 stocks)` | 27.18% | **12.24%** | -33.42% | -2.19% | 0.392 | **-0.006** |
| `Random Equal-Weight (mean of 500)` | 24.64% | 12.70% | -28.29% | -2.07% | 0.344 | 0.030 |
| `Dependent (High-Lift Cluster, 8 stocks)` | 21.23% | 18.73% | -23.01% | -2.23% | 0.344 | 0.293 |
| `BOVA11 (Ibovespa ETF Benchmark)` | 19.17% | 0.00% | -21.44% | -1.51% | — | — |

**An important analytical nuance:** Because itemsets were mined on **market-adjusted excess returns**, the `Independent` portfolio (`PETR4, B3SA3, ITUB4, KLBN11, CSAN3, ENGI11, CSNA3, LWSA3`) cuts out-of-sample **active volatility (`12.24%` vs. `18.73%`)** and reduces excess pairwise correlation from **0.293 down to -0.006**. However, it did **not** lower **total raw volatility** (`27.18%` vs. `21.23%` for the USD-exporter `Dependent` cluster `GGBR4, GOAU4, USIM5, CSNA3, VALE3, SUZB3, KLBN11, SLCE3`), because minimizing excess co-down lift neither penalizes standalone volatility nor controls raw market beta.

![Out-of-sample lift persistence and total vs active volatility](figures/temporal_stability.png)

---

## Honest Limitations

- **Survivorship bias:** The stock list reflects currently liquid B3 issuers meeting `>= 90%` coverage back to 2020 rather than point-in-time historical Ibovespa membership.
- **Benchmark-subtraction distortion:** Mega-caps (`PETR4`, `VALE3`, `ITUB4`) form large weights inside `BOVA11`, mechanically shifting their excess returns against smaller constituents.
- **Hyperparameter sensitivity:** Discovered rule counts depend on the z-score tail cutoff (`1.0σ`) and `min_support` (`0.025`).
- **Diagnostic portfolio check only:** The equal-weight portfolio comparison ignores transaction costs, rebalancing, volatility targeting, and position sizing.

---

## Repository Structure

```text
stock-independence-itemset-mining/
├── README.md
├── pyproject.toml
├── data/
│   ├── tickers_metadata.csv                 # Curated B3 equity universe & sectors
│   └── b3_adj_close.parquet                 # Offline adjusted price snapshot (625.4 KB)
├── src/stock_independence/
│   ├── data.py                              # Yahoo Finance ingestion, coverage filter, Parquet I/O
│   ├── transactions.py                      # Excess returns, leakage-free z-scores, transaction encoding
│   ├── mining.py                            # FP-Growth itemsets, rules, trios, independence ranking
│   ├── evaluation.py                        # Correlation baseline, temporal split, portfolio risk metrics
│   └── plotting.py                          # Discretization, network, scatter, and stability figures
├── scripts/
│   └── run_pipeline.py                      # CLI entry point to reproduce figures and metrics
├── notebooks/
│   └── stock_independence_analysis.ipynb    # Executed narrative walkthrough
├── tests/                                   # Unit tests (transactions, mining, evaluation)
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

To explore the interactive narrative notebook, open [`notebooks/stock_independence_analysis.ipynb`](notebooks/stock_independence_analysis.ipynb).
