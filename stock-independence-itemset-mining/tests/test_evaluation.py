"""Unit tests for baseline correlation comparison, temporal stability, and portfolios."""

import numpy as np
import pandas as pd
import pytest

from stock_independence.evaluation import (
    evaluate_illustrative_portfolios,
    evaluate_temporal_stability,
    select_independent_portfolio,
)
from stock_independence.mining import (
    compute_full_pairwise_lift,
    extract_pairwise_table,
    mine_association_rules,
    mine_frequent_itemsets,
)


def test_compute_full_pairwise_lift_matches_fpgrowth_exactly() -> None:
    rng = np.random.default_rng(123)
    n_days = 300
    base = rng.random(n_days) < 0.2
    tx = pd.DataFrame(
        {
            "AAA_DOWN": base,
            "BBB_DOWN": base | (rng.random(n_days) < 0.05),
            "CCC_DOWN": rng.random(n_days) < 0.25,
        },
        dtype=bool,
    )

    full_lift = compute_full_pairwise_lift(tx)
    itemsets = mine_frequent_itemsets(tx, min_support=0.01, max_len=2)
    rules = mine_association_rules(itemsets, metric="lift", min_threshold=0.0)
    mined_pairs = extract_pairwise_table(rules, rule_type="co_down")

    merged = full_lift.merge(mined_pairs, on=["stock_a", "stock_b"], suffixes=("_full", "_fp"))
    assert len(merged) == 3
    assert np.allclose(merged["support_full"], merged["support_fp"])
    assert np.allclose(merged["lift_full"], merged["lift_fp"])
    assert np.allclose(merged["kulczynski_full"], merged["kulczynski_fp"])


def test_temporal_stability_and_portfolio_comparison() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=520)

    # Create 10 synthetic stocks: S0..S3 share a strong common factor; S4..S9 are idiosyncratic.
    common_factor = rng.normal(0.0, 0.025, size=len(dates))
    excess_dict = {}
    for i in range(4):
        excess_dict[f"S{i}"] = common_factor + rng.normal(0.0, 0.008, size=len(dates))
    for i in range(4, 10):
        excess_dict[f"S{i}"] = rng.normal(0.0, 0.015, size=len(dates))

    excess = pd.DataFrame(excess_dict, index=dates)
    stability = evaluate_temporal_stability(
        excess,
        split_date="2023-03-01",
        threshold=1.0,
        min_support=0.04,
        min_lift=1.5,
    )

    assert stability["n_train_rules"] > 0
    assert stability["pct_persist_gt_1"] > 80.0
    assert stability["mean_test_lift_mined"] > stability["mean_test_lift_other"]

    ind_selected = select_independent_portfolio(
        stability["train_full_lift"],
        all_symbols=list(excess.columns),
        n_stocks=4,
    )
    assert len(ind_selected) == 4
    # Independent selector should prefer idiosyncratic S4..S9 over strongly coupled S0..S3
    assert len(set(ind_selected) & {"S0", "S1", "S2", "S3"}) <= 1

    raw_test = excess.loc[stability["test_index"]]
    bench_test = pd.Series(rng.normal(0.0, 0.01, size=len(raw_test)), index=raw_test.index)
    summary, portfolios = evaluate_illustrative_portfolios(
        raw_returns_test=raw_test,
        benchmark_returns_test=bench_test,
        train_full_lift=stability["train_full_lift"],
        train_mined_pairs=stability["train_mined_pairs"],
        n_stocks=4,
        n_random=50,
        seed=42,
    )

    assert len(summary) == 4
    assert len(portfolios["independent"]) == 4
    assert len(portfolios["dependent"]) == 4
    assert "excess_volatility_pct" in summary.columns
    assert "mean_excess_pairwise_corr" in summary.columns
    bench_row = summary.loc[summary["portfolio"].str.startswith("BOVA11")]
    assert pytest.approx(bench_row["excess_volatility_pct"].item(), abs=1e-12) == 0.0
    ind_vol = summary.loc[summary["portfolio"].str.startswith("Independent"), "ann_volatility_pct"].item()
    dep_vol = summary.loc[summary["portfolio"].str.startswith("Dependent"), "ann_volatility_pct"].item()
    assert ind_vol < dep_vol
    assert (summary["max_drawdown_pct"] <= 0.0).all()
