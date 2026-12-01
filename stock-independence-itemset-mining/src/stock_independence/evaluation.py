"""Baseline comparisons against correlation, out-of-sample stability, and portfolio checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from stock_independence.mining import (
    compute_full_pairwise_lift,
    extract_pairwise_table,
    mine_association_rules,
    mine_frequent_itemsets,
)
from stock_independence.transactions import build_transaction_matrix, standardize_returns


def compute_correlation_pairs(
    excess_returns: pd.DataFrame,
    raw_returns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute undirected pairwise Pearson and Spearman correlations."""
    cols = sorted(excess_returns.columns)
    ordered = excess_returns[cols]

    pearson_exc = ordered.corr(method="pearson").to_numpy()
    spearman_exc = ordered.corr(method="spearman").to_numpy()
    idx_i, idx_j = np.triu_indices(len(cols), k=1)

    data: dict[str, Any] = {
        "stock_a": [cols[i] for i in idx_i],
        "stock_b": [cols[j] for j in idx_j],
        "pearson_excess": pearson_exc[idx_i, idx_j],
        "spearman_excess": spearman_exc[idx_i, idx_j],
    }

    if raw_returns is not None:
        pearson_raw = raw_returns[cols].corr(method="pearson").to_numpy()
        data["pearson_raw"] = pearson_raw[idx_i, idx_j]

    return pd.DataFrame(data)


def compare_lift_and_correlation(
    full_lift_pairs: pd.DataFrame,
    mined_pairs: pd.DataFrame,
    corr_pairs: pd.DataFrame,
    metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge full co-down lift, mined-rule indicator, correlation metrics, and sectors."""
    merged = full_lift_pairs.merge(corr_pairs, on=["stock_a", "stock_b"], how="inner")

    mined_set = (
        set(zip(mined_pairs["stock_a"], mined_pairs["stock_b"], strict=False))
        if not mined_pairs.empty
        else set()
    )
    merged["is_mined_rule"] = [
        (a, b) in mined_set
        for a, b in zip(merged["stock_a"], merged["stock_b"], strict=False)
    ]

    if metadata is not None and not metadata.empty:
        sector_map = dict(zip(metadata["symbol"], metadata["sector"], strict=False))
        merged["sector_a"] = merged["stock_a"].map(sector_map).fillna("Unknown")
        merged["sector_b"] = merged["stock_b"].map(sector_map).fillna("Unknown")
        merged["same_sector"] = merged["sector_a"] == merged["sector_b"]

    return merged.sort_values("lift", ascending=False).reset_index(drop=True)


def evaluate_temporal_stability(
    excess_returns: pd.DataFrame,
    split_date: str | None = None,
    threshold: float = 1.0,
    min_support: float = 0.025,
    min_lift: float = 1.5,
) -> dict[str, Any]:
    """Evaluate whether co-down association rules learned in-sample persist out-of-sample."""
    ordered = excess_returns.sort_index()
    candidate_split = pd.Timestamp(split_date or "2024-01-01")

    test_mask = ordered.index >= candidate_split
    if int(test_mask.sum()) >= 200 and int((~test_mask).sum()) >= 200:
        train_excess = ordered.loc[~test_mask]
        test_excess = ordered.loc[test_mask]
        actual_split = str(test_excess.index.min().date())
    else:
        split_idx = int(len(ordered) * 0.70)
        train_excess = ordered.iloc[:split_idx]
        test_excess = ordered.iloc[split_idx:]
        actual_split = str(test_excess.index.min().date())

    train_z, train_stats = standardize_returns(train_excess)
    test_z, _ = standardize_returns(test_excess, fit_stats=train_stats)

    train_down_tx = build_transaction_matrix(train_z, threshold=threshold, mode="down")
    test_down_tx = build_transaction_matrix(test_z, threshold=threshold, mode="down")

    train_itemsets = mine_frequent_itemsets(train_down_tx, min_support=min_support, max_len=2)
    train_rules = mine_association_rules(train_itemsets, metric="lift", min_threshold=min_lift)
    train_mined_pairs = extract_pairwise_table(train_rules, rule_type="co_down")

    train_full_lift = compute_full_pairwise_lift(train_down_tx)
    test_full_lift = compute_full_pairwise_lift(test_down_tx)

    pairs_df = train_full_lift.merge(
        test_full_lift,
        on=["stock_a", "stock_b"],
        suffixes=("_train", "_test"),
        how="inner",
    )
    mined_set = set(zip(train_mined_pairs["stock_a"], train_mined_pairs["stock_b"], strict=False))
    pairs_df["is_mined_train"] = [
        (a, b) in mined_set
        for a, b in zip(pairs_df["stock_a"], pairs_df["stock_b"], strict=False)
    ]

    mined_df = pairs_df.loc[pairs_df["is_mined_train"]]
    other_df = pairs_df.loc[~pairs_df["is_mined_train"]]
    valid_corr = pairs_df[["lift_train", "lift_test"]].dropna()

    return {
        "split_date": actual_split,
        "train_range": (str(train_excess.index.min().date()), str(train_excess.index.max().date())),
        "test_range": (str(test_excess.index.min().date()), str(test_excess.index.max().date())),
        "n_train_days": int(len(train_excess)),
        "n_test_days": int(len(test_excess)),
        "n_train_rules": int(len(mined_df)),
        "pct_persist_gt_1": float((mined_df["lift_test"] > 1.0).mean() * 100.0) if not mined_df.empty else 0.0,
        "pct_persist_gt_1_5": float((mined_df["lift_test"] >= 1.5).mean() * 100.0) if not mined_df.empty else 0.0,
        "mean_test_lift_mined": float(mined_df["lift_test"].mean()) if not mined_df.empty else np.nan,
        "mean_test_lift_other": float(other_df["lift_test"].mean()) if not other_df.empty else np.nan,
        "spearman_train_test_lift": float(valid_corr["lift_train"].corr(valid_corr["lift_test"], method="spearman")),
        "pairs_df": pairs_df,
        "train_full_lift": train_full_lift,
        "train_mined_pairs": train_mined_pairs,
        "train_index": train_excess.index,
        "test_index": test_excess.index,
    }


def _build_lift_lookup(lift_df: pd.DataFrame, all_symbols: list[str], default_val: float = 1.0) -> pd.DataFrame:
    symbols = sorted(all_symbols)
    arr = np.full((len(symbols), len(symbols)), default_val, dtype=float)
    np.fill_diagonal(arr, 0.0)
    mat = pd.DataFrame(arr, index=symbols, columns=symbols, dtype=float)
    for _, row in lift_df.iterrows():
        a, b, val = row["stock_a"], row["stock_b"], row["lift"]
        if a in mat.index and b in mat.columns and pd.notna(val):
            mat.loc[a, b] = float(val)
            mat.loc[b, a] = float(val)
    return mat


def select_independent_portfolio(
    train_full_lift: pd.DataFrame,
    all_symbols: list[str],
    n_stocks: int = 8,
) -> list[str]:
    """Greedily select stocks with the lowest maximum co-down lift between pairs."""
    symbols = sorted(all_symbols)
    if len(symbols) <= n_stocks:
        return symbols

    lift_mat = _build_lift_lookup(train_full_lift, symbols, default_val=1.0)

    # Start from the stock with lowest average co-down lift to the universe.
    avg_lifts = {
        sym: float(lift_mat.loc[sym, [s for s in symbols if s != sym]].mean())
        for sym in symbols
    }
    first = min(symbols, key=lambda sym: (avg_lifts[sym], sym))
    selected = [first]
    remaining = [sym for sym in symbols if sym != first]

    while len(selected) < n_stocks and remaining:
        best = min(
            remaining,
            key=lambda cand: (
                float(lift_mat.loc[cand, selected].max()),
                float(lift_mat.loc[cand, selected].mean()),
                cand,
            ),
        )
        selected.append(best)
        remaining.remove(best)

    return selected


def select_dependent_portfolio(
    train_mined_pairs: pd.DataFrame,
    n_stocks: int = 8,
    fallback_lift: pd.DataFrame | None = None,
) -> list[str]:
    """Greedily select a tightly coupled cluster of high co-down lift stocks."""
    if train_mined_pairs.empty:
        if fallback_lift is None or fallback_lift.empty:
            return []
        source = fallback_lift.sort_values("lift", ascending=False)
    else:
        source = train_mined_pairs.sort_values(["lift", "support"], ascending=[False, False])

    candidates = sorted(set(source["stock_a"]) | set(source["stock_b"]))
    if len(candidates) <= n_stocks and fallback_lift is None:
        return candidates

    all_syms = (
        sorted(set(fallback_lift["stock_a"]) | set(fallback_lift["stock_b"]) | set(candidates))
        if fallback_lift is not None and not fallback_lift.empty
        else candidates
    )
    lift_mat = _build_lift_lookup(source, all_syms, default_val=0.0)

    top_row = source.iloc[0]
    selected = [str(top_row["stock_a"]), str(top_row["stock_b"])]
    remaining = [sym for sym in all_syms if sym not in selected]

    while len(selected) < n_stocks and remaining:
        best = max(
            remaining,
            key=lambda cand: (
                float(lift_mat.loc[cand, selected].mean()),
                float(lift_mat.loc[cand, selected].max()),
                cand,
            ),
        )
        selected.append(best)
        remaining.remove(best)

    return selected[:n_stocks]


def _mean_upper_corr(returns_df: pd.DataFrame | None) -> float:
    if returns_df is None or returns_df.shape[1] < 2:
        return float("nan")
    corr = returns_df.corr().to_numpy()
    idx_i, idx_j = np.triu_indices(corr.shape[0], k=1)
    return float(np.nanmean(corr[idx_i, idx_j]))


def _portfolio_risk_metrics(
    daily_returns: pd.Series,
    constituents: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    excess_constituents: pd.DataFrame | None = None,
) -> dict[str, float]:
    clean = daily_returns.dropna()
    ann_vol_pct = float(clean.std(ddof=1) * np.sqrt(252) * 100.0)
    cum = (1.0 + clean).cumprod()
    drawdown = cum / cum.cummax() - 1.0
    max_dd_pct = float(drawdown.min() * 100.0)
    var_5_pct = float(np.percentile(clean, 5) * 100.0)
    ann_return_pct = float((cum.iloc[-1] ** (252.0 / len(clean)) - 1.0) * 100.0)

    if benchmark_returns is not None:
        aligned_port, aligned_bench = clean.align(benchmark_returns.dropna(), join="inner")
        if len(aligned_port) > 1:
            active = aligned_port - aligned_bench
            excess_vol_pct = 0.0 if float(active.abs().max()) == 0.0 else float(
                active.std(ddof=1) * np.sqrt(252) * 100.0
            )
        else:
            excess_vol_pct = float("nan")
    else:
        excess_vol_pct = float("nan")

    return {
        "ann_volatility_pct": ann_vol_pct,
        "excess_volatility_pct": excess_vol_pct,
        "max_drawdown_pct": max_dd_pct,
        "daily_var_5_pct": var_5_pct,
        "ann_return_pct": ann_return_pct,
        "mean_pairwise_corr": _mean_upper_corr(constituents),
        "mean_excess_pairwise_corr": _mean_upper_corr(excess_constituents),
    }


def evaluate_illustrative_portfolios(
    raw_returns_test: pd.DataFrame,
    benchmark_returns_test: pd.Series | None,
    train_full_lift: pd.DataFrame,
    train_mined_pairs: pd.DataFrame,
    n_stocks: int = 8,
    n_random: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Compare out-of-sample risk metrics across independent, random, and dependent portfolios."""
    available = sorted(raw_returns_test.columns)
    ind_stocks = select_independent_portfolio(train_full_lift, available, n_stocks=n_stocks)
    dep_stocks = select_dependent_portfolio(
        train_mined_pairs,
        n_stocks=n_stocks,
        fallback_lift=train_full_lift,
    )

    ind_rets = raw_returns_test[ind_stocks].mean(axis=1)
    dep_rets = raw_returns_test[dep_stocks].mean(axis=1)

    excess_test = (
        raw_returns_test.sub(benchmark_returns_test, axis=0)
        if benchmark_returns_test is not None
        else None
    )

    rng = np.random.default_rng(seed)
    random_metrics = []
    for _ in range(n_random):
        sample_cols = list(rng.choice(available, size=min(n_stocks, len(available)), replace=False))
        sample_rets = raw_returns_test[sample_cols].mean(axis=1)
        random_metrics.append(
            _portfolio_risk_metrics(
                sample_rets,
                constituents=raw_returns_test[sample_cols],
                benchmark_returns=benchmark_returns_test,
                excess_constituents=excess_test[sample_cols] if excess_test is not None else None,
            )
        )
    random_df = pd.DataFrame(random_metrics).mean(axis=0).to_dict()

    rows = [
        {
            "portfolio": f"Independent (Min-Lift, {len(ind_stocks)} stocks)",
            **_portfolio_risk_metrics(
                ind_rets,
                constituents=raw_returns_test[ind_stocks],
                benchmark_returns=benchmark_returns_test,
                excess_constituents=excess_test[ind_stocks] if excess_test is not None else None,
            ),
        },
        {
            "portfolio": f"Random Equal-Weight (mean of {n_random})",
            **{k: float(v) for k, v in random_df.items()},
        },
        {
            "portfolio": f"Dependent (High-Lift Cluster, {len(dep_stocks)} stocks)",
            **_portfolio_risk_metrics(
                dep_rets,
                constituents=raw_returns_test[dep_stocks],
                benchmark_returns=benchmark_returns_test,
                excess_constituents=excess_test[dep_stocks] if excess_test is not None else None,
            ),
        },
    ]

    if benchmark_returns_test is not None and not benchmark_returns_test.dropna().empty:
        rows.append(
            {
                "portfolio": "BOVA11 (Ibovespa ETF Benchmark)",
                **_portfolio_risk_metrics(
                    benchmark_returns_test,
                    benchmark_returns=benchmark_returns_test,
                ),
            }
        )

    return pd.DataFrame(rows), {"independent": ind_stocks, "dependent": dep_stocks}
