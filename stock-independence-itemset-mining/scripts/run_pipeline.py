"""End-to-end pipeline script: builds/loads snapshot, mines patterns, saves figures, prints summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from stock_independence.data import (
    BENCHMARK_SYMBOL,
    BENCHMARK_TICKER,
    download_b3_prices,
    filter_liquid_universe,
    load_prices_snapshot,
    load_ticker_metadata,
    save_prices_snapshot,
)
from stock_independence.evaluation import (
    compare_lift_and_correlation,
    compute_correlation_pairs,
    evaluate_illustrative_portfolios,
    evaluate_temporal_stability,
)
from stock_independence.mining import (
    compute_full_pairwise_lift,
    extract_pairwise_table,
    extract_trios_table,
    mine_association_rules,
    mine_frequent_itemsets,
    score_stock_independence,
)
from stock_independence.plotting import (
    plot_co_down_network,
    plot_discretization_example,
    plot_lift_vs_correlation,
    plot_temporal_stability,
)
from stock_independence.transactions import (
    build_transaction_matrix,
    compute_excess_returns,
    compute_returns,
    standardize_returns,
    summarize_legacy_five_bucket_pitfall,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "tickers_metadata.csv"
DEFAULT_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "b3_adj_close.parquet"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures"


def run_pipeline(
    refresh_data: bool = False,
    threshold: float = 1.0,
    min_support: float = 0.025,
    min_lift: float = 1.5,
    min_coverage: float = 0.90,
) -> dict[str, object]:
    """Run the full data mining pipeline and export figures."""
    metadata = load_ticker_metadata(DEFAULT_METADATA_PATH)

    if refresh_data or not DEFAULT_SNAPSHOT_PATH.exists():
        raw_prices = download_b3_prices(
            metadata["ticker"].tolist(),
            start="2020-01-01",
            end="2026-12-31",
            benchmark=BENCHMARK_TICKER,
        )
        prices, dropped = filter_liquid_universe(raw_prices, min_coverage=min_coverage)
        save_prices_snapshot(prices, DEFAULT_SNAPSHOT_PATH)
    else:
        prices = load_prices_snapshot(DEFAULT_SNAPSHOT_PATH)
        prices, dropped = filter_liquid_universe(prices, min_coverage=min_coverage)

    raw_returns = compute_returns(prices)
    excess_returns = compute_excess_returns(prices, benchmark=BENCHMARK_SYMBOL)
    z_scores, _ = standardize_returns(excess_returns)
    legacy_summary = summarize_legacy_five_bucket_pitfall(excess_returns)

    transactions = build_transaction_matrix(z_scores, threshold=threshold, mode="both")
    down_tx = build_transaction_matrix(z_scores, threshold=threshold, mode="down")
    up_tx = build_transaction_matrix(z_scores, threshold=threshold, mode="up")

    freq_itemsets = mine_frequent_itemsets(transactions, min_support=min_support, max_len=3)
    rules = mine_association_rules(freq_itemsets, metric="lift", min_threshold=min_lift)

    pairwise_down = extract_pairwise_table(rules, rule_type="co_down", metadata=metadata)
    pairwise_up = extract_pairwise_table(rules, rule_type="co_up", metadata=metadata)
    pairwise_opposite = extract_pairwise_table(rules, rule_type="opposite", metadata=metadata)

    # Exploratory check at lower support if no opposite rules pass main support
    opp_exploratory_count = int(len(pairwise_opposite))
    if pairwise_opposite.empty:
        exp_itemsets = mine_frequent_itemsets(transactions, min_support=0.015, max_len=2)
        exp_rules = mine_association_rules(exp_itemsets, metric="lift", min_threshold=min_lift)
        opp_exploratory_count = int(len(extract_pairwise_table(exp_rules, rule_type="opposite", metadata=metadata)))

    trios_down = extract_trios_table(freq_itemsets, rules, suffix="_DOWN", metadata=metadata)
    full_down_lift = compute_full_pairwise_lift(down_tx)
    full_up_lift = compute_full_pairwise_lift(up_tx)

    stock_ranking = score_stock_independence(
        pairwise_down,
        all_symbols=list(excess_returns.columns),
        metadata=metadata,
        full_pairwise_lift=full_down_lift,
    )

    corr_pairs = compute_correlation_pairs(excess_returns, raw_returns=raw_returns)
    comparison = compare_lift_and_correlation(full_down_lift, pairwise_down, corr_pairs, metadata=metadata)
    down_vs_up = full_down_lift.merge(
        full_up_lift[["stock_a", "stock_b", "lift", "support"]],
        on=["stock_a", "stock_b"],
        suffixes=("_down", "_up"),
    )

    stability = evaluate_temporal_stability(
        excess_returns,
        split_date="2024-01-01",
        threshold=threshold,
        min_support=min_support,
        min_lift=min_lift,
    )
    test_idx = stability["test_index"]
    raw_test = raw_returns.loc[test_idx].drop(columns=[BENCHMARK_SYMBOL], errors="ignore")
    bench_test = raw_returns.loc[test_idx, BENCHMARK_SYMBOL] if BENCHMARK_SYMBOL in raw_returns.columns else None

    portfolio_summary, selected_portfolios = evaluate_illustrative_portfolios(
        raw_returns_test=raw_test,
        benchmark_returns_test=bench_test,
        train_full_lift=stability["train_full_lift"],
        train_mined_pairs=stability["train_mined_pairs"],
        n_stocks=8,
        n_random=500,
        seed=42,
    )

    DEFAULT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_discretization_example(
        excess_returns,
        z_scores,
        legacy_summary,
        symbol="PETR4",
        threshold=threshold,
        save_path=DEFAULT_FIGURES_DIR / "excess_return_discretization.png",
    )
    plot_co_down_network(
        pairwise_down,
        metadata=metadata,
        top_n_edges=45,
        save_path=DEFAULT_FIGURES_DIR / "co_down_network.png",
    )
    plot_lift_vs_correlation(
        comparison,
        save_path=DEFAULT_FIGURES_DIR / "lift_vs_correlation.png",
    )
    plot_temporal_stability(
        stability,
        portfolio_summary,
        save_path=DEFAULT_FIGURES_DIR / "temporal_stability.png",
    )
    plt.close("all")

    snapshot_kb = DEFAULT_SNAPSHOT_PATH.stat().st_size / 1024.0
    summary = {
        "date_range": [str(excess_returns.index.min().date()), str(excess_returns.index.max().date())],
        "n_trading_days": int(len(excess_returns)),
        "n_stocks": int(excess_returns.shape[1]),
        "dropped_symbols": dropped,
        "snapshot_size_kb": round(snapshot_kb, 1),
        "legacy_five_bucket": legacy_summary.to_dict(orient="records"),
        "avg_active_items_per_day": round(float(transactions.sum(axis=1).mean()), 2),
        "n_frequent_itemsets": int(len(freq_itemsets)),
        "n_rules_total": int(len(rules)),
        "n_pairwise_co_down": int(len(pairwise_down)),
        "n_pairwise_co_up": int(len(pairwise_up)),
        "n_pairwise_opposite_main": int(len(pairwise_opposite)),
        "n_pairwise_opposite_exploratory_015": opp_exploratory_count,
        "n_trios_down": int(len(trios_down)),
        "pct_cross_sector_co_down": round(float(pairwise_down["same_sector"].eq(False).mean() * 100.0), 1)
        if not pairwise_down.empty
        else 0.0,
        "spearman_pearson_vs_codown_lift": round(
            float(comparison["pearson_excess"].corr(comparison["lift"], method="spearman")), 3
        ),
        "spearman_codown_vs_coup_lift": round(
            float(down_vs_up["lift_down"].corr(down_vs_up["lift_up"], method="spearman")), 3
        ),
        "top_10_co_down_pairs": pairwise_down.head(10)[
            ["stock_a", "stock_b", "sector_a", "sector_b", "support", "lift", "confidence", "kulczynski"]
        ].round(4).to_dict(orient="records"),
        "top_10_opposite_pairs": pairwise_opposite.head(10)[
            [
                "antecedent_item",
                "consequent_item",
                "sector_a",
                "sector_b",
                "support",
                "lift",
                "confidence",
                "kulczynski",
            ]
        ].round(4).to_dict(orient="records"),
        "top_5_co_down_trios": trios_down.head(5).round(4).to_dict(orient="records"),
        "most_independent_top_10": stock_ranking.head(10)[
            ["symbol", "sector", "n_strong_links", "mean_pairwise_lift", "max_pairwise_lift"]
        ].round(4).to_dict(orient="records"),
        "least_independent_top_5": stock_ranking.tail(5)[
            ["symbol", "sector", "n_strong_links", "mean_pairwise_lift", "max_pairwise_lift"]
        ].round(4).to_dict(orient="records"),
        "temporal_stability": {
            k: v
            for k, v in stability.items()
            if k not in {"pairs_df", "train_full_lift", "train_mined_pairs", "train_index", "test_index"}
        },
        "portfolio_summary": portfolio_summary.round(3).to_dict(orient="records"),
        "selected_portfolios": selected_portfolios,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stock Independence by Itemset Mining pipeline.")
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Download fresh adjusted B3 prices from Yahoo Finance and overwrite the local Parquet snapshot.",
    )
    args = parser.parse_args()
    summary = run_pipeline(refresh_data=args.refresh_data)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
