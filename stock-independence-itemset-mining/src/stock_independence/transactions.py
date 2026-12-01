"""Return calculation, standardization, and binary transaction encoding."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from stock_independence.data import BENCHMARK_SYMBOL


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily close-to-close percentage returns."""
    return prices.sort_index().pct_change().dropna(how="all")


def compute_excess_returns(
    prices: pd.DataFrame,
    benchmark: str = BENCHMARK_SYMBOL,
) -> pd.DataFrame:
    """Compute daily stock returns in excess of the benchmark ETF (e.g., BOVA11)."""
    if benchmark not in prices.columns:
        raise ValueError(f"Benchmark '{benchmark}' not found in prices columns.")

    returns = compute_returns(prices)
    valid_mask = returns[benchmark].notna()
    returns = returns.loc[valid_mask]

    bench_ret = returns[benchmark]
    stock_returns = returns.drop(columns=[benchmark])
    return stock_returns.sub(bench_ret, axis=0)


def standardize_returns(
    excess_returns: pd.DataFrame,
    fit_stats: tuple[pd.Series, pd.Series] | None = None,
) -> tuple[pd.DataFrame, tuple[pd.Series, pd.Series]]:
    """Standardize daily excess returns to per-stock z-scores without leakage."""
    if fit_stats is None:
        mean = excess_returns.mean(axis=0, skipna=True)
        std = excess_returns.std(axis=0, ddof=1, skipna=True).replace(0.0, np.nan)
    else:
        mean, std = fit_stats
        mean = mean.reindex(excess_returns.columns)
        std = std.reindex(excess_returns.columns).replace(0.0, np.nan)

    z_scores = excess_returns.sub(mean, axis=1).div(std, axis=1)
    return z_scores, (mean, std)


def build_transaction_matrix(
    z_scores: pd.DataFrame,
    threshold: float = 1.0,
    mode: Literal["both", "down", "up"] = "both",
) -> pd.DataFrame:
    """Encode standardized excess returns into boolean daily market-basket transactions."""
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}.")
    if mode not in ("both", "down", "up"):
        raise ValueError(f"mode must be 'both', 'down', or 'up', got {mode!r}.")

    frames: list[pd.DataFrame] = []
    if mode in ("both", "down"):
        down = (z_scores <= -threshold).fillna(False).astype(bool)
        down.columns = [f"{col}_DOWN" for col in z_scores.columns]
        frames.append(down)

    if mode in ("both", "up"):
        up = (z_scores >= threshold).fillna(False).astype(bool)
        up.columns = [f"{col}_UP" for col in z_scores.columns]
        frames.append(up)

    if len(frames) == 1:
        return frames[0]
    return pd.concat(frames, axis=1)


def summarize_legacy_five_bucket_pitfall(
    excess_returns: pd.DataFrame,
    inner_thresh: float = 0.005,
    outer_thresh: float = 1.5,
) -> pd.DataFrame:
    """Quantify the bucket distribution under the 2020 notebook's legacy thresholds.

    The original 2020 Colab prototype discretized decimal excess returns using
    ``> 1.5``, ``> 0.005``, ``> -0.005``, ``> -1.5``, and ``<= -1.5`` (likely intending
    ``0.015`` for +/-1.5%), and split each trading day into 5 separate rows.
    """
    values = excess_returns.to_numpy(dtype=np.float64).ravel()
    values = values[~np.isnan(values)]
    total = int(values.size)

    if total == 0:
        raise ValueError("excess_returns contains no non-null values.")

    buckets = [
        ("Extreme Up", f"> +{outer_thresh:.1f} (+{outer_thresh * 100:.0f}%)", int(np.sum(values > outer_thresh))),
        (
            "Moderate Up",
            f"({inner_thresh:.3f}, +{outer_thresh:.1f}]",
            int(np.sum((values > inner_thresh) & (values <= outer_thresh))),
        ),
        (
            "Neutral",
            f"(-{inner_thresh:.3f}, +{inner_thresh:.3f}]",
            int(np.sum((values > -inner_thresh) & (values <= inner_thresh))),
        ),
        (
            "Moderate Down",
            f"(-{outer_thresh:.1f}, -{inner_thresh:.3f}]",
            int(np.sum((values > -outer_thresh) & (values <= -inner_thresh))),
        ),
        ("Extreme Down", f"<= -{outer_thresh:.1f} (-{outer_thresh * 100:.0f}%)", int(np.sum(values <= -outer_thresh))),
    ]

    rows = []
    for name, condition, count in buckets:
        share_pct = 100.0 * count / total
        rows.append(
            {
                "bucket": name,
                "condition": condition,
                "count": count,
                "share_pct": share_pct,
                "legacy_5row_support_pct": share_pct / 5.0,
            }
        )
    return pd.DataFrame(rows)
