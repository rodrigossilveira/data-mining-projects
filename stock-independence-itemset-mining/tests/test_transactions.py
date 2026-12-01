"""Unit tests for return calculation, z-score standardization, and transaction encoding."""

import numpy as np
import pandas as pd
import pytest

from stock_independence.transactions import (
    build_transaction_matrix,
    compute_excess_returns,
    standardize_returns,
    summarize_legacy_five_bucket_pitfall,
)


def test_compute_excess_returns_subtracts_benchmark() -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    prices = pd.DataFrame(
        {
            "BOVA11": [100.0, 102.0, 99.96, 100.9596],  # +2%, -2%, +1%
            "PETR4": [10.0, 10.5, 10.29, 10.1871],      # +5%, -2%, -1%
            "VALE3": [50.0, 50.5, 50.5, 51.51],         # +1%,  0%, +2%
        },
        index=dates,
    )

    excess = compute_excess_returns(prices, benchmark="BOVA11")
    assert list(excess.columns) == ["PETR4", "VALE3"]
    assert len(excess) == 3
    assert np.allclose(excess["PETR4"].to_numpy(), [0.03, 0.0, -0.02], atol=1e-6)
    assert np.allclose(excess["VALE3"].to_numpy(), [-0.01, 0.02, 0.01], atol=1e-6)


def test_standardize_returns_uses_train_stats_without_leakage() -> None:
    train = pd.DataFrame({"AAA": [0.01, -0.01, 0.02, -0.02, 0.00]})
    test = pd.DataFrame({"AAA": [0.05, 0.06]})

    train_z, fit_stats = standardize_returns(train)
    test_z, _ = standardize_returns(test, fit_stats=fit_stats)

    expected_mean = train["AAA"].mean()
    expected_std = train["AAA"].std(ddof=1)
    assert np.isclose(train_z["AAA"].mean(), 0.0, atol=1e-12)
    assert np.allclose(
        test_z["AAA"].to_numpy(),
        (test["AAA"].to_numpy() - expected_mean) / expected_std,
    )


def test_build_transaction_matrix_both_directions_and_nans() -> None:
    z_scores = pd.DataFrame(
        {
            "AAA": [-1.5, 0.0, 1.2, np.nan],
            "BBB": [-1.0, 1.0, -0.5, 2.0],
        }
    )

    tx_both = build_transaction_matrix(z_scores, threshold=1.0, mode="both")
    assert tx_both.dtypes.eq(bool).all()
    assert list(tx_both.columns) == ["AAA_DOWN", "BBB_DOWN", "AAA_UP", "BBB_UP"]
    assert tx_both["AAA_DOWN"].tolist() == [True, False, False, False]
    assert tx_both["AAA_UP"].tolist() == [False, False, True, False]
    assert tx_both["BBB_DOWN"].tolist() == [True, False, False, False]
    assert tx_both["BBB_UP"].tolist() == [False, True, False, True]


def test_legacy_five_bucket_pitfall_exposes_150pct_threshold() -> None:
    rng = np.random.default_rng(7)
    excess = pd.DataFrame(
        rng.normal(0.0, 0.02, size=(500, 10)),
        columns=[f"STK{i}" for i in range(10)],
    )
    summary = summarize_legacy_five_bucket_pitfall(excess)

    assert pytest.approx(summary["share_pct"].sum(), abs=1e-9) == 100.0
    extreme_up = summary.loc[summary["bucket"] == "Extreme Up", "count"].item()
    extreme_down = summary.loc[summary["bucket"] == "Extreme Down", "count"].item()
    assert extreme_up == 0
    assert extreme_down == 0
