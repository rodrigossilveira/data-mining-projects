"""Data ingestion, universe filtering, and Parquet snapshot persistence for B3 equities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

BENCHMARK_TICKER = "BOVA11.SA"
BENCHMARK_SYMBOL = "BOVA11"
REQUIRED_METADATA_COLUMNS = {"ticker", "symbol", "company", "sector"}


def load_ticker_metadata(path: Path | str) -> pd.DataFrame:
    """Load ticker metadata CSV and validate required columns."""
    df = pd.read_csv(path)
    missing = REQUIRED_METADATA_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Metadata file {path} is missing columns: {sorted(missing)}")
    return df.copy()


def _extract_close_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Handle both MultiIndex and single-ticker flat DataFrames from yfinance."""
    if raw.empty:
        raise RuntimeError("yfinance returned an empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)
        if "Close" in level_0:
            close = raw["Close"].copy()
        elif "Close" in level_1:
            close = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise KeyError(f"Could not find 'Close' level in MultiIndex columns: {raw.columns}")
    elif "Close" in raw.columns:
        col_name = tickers[0] if len(tickers) == 1 else "Close"
        close = raw[["Close"]].rename(columns={"Close": col_name})
    else:
        close = raw.copy()

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])

    return close


def download_b3_prices(
    tickers: list[str],
    start: str = "2020-01-01",
    end: str = "2026-01-01",
    benchmark: str = BENCHMARK_TICKER,
) -> pd.DataFrame:
    """Download adjusted daily close prices from Yahoo Finance for B3 tickers."""
    ordered_tickers = list(dict.fromkeys([benchmark, *tickers]))
    raw = yf.download(
        ordered_tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    close = _extract_close_frame(raw, ordered_tickers)
    close.columns = [str(col).removesuffix(".SA") for col in close.columns]
    close = close.dropna(axis=1, how="all")

    idx = pd.to_datetime(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx
    close.index.name = "Date"

    close = close.loc[~close.index.duplicated(keep="last")].sort_index()
    return close


def filter_liquid_universe(
    prices: pd.DataFrame,
    benchmark: str = BENCHMARK_SYMBOL,
    min_coverage: float = 0.90,
    max_ffill_gap: int = 3,
) -> tuple[pd.DataFrame, list[str]]:
    """Keep stocks meeting minimum trading-day coverage relative to the benchmark."""
    if benchmark not in prices.columns:
        raise ValueError(f"Benchmark '{benchmark}' not found in prices DataFrame.")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError(f"min_coverage must be in (0, 1], got {min_coverage}.")

    aligned = prices.loc[prices[benchmark].notna()].sort_index()
    coverage = aligned.notna().mean()

    kept_cols = [col for col in aligned.columns if coverage[col] >= min_coverage]
    if benchmark not in kept_cols:
        raise ValueError(
            f"Benchmark '{benchmark}' coverage ({coverage[benchmark]:.2%}) "
            f"is below min_coverage ({min_coverage:.2%})."
        )

    dropped_symbols = [col for col in aligned.columns if col not in kept_cols]
    filtered = aligned[kept_cols].ffill(limit=max_ffill_gap)
    return filtered, dropped_symbols


def save_prices_snapshot(prices: pd.DataFrame, path: Path | str) -> None:
    """Persist adjusted price panel to a Parquet snapshot."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(target, index=True)


def load_prices_snapshot(path: Path | str) -> pd.DataFrame:
    """Load adjusted price panel from a Parquet snapshot."""
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    return df.sort_index()
