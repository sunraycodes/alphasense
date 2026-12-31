"""Leakage-free backward-looking feature engineering for financial time series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphasense.analysis.technical import compute_atr, compute_macd, compute_rsi
from alphasense.providers.base import HistoricalSeries

FEATURE_COLUMNS: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "vol_10d",
    "vol_21d",
    "dist_sma_20",
    "dist_sma_50",
    "rsi_14_norm",
    "macd_hist_pct",
    "atr_pct",
    "volume_zscore_20d",
    "bench_ret_5d",
    "bench_ret_21d",
    "rel_strength_21d",
]


def build_feature_matrix(
    stock_series: HistoricalSeries,
    benchmark_series: HistoricalSeries | None = None,
) -> pd.DataFrame:
    """Construct strictly causal features (t uses only data <= t) indexed by timestamp."""
    df = stock_series.to_dataframe()
    if df.empty or len(df) < 60:
        raise ValueError(
            f"At least 60 trading sessions are required to build ML features for '{stock_series.symbol}'."
        )

    close = df["adj_close"].where(df["adj_close"].notna(), df["close"]).astype(float)
    raw_close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    features = pd.DataFrame(index=df.index)
    features["ret_1d"] = close.pct_change(1)
    features["ret_5d"] = close.pct_change(5)
    features["ret_10d"] = close.pct_change(10)
    features["ret_21d"] = close.pct_change(21)

    daily_ret = close.pct_change(1)
    features["vol_10d"] = daily_ret.rolling(10, min_periods=10).std()
    features["vol_21d"] = daily_ret.rolling(21, min_periods=21).std()

    sma_20 = close.rolling(20, min_periods=20).mean()
    sma_50 = close.rolling(50, min_periods=50).mean()
    features["dist_sma_20"] = (close / sma_20.replace(0.0, np.nan)) - 1.0
    features["dist_sma_50"] = (close / sma_50.replace(0.0, np.nan)) - 1.0

    rsi_14 = compute_rsi(close, period=14)
    features["rsi_14_norm"] = (rsi_14 - 50.0) / 50.0

    _, _, macd_hist = compute_macd(close)
    features["macd_hist_pct"] = macd_hist / close.replace(0.0, np.nan)

    atr_14 = compute_atr(high, low, raw_close, period=14)
    features["atr_pct"] = atr_14 / raw_close.replace(0.0, np.nan)

    vol_mean = volume.rolling(20, min_periods=20).mean()
    vol_std = volume.rolling(20, min_periods=20).std().replace(0.0, np.nan)
    features["volume_zscore_20d"] = ((volume - vol_mean) / vol_std).fillna(0.0).clip(-5.0, 5.0)

    if benchmark_series is not None and not benchmark_series.to_dataframe().empty:
        bdf = benchmark_series.to_dataframe()
        b_close = bdf["adj_close"].where(bdf["adj_close"].notna(), bdf["close"]).astype(float)
        b_aligned = b_close.reindex(df.index).ffill()
        features["bench_ret_5d"] = b_aligned.pct_change(5).fillna(0.0)
        features["bench_ret_21d"] = b_aligned.pct_change(21).fillna(0.0)
        features["rel_strength_21d"] = (
            features["ret_21d"] - features["bench_ret_21d"]
        ).fillna(0.0)
    else:
        features["bench_ret_5d"] = 0.0
        features["bench_ret_21d"] = 0.0
        features["rel_strength_21d"] = 0.0

    features = features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return features


def build_supervised_dataset(
    stock_series: HistoricalSeries,
    horizon_days: int,
    benchmark_series: HistoricalSeries | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build (X_labeled, y_forward_return, X_all) without forward data leakage.

    Target `y[t]` is the realized forward return `(P[t + H] / P[t]) - 1`.
    The final `H` rows have NaN targets and are excluded from `X_labeled, y`.
    `X_all.iloc[-1:]` provides the live inference feature vector at current date `T`.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")

    df = stock_series.to_dataframe()
    features = build_feature_matrix(stock_series, benchmark_series=benchmark_series)
    close = df["adj_close"].where(df["adj_close"].notna(), df["close"]).astype(float)

    forward_return = (close.shift(-horizon_days) / close) - 1.0
    valid_features = features.dropna()
    labeled_mask = valid_features.index.isin(forward_return.dropna().index)

    X_labeled = valid_features.loc[labeled_mask].copy()
    y_labeled = forward_return.loc[X_labeled.index].astype(float)
    return X_labeled, y_labeled, valid_features
