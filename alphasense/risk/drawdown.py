"""Drawdown analytics, historical volatility, beta, Sharpe, and Sortino ratios."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Optional

import numpy as np
import pandas as pd

from alphasense.risk.schemas import DrawdownMetrics

TRADING_DAYS_PER_YEAR = 252


def compute_drawdown_metrics(prices: pd.Series) -> DrawdownMetrics:
    """Compute maximum drawdown, current drawdown, and peak-to-trough duration."""
    clean = prices.dropna().astype(float)
    if clean.empty:
        raise ValueError("Price series cannot be empty when computing drawdown.")

    running_peak = clean.cummax()
    drawdown_series = (clean / running_peak) - 1.0  # <= 0.0

    trough_idx = drawdown_series.idxmin()
    max_dd_pct = round(abs(float(drawdown_series.loc[trough_idx])) * 100.0, 2)
    current_dd_pct = round(abs(float(drawdown_series.iloc[-1])) * 100.0, 2)

    pre_trough = clean.loc[:trough_idx]
    peak_idx = pre_trough.idxmax() if not pre_trough.empty else trough_idx

    # Maximum underwater duration (consecutive trading bars below prior peak).
    underwater = drawdown_series < 0.0
    max_duration = 0
    current_run = 0
    for flag in underwater:
        if bool(flag):
            current_run += 1
            max_duration = max(max_duration, current_run)
        else:
            current_run = 0

    def _to_utc(val: object) -> Optional[datetime]:
        if isinstance(val, pd.Timestamp):
            dt = val.to_pydatetime()
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        if isinstance(val, datetime):
            return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
        return None

    return DrawdownMetrics(
        max_drawdown_pct=max_dd_pct,
        current_drawdown_pct=current_dd_pct,
        max_drawdown_duration_days=max_duration,
        peak_date_utc=_to_utc(peak_idx),
        trough_date_utc=_to_utc(trough_idx),
    )


def compute_performance_ratios(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate_annual: float = 0.0675,
    horizon_trading_days: int = 21,
) -> dict[str, Optional[float]]:
    """Compute annualized/horizon volatility, beta vs. Nifty 50, Sharpe, and Sortino."""
    clean = returns.dropna().astype(float)
    if len(clean) < 5:
        raise ValueError("At least 5 return observations are required for risk ratios.")

    daily_vol = float(clean.std(ddof=1))
    annual_vol_pct = round(daily_vol * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 2)
    horizon_vol_pct = round(daily_vol * math.sqrt(max(1, horizon_trading_days)) * 100.0, 2)

    daily_rf = (1.0 + risk_free_rate_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess_daily = clean - daily_rf
    mean_excess_annual = float(excess_daily.mean()) * TRADING_DAYS_PER_YEAR
    annual_vol = daily_vol * math.sqrt(TRADING_DAYS_PER_YEAR)

    sharpe: Optional[float] = None
    if annual_vol > 1e-9:
        sharpe = round(mean_excess_annual / annual_vol, 3)

    # Sortino penalizes only downside returns below the daily risk-free hurdle.
    downside_diff = np.minimum(0.0, excess_daily.to_numpy())
    downside_dev_daily = float(np.sqrt(np.mean(np.square(downside_diff))))
    downside_dev_annual = downside_dev_daily * math.sqrt(TRADING_DAYS_PER_YEAR)
    sortino: Optional[float] = None
    if downside_dev_annual > 1e-9:
        sortino = round(mean_excess_annual / downside_dev_annual, 3)

    beta: Optional[float] = None
    if benchmark_returns is not None and not benchmark_returns.dropna().empty:
        aligned = pd.concat(
            [clean.rename("asset"), benchmark_returns.dropna().astype(float).rename("bench")],
            axis=1,
            join="inner",
        ).dropna()
        if len(aligned) >= 10:
            bench_var = float(aligned["bench"].var(ddof=1))
            if bench_var > 1e-12:
                cov = float(aligned["asset"].cov(aligned["bench"]))
                beta = round(cov / bench_var, 3)

    return {
        "annualized_volatility_pct": annual_vol_pct,
        "horizon_volatility_pct": horizon_vol_pct,
        "beta_vs_nifty": beta,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
    }
