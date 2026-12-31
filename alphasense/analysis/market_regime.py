"""Macro market-regime, India VIX volatility, and sector performance analyzer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from alphasense.analysis.schemas import (
    MarketContextReport,
    MarketRegimeType,
    SectorPerformanceItem,
    TrendDirection,
)
from alphasense.providers.base import BenchmarkSnapshot, HistoricalSeries


def _pct_return(close: pd.Series, bars: int) -> Optional[float]:
    valid = close.dropna()
    if len(valid) <= bars:
        return None
    start = float(valid.iloc[-(bars + 1)])
    end = float(valid.iloc[-1])
    if start <= 0.0:
        return None
    return round(((end - start) / start) * 100.0, 2)


def classify_india_vix(vix_value: Optional[float]) -> str:
    """Classify India VIX implied volatility level into intuitive zones."""
    if vix_value is None:
        return "Unknown"
    if vix_value < 13.0:
        return "Low Volatility (<13)"
    if vix_value < 18.0:
        return "Normal Volatility (13-18)"
    if vix_value < 24.0:
        return "Elevated Volatility (18-24)"
    return "High Stress (>24)"


def classify_interest_rate_stance(rate_annual: float) -> str:
    """Summarize Indian interest-rate backdrop from annual risk-free / repo proxy."""
    pct = rate_annual * 100.0
    if pct < 5.5:
        return f"Accommodative (~{pct:.2f}% annual benchmark yield)"
    if pct <= 6.75:
        return f"Neutral / Moderately Tight (~{pct:.2f}% annual benchmark yield)"
    return f"Restrictive (~{pct:.2f}% annual benchmark yield)"


def compute_sector_performance(
    sector_series_map: dict[str, list[HistoricalSeries]],
) -> list[SectorPerformanceItem]:
    """Aggregate 1-month and 3-month performance across sector stock baskets."""
    items: list[SectorPerformanceItem] = []
    for sector, series_list in sector_series_map.items():
        if not series_list:
            continue
        r1m_vals: list[float] = []
        r3m_vals: list[float] = []
        for s in series_list:
            df = s.to_dataframe()
            if df.empty:
                continue
            close = df["adj_close"].where(df["adj_close"].notna(), df["close"])
            r1 = _pct_return(close, 21)
            r3 = _pct_return(close, 63)
            if r1 is not None:
                r1m_vals.append(r1)
            if r3 is not None:
                r3m_vals.append(r3)

        avg_1m = round(float(np.mean(r1m_vals)), 2) if r1m_vals else None
        avg_3m = round(float(np.mean(r3m_vals)), 2) if r3m_vals else None
        ref = avg_1m if avg_1m is not None else (avg_3m or 0.0)
        if ref >= 1.5:
            trend = TrendDirection.BULLISH
        elif ref <= -1.5:
            trend = TrendDirection.BEARISH
        else:
            trend = TrendDirection.NEUTRAL

        items.append(
            SectorPerformanceItem(
                sector=sector,
                stock_count=len(series_list),
                avg_return_1m_pct=avg_1m,
                avg_return_3m_pct=avg_3m,
                trend=trend,
            )
        )

    items.sort(
        key=lambda item: item.avg_return_1m_pct if item.avg_return_1m_pct is not None else -999.0,
        reverse=True,
    )
    return items


def analyze_market_context(
    nifty_series: Optional[HistoricalSeries],
    vix_snapshot: Optional[BenchmarkSnapshot] = None,
    sector_series_map: Optional[dict[str, list[HistoricalSeries]]] = None,
    risk_free_rate_annual: float = 0.0675,
) -> MarketContextReport:
    """Synthesize Nifty 50 trend, India VIX, rate backdrop, and sector breadth."""
    nifty_last: Optional[float] = None
    nifty_1m: Optional[float] = None
    nifty_3m: Optional[float] = None
    above_50: Optional[bool] = None
    above_200: Optional[bool] = None
    realized_vol: Optional[float] = None

    if nifty_series is not None and not nifty_series.to_dataframe().empty:
        df = nifty_series.to_dataframe()
        close = df["adj_close"].where(df["adj_close"].notna(), df["close"])
        nifty_last = round(float(close.iloc[-1]), 2)
        nifty_1m = _pct_return(close, 21)
        nifty_3m = _pct_return(close, 63)

        if len(close) >= 50:
            sma50 = float(close.rolling(50).mean().iloc[-1])
            above_50 = nifty_last >= sma50
        if len(close) >= 200:
            sma200 = float(close.rolling(200).mean().iloc[-1])
            above_200 = nifty_last >= sma200

        daily_ret = close.pct_change().dropna()
        if len(daily_ret) >= 20:
            realized_vol = round(float(daily_ret.tail(21).std(ddof=1) * np.sqrt(252) * 100.0), 2)

    india_vix = round(vix_snapshot.last_value, 2) if vix_snapshot else None
    vix_zone = classify_india_vix(india_vix)

    # Determine market regime from volatility + Nifty trend.
    high_vol = (india_vix is not None and india_vix >= 24.0) or (
        realized_vol is not None and realized_vol >= 25.0
    )
    elevated_vol = (india_vix is not None and india_vix >= 18.0) or (
        realized_vol is not None and realized_vol >= 18.0
    )
    trend_up = (above_50 is True) and (above_200 is not False) and ((nifty_1m or 0.0) >= -1.0)
    trend_down = (above_50 is False) and ((nifty_1m or 0.0) < -2.0 or (nifty_3m or 0.0) < -3.0)

    if high_vol:
        regime = MarketRegimeType.HIGH_VOL_STRESS
        regime_label = "High-Volatility Stress — prioritize capital preservation and smaller position sizes"
    elif trend_down:
        regime = MarketRegimeType.BEAR_RISK_OFF
        regime_label = "Bearish / Risk-Off — defensive stance and higher cash buffer advised"
    elif trend_up and not elevated_vol:
        if india_vix is not None and india_vix < 13.0:
            regime = MarketRegimeType.BULL_LOW_VOL
            regime_label = "Bullish / Low Volatility — constructive trend environment"
        else:
            regime = MarketRegimeType.BULL_NORMAL_VOL
            regime_label = "Bullish / Normal Volatility — supportive trend with standard risk controls"
    else:
        regime = MarketRegimeType.SIDEWAYS_CAUTIOUS
        regime_label = "Sideways / Cautious — selective stock picking with strict stop-loss discipline"

    macro_notes: list[str] = [
        f"Interest-rate context: {classify_interest_rate_stance(risk_free_rate_annual)}.",
    ]
    if nifty_last is not None:
        macro_notes.append(
            f"Nifty 50 at {nifty_last:,.2f} (1M: {nifty_1m if nifty_1m is not None else 'N/A'}%, "
            f"3M: {nifty_3m if nifty_3m is not None else 'N/A'}%)."
        )
    if india_vix is not None:
        macro_notes.append(f"India VIX at {india_vix:.2f} ({vix_zone}).")
    elif realized_vol is not None:
        macro_notes.append(f"21-day annualized Nifty realized volatility is {realized_vol:.2f}%.")
    macro_notes.append(
        "Macro & event reminder: RBI policy decisions, quarterly earnings seasons, US Fed rate moves, "
        "and crude oil spikes can trigger overnight gaps across NSE/BSE equities."
    )

    sector_items = (
        compute_sector_performance(sector_series_map)
        if sector_series_map
        else []
    )

    return MarketContextReport(
        as_of_utc=datetime.now(timezone.utc),
        regime=regime,
        regime_label=regime_label,
        nifty_50_last=nifty_last,
        nifty_50_return_1m_pct=nifty_1m,
        nifty_50_return_3m_pct=nifty_3m,
        nifty_above_sma_50=above_50,
        nifty_above_sma_200=above_200,
        india_vix=india_vix,
        vix_zone=vix_zone,
        realized_vol_annual_pct=realized_vol,
        risk_free_rate_annual_pct=round(risk_free_rate_annual * 100.0, 2),
        interest_rate_stance=classify_interest_rate_stance(risk_free_rate_annual),
        macro_notes=macro_notes,
        sector_performance=sector_items,
    )
