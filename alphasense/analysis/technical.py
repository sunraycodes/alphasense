"""Quantitative technical indicator engine built on vectorized Pandas/NumPy math."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from alphasense.analysis.schemas import (
    SupportResistanceLevels,
    TechnicalIndicatorsSnapshot,
    TrendDirection,
)
from alphasense.providers.base import DataFreshness, Exchange, HistoricalSeries


def _last_valid(series: pd.Series) -> Optional[float]:
    """Return the final finite float in a Pandas Series, or None if unavailable."""
    if series is None or series.empty:
        return None
    valid = series.dropna()
    if valid.empty:
        return None
    val = float(valid.iloc[-1])
    return round(val, 4) if np.isfinite(val) else None


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (0-100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle zero-loss monotonic uptrends (100) and zero-gain downtrends (0) explicitly.
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger upper/middle/lower bands, bandwidth %, and %B."""
    middle = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    bandwidth_pct = ((upper - lower) / middle.replace(0.0, np.nan)) * 100.0
    band_span = (upper - lower).replace(0.0, np.nan)
    pct_b = (close - lower) / band_span
    return upper, middle, lower, bandwidth_pct, pct_b


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Wilder's Average True Range (volatility in price units)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute ADX, +DI, and -DI (trend strength regardless of direction)."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    atr = compute_atr(high, low, close, period=period).replace(0.0, np.nan)
    smooth_plus = plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    smooth_minus = minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    plus_di = 100.0 * (smooth_plus / atr)
    minus_di = 100.0 * (smooth_minus / atr)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


def estimate_support_resistance(df: pd.DataFrame) -> SupportResistanceLevels:
    """Estimate nearest support and resistance zones from swing pivots and rolling ranges."""
    if df.empty:
        return SupportResistanceLevels()

    latest_close = float(df["close"].iloc[-1])
    recent = df.tail(126)
    year_window = df.tail(252)

    period_low_52w = round(float(year_window["low"].min()), 2)
    period_high_52w = round(float(year_window["high"].max()), 2)

    # Identify local swing lows and swing highs using a 5-bar fractal window.
    lows = recent["low"]
    highs = recent["high"]
    swing_lows: list[float] = []
    swing_highs: list[float] = []

    if len(recent) >= 5:
        for idx in range(2, len(recent) - 2):
            window_low = lows.iloc[idx - 2 : idx + 3]
            if float(lows.iloc[idx]) <= float(window_low.min()):
                swing_lows.append(float(lows.iloc[idx]))
            window_high = highs.iloc[idx - 2 : idx + 3]
            if float(highs.iloc[idx]) >= float(window_high.max()):
                swing_highs.append(float(highs.iloc[idx]))

    supports_below = sorted({round(v, 2) for v in swing_lows if v <= latest_close}, reverse=True)
    resistances_above = sorted({round(v, 2) for v in swing_highs if v >= latest_close})

    # Fallback to 20-day / 63-day rolling lows and highs if no swing points sit on that side.
    if not supports_below:
        rolling_low = round(float(recent.tail(20)["low"].min()), 2)
        if rolling_low <= latest_close:
            supports_below.append(rolling_low)
        if period_low_52w < rolling_low:
            supports_below.append(period_low_52w)

    if not resistances_above:
        rolling_high = round(float(recent.tail(20)["high"].max()), 2)
        if rolling_high >= latest_close:
            resistances_above.append(rolling_high)
        if period_high_52w > rolling_high:
            resistances_above.append(period_high_52w)

    nearest_support = supports_below[0] if supports_below else None
    secondary_support = supports_below[1] if len(supports_below) > 1 else None
    nearest_resistance = resistances_above[0] if resistances_above else None
    secondary_resistance = resistances_above[1] if len(resistances_above) > 1 else None

    dist_sup = (
        round(((latest_close - nearest_support) / latest_close) * 100.0, 2)
        if nearest_support and latest_close > 0
        else None
    )
    dist_res = (
        round(((nearest_resistance - latest_close) / latest_close) * 100.0, 2)
        if nearest_resistance and latest_close > 0
        else None
    )

    return SupportResistanceLevels(
        nearest_support=nearest_support,
        secondary_support=secondary_support,
        nearest_resistance=nearest_resistance,
        secondary_resistance=secondary_resistance,
        period_low_52w=period_low_52w,
        period_high_52w=period_high_52w,
        distance_to_support_pct=dist_sup,
        distance_to_resistance_pct=dist_res,
    )


def _period_return_pct(series: pd.Series, lookback_bars: int) -> Optional[float]:
    """Calculate percentage return over `lookback_bars` trading sessions."""
    valid = series.dropna()
    if len(valid) <= lookback_bars:
        return None
    past = float(valid.iloc[-(lookback_bars + 1)])
    curr = float(valid.iloc[-1])
    if past <= 0.0:
        return None
    return round(((curr - past) / past) * 100.0, 2)


def analyze_technicals(
    series: HistoricalSeries,
    benchmark_series: Optional[HistoricalSeries] = None,
) -> TechnicalIndicatorsSnapshot:
    """Compute all Phase 3 technical indicators and plain-English signals."""
    df = series.to_dataframe()
    if df.empty or len(df) < 2:
        raise ValueError(
            f"At least 2 OHLCV bars are required for technical analysis of '{series.symbol}'."
        )

    close = df["adj_close"].where(df["adj_close"].notna(), df["close"])
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    latest_close = round(float(df["close"].iloc[-1]), 4)
    as_of_utc = df.index[-1].to_pydatetime()
    if as_of_utc.tzinfo is None:
        as_of_utc = as_of_utc.replace(tzinfo=timezone.utc)

    sma_20 = _last_valid(close.rolling(20, min_periods=20).mean())
    sma_50 = _last_valid(close.rolling(50, min_periods=50).mean())
    sma_200 = _last_valid(close.rolling(200, min_periods=200).mean())
    ema_12 = _last_valid(close.ewm(span=12, adjust=False).mean())
    ema_20 = _last_valid(close.ewm(span=20, adjust=False).mean())
    ema_26 = _last_valid(close.ewm(span=26, adjust=False).mean())
    ema_50 = _last_valid(close.ewm(span=50, adjust=False).mean())

    rsi_14 = _last_valid(compute_rsi(close, period=14))
    macd_s, sig_s, hist_s = compute_macd(close)
    macd_line = _last_valid(macd_s) if len(close) >= 26 else None
    macd_signal = _last_valid(sig_s) if len(close) >= 26 else None
    macd_histogram = _last_valid(hist_s) if len(close) >= 26 else None

    bb_up, bb_mid, bb_low, bb_bw, bb_pct_b = compute_bollinger_bands(close, period=20)
    bollinger_upper = _last_valid(bb_up)
    bollinger_middle = _last_valid(bb_mid)
    bollinger_lower = _last_valid(bb_low)
    bollinger_bandwidth_pct = _last_valid(bb_bw)
    bollinger_pct_b = _last_valid(bb_pct_b)

    atr_14 = _last_valid(compute_atr(high, low, df["close"], period=14))
    atr_pct = round((atr_14 / latest_close) * 100.0, 2) if atr_14 and latest_close > 0 else None

    adx_s, pdi_s, ndi_s = compute_adx(high, low, df["close"], period=14)
    adx_14 = _last_valid(adx_s) if len(df) >= 28 else None
    plus_di_14 = _last_valid(pdi_s) if len(df) >= 28 else None
    minus_di_14 = _last_valid(ndi_s) if len(df) >= 28 else None

    mom_1m = _period_return_pct(close, 21)
    mom_3m = _period_return_pct(close, 63)
    mom_6m = _period_return_pct(close, 126)

    # Relative strength vs. Nifty 50 (aligned on overlapping dates).
    rs_1m: Optional[float] = None
    rs_3m: Optional[float] = None
    rs_ratio: Optional[float] = None
    if benchmark_series is not None and not benchmark_series.to_dataframe().empty:
        bench_df = benchmark_series.to_dataframe()
        bench_close = bench_df["adj_close"].where(
            bench_df["adj_close"].notna(), bench_df["close"]
        )
        aligned = pd.concat(
            [close.rename("stock"), bench_close.rename("bench")],
            axis=1,
            join="inner",
        ).dropna()
        if len(aligned) >= 2:
            rs_series = aligned["stock"] / aligned["bench"]
            rs_ratio = round(float(rs_series.iloc[-1]), 6)
            if len(aligned) > 21:
                stock_1m = _period_return_pct(aligned["stock"], 21)
                bench_1m = _period_return_pct(aligned["bench"], 21)
                if stock_1m is not None and bench_1m is not None:
                    rs_1m = round(stock_1m - bench_1m, 2)
            if len(aligned) > 63:
                stock_3m = _period_return_pct(aligned["stock"], 63)
                bench_3m = _period_return_pct(aligned["bench"], 63)
                if stock_3m is not None and bench_3m is not None:
                    rs_3m = round(stock_3m - bench_3m, 2)

    latest_vol = int(volume.iloc[-1])
    avg_vol_20 = _last_valid(volume.rolling(20, min_periods=5).mean())
    vol_ratio = (
        round(latest_vol / avg_vol_20, 2)
        if avg_vol_20 is not None and avg_vol_20 > 0
        else None
    )

    # Volume trend: compare recent 5-day average volume against 20-day average.
    vol_trend = TrendDirection.NEUTRAL
    if avg_vol_20 and len(volume) >= 20:
        vol_5 = float(volume.tail(5).mean())
        if vol_5 > avg_vol_20 * 1.15 and (mom_1m or 0.0) >= 0.0:
            vol_trend = TrendDirection.BULLISH
        elif vol_5 > avg_vol_20 * 1.15 and (mom_1m or 0.0) < 0.0:
            vol_trend = TrendDirection.BEARISH

    levels = estimate_support_resistance(df)

    # Score technical posture transparently from 50 (neutral) baseline.
    score = 50.0
    signals: list[str] = []

    if sma_50 is not None:
        if latest_close > sma_50:
            score += 10.0
            signals.append(f"Price (₹{latest_close:,.2f}) is above its 50-day SMA (₹{sma_50:,.2f}), indicating medium-term uptrend support.")
        else:
            score -= 10.0
            signals.append(f"Price (₹{latest_close:,.2f}) is below its 50-day SMA (₹{sma_50:,.2f}), signaling medium-term weakness.")

    if sma_200 is not None:
        if latest_close > sma_200:
            score += 10.0
            signals.append(f"Trading above 200-day SMA (₹{sma_200:,.2f}) — long-term structural trend is positive.")
        else:
            score -= 10.0
            signals.append(f"Trading below 200-day SMA (₹{sma_200:,.2f}) — long-term trend remains under pressure.")

    if macd_line is not None and macd_signal is not None:
        if macd_line > macd_signal:
            score += 8.0
            signals.append("MACD is above its signal line (positive momentum crossover).")
        else:
            score -= 8.0
            signals.append("MACD is below its signal line (momentum cooling/bearish).")

    if rsi_14 is not None:
        if 45.0 <= rsi_14 <= 68.0:
            score += 7.0
            signals.append(f"RSI(14) at {rsi_14:.1f} sits in a healthy bullish zone without extreme overbought stretch.")
        elif rsi_14 > 70.0:
            score -= 3.0
            signals.append(f"RSI(14) at {rsi_14:.1f} is overbought (>70); short-term pullback risk is elevated.")
        elif rsi_14 < 30.0:
            score -= 4.0
            signals.append(f"RSI(14) at {rsi_14:.1f} is oversold (<30); watch for stabilization before assuming a bottom.")
        else:
            score -= 3.0
            signals.append(f"RSI(14) at {rsi_14:.1f} shows subdued buying momentum.")

    if adx_14 is not None and plus_di_14 is not None and minus_di_14 is not None:
        if adx_14 >= 25.0:
            if plus_di_14 > minus_di_14:
                score += 7.0
                signals.append(f"ADX(14) at {adx_14:.1f} confirms a strong directional uptrend (+DI > -DI).")
            else:
                score -= 7.0
                signals.append(f"ADX(14) at {adx_14:.1f} confirms a strong directional downtrend (-DI > +DI).")
        else:
            signals.append(f"ADX(14) at {adx_14:.1f} (<25) indicates a range-bound or weak-trend market.")

    if rs_3m is not None:
        if rs_3m > 2.0:
            score += 8.0
            signals.append(f"Outperforming Nifty 50 by +{rs_3m:.2f}% over 3 months (positive relative strength).")
        elif rs_3m < -2.0:
            score -= 8.0
            signals.append(f"Underperforming Nifty 50 by {rs_3m:.2f}% over 3 months (negative relative strength).")

    bounded_score = round(max(0.0, min(100.0, score)), 2)
    if bounded_score >= 60.0:
        direction = TrendDirection.BULLISH
    elif bounded_score <= 40.0:
        direction = TrendDirection.BEARISH
    else:
        direction = TrendDirection.NEUTRAL

    return TechnicalIndicatorsSnapshot(
        symbol=series.symbol,
        exchange=series.exchange,
        as_of_utc=as_of_utc,
        bars_analyzed=len(df),
        latest_close=latest_close,
        freshness=series.freshness,
        sma_20=sma_20,
        sma_50=sma_50,
        sma_200=sma_200,
        ema_12=ema_12,
        ema_20=ema_20,
        ema_26=ema_26,
        ema_50=ema_50,
        rsi_14=rsi_14,
        macd_line=macd_line,
        macd_signal=macd_signal,
        macd_histogram=macd_histogram,
        adx_14=adx_14,
        plus_di_14=plus_di_14,
        minus_di_14=minus_di_14,
        bollinger_upper=bollinger_upper,
        bollinger_middle=bollinger_middle,
        bollinger_lower=bollinger_lower,
        bollinger_bandwidth_pct=bollinger_bandwidth_pct,
        bollinger_pct_b=bollinger_pct_b,
        atr_14=atr_14,
        atr_pct=atr_pct,
        momentum_1m_pct=mom_1m,
        momentum_3m_pct=mom_3m,
        momentum_6m_pct=mom_6m,
        relative_strength_vs_nifty_1m_pct=rs_1m,
        relative_strength_vs_nifty_3m_pct=rs_3m,
        relative_strength_ratio=rs_ratio,
        latest_volume=latest_vol,
        avg_volume_20d=avg_vol_20,
        volume_ratio_20d=vol_ratio,
        volume_trend=vol_trend,
        support_resistance=levels,
        technical_score=bounded_score,
        trend_direction=direction,
        signals=signals,
    )
