"""Unit and integration tests for Phase 3 technical, fundamental, and regime engines."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
from sqlalchemy import Engine

from alphasense.analysis.fundamental import (
    YahooFundamentalProvider,
    compute_roce_from_statements,
    evaluate_fundamentals,
)
from alphasense.analysis.market_regime import analyze_market_context
from alphasense.analysis.schemas import MarketRegimeType, TrendDirection
from alphasense.analysis.service import StockAnalysisService
from alphasense.analysis.technical import analyze_technicals
from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.providers.base import (
    BenchmarkSnapshot,
    DataFreshness,
    Exchange,
    HistoricalSeries,
    OHLCVBar,
)
from alphasense.providers.service import MarketDataService
from alphasense.providers.yahoo import YahooFinanceProvider


def _make_synthetic_series(
    symbol: str,
    bars_count: int = 260,
    daily_drift: float = 0.0018,
    oscillation: float = 0.008,
    start_price: float = 1000.0,
) -> HistoricalSeries:
    start_dt = datetime(2026, 1, 1, 3, 45, tzinfo=timezone.utc)
    bars: list[OHLCVBar] = []
    price = start_price
    for idx in range(bars_count):
        wave = oscillation * math.sin(idx / 5.0)
        price = max(10.0, price * (1.0 + daily_drift + wave))
        high = price * 1.012
        low = price * 0.988
        open_p = price * (1.0 - daily_drift * 0.3)
        bars.append(
            OHLCVBar(
                timestamp_utc=start_dt + timedelta(days=idx),
                open=round(open_p, 2),
                high=round(high, 2),
                low=round(low, 2),
                close=round(price, 2),
                adj_close=round(price, 2),
                volume=1_500_000 + (idx % 10) * 50_000,
            )
        )
    return HistoricalSeries(
        symbol=symbol,
        provider_symbol=f"{symbol}.NS",
        exchange=Exchange.NSE,
        provider="synthetic",
        freshness=DataFreshness.END_OF_DAY,
        interval="1d",
        period="1y",
        bars=bars,
    )


def _series_to_yf_df(series: HistoricalSeries) -> pd.DataFrame:
    df = series.to_dataframe().rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "adj_close": "Adj Close",
            "volume": "Volume",
            "dividends": "Dividends",
            "stock_splits": "Stock Splits",
        }
    )
    return df


def test_technical_indicators_uptrend_vs_downtrend_and_relative_strength() -> None:
    strong_stock = _make_synthetic_series("TITAN", daily_drift=0.0028, oscillation=0.004)
    nifty_steady = _make_synthetic_series("NIFTY_50", daily_drift=0.0007, oscillation=0.003)

    up_snap = analyze_technicals(strong_stock, benchmark_series=nifty_steady)
    assert up_snap.sma_20 is not None
    assert up_snap.sma_50 is not None
    assert up_snap.sma_200 is not None
    assert up_snap.ema_20 is not None
    assert up_snap.rsi_14 is not None and up_snap.rsi_14 > 60.0
    assert up_snap.macd_line is not None and up_snap.macd_signal is not None
    assert up_snap.macd_line > up_snap.macd_signal
    assert up_snap.bollinger_upper > up_snap.bollinger_middle > up_snap.bollinger_lower
    assert up_snap.atr_14 is not None and up_snap.atr_14 > 0.0
    assert up_snap.adx_14 is not None and 0.0 <= up_snap.adx_14 <= 100.0
    assert up_snap.relative_strength_vs_nifty_3m_pct is not None
    assert up_snap.relative_strength_vs_nifty_3m_pct > 0.0
    assert up_snap.technical_score >= 60.0
    assert up_snap.trend_direction == TrendDirection.BULLISH

    sr = up_snap.support_resistance
    assert sr.period_low_52w is not None and sr.period_high_52w is not None
    assert sr.period_low_52w <= up_snap.latest_close <= sr.period_high_52w

    weak_stock = _make_synthetic_series("WEAKCO", daily_drift=-0.0028, oscillation=0.004)
    down_snap = analyze_technicals(weak_stock, benchmark_series=nifty_steady)
    assert down_snap.rsi_14 is not None and down_snap.rsi_14 < 40.0
    assert down_snap.macd_line is not None and down_snap.macd_line < 0.0
    assert down_snap.ema_12 is not None and down_snap.ema_26 is not None
    assert down_snap.ema_12 < down_snap.ema_26
    assert down_snap.technical_score <= 40.0
    assert down_snap.trend_direction == TrendDirection.BEARISH


def test_fundamental_evaluation_handles_complete_and_missing_data_honestly() -> None:
    strong = evaluate_fundamentals(
        symbol="TCS.NS",
        raw_metrics={
            "market_cap_inr": 1_500_000_000_000.0,
            "pe_ratio": 21.0,
            "pb_ratio": 8.0,
            "roe_pct": 42.0,
            "roce_pct": 51.0,
            "debt_to_equity": 0.05,
            "revenue_growth_pct": 14.0,
            "profit_growth_pct": 16.0,
            "operating_margin_pct": 24.5,
            "free_cash_flow_inr": 45_000_000_000.0,
            "dividend_yield_pct": 2.4,
        },
        provider="test_provider",
    )
    assert strong.symbol == "TCS"
    assert strong.data_completeness_pct == 100.0
    assert strong.fcf_yield_pct == 3.0
    assert strong.fundamental_score is not None and strong.fundamental_score >= 75.0
    assert strong.valuation_label == "Attractive Valuation"

    missing = evaluate_fundamentals(symbol="UNKNOWN", raw_metrics={}, provider="test_provider")
    assert missing.data_completeness_pct == 0.0
    assert missing.fundamental_score is None
    assert missing.valuation_label == "Unavailable"
    assert missing.pe_ratio is None


def test_yahoo_fundamental_provider_computes_roce_and_caches() -> None:
    class FakeFundTicker:
        info = {
            "marketCap": 1_000_000_000_000.0,
            "trailingPE": 20.0,
            "forwardPE": 18.0,
            "priceToBook": 3.5,
            "returnOnEquity": 0.22,
            "debtToEquity": 35.0,
            "revenueGrowth": 0.15,
            "earningsGrowth": 0.18,
            "operatingMargins": 0.20,
            "freeCashflow": 50_000_000_000.0,
            "dividendYield": 0.015,
        }
        income_stmt = pd.DataFrame(
            {"2026-03-31": [25_000_000_000.0]},
            index=["EBIT"],
        )
        balance_sheet = pd.DataFrame(
            {"2026-03-31": [150_000_000_000.0, 50_000_000_000.0]},
            index=["Total Assets", "Current Liabilities"],
        )

    assert compute_roce_from_statements(FakeFundTicker.income_stmt, FakeFundTicker.balance_sheet) == 25.0

    calls = 0

    def factory(symbol: str) -> Any:
        nonlocal calls
        calls += 1
        assert symbol == "INFY.NS"
        return FakeFundTicker()

    provider = YahooFundamentalProvider(
        cache=InMemoryTTLCache(max_items=32),
        ticker_factory=factory,
    )
    snap1 = provider.get_fundamentals("INFY", Exchange.NSE)
    snap2 = provider.get_fundamentals("INFY", Exchange.NSE)
    assert calls == 1
    assert snap1.roce_pct == 25.0
    assert snap1.roe_pct == 22.0
    assert snap2.fundamental_score == snap1.fundamental_score


def test_market_regime_and_sector_performance() -> None:
    nifty_up = _make_synthetic_series("NIFTY_50", daily_drift=0.0014, oscillation=0.003)
    vix_low = BenchmarkSnapshot(
        benchmark_id="INDIA_VIX",
        name="India VIX",
        provider_symbol="^INDIAVIX",
        provider="synthetic",
        freshness=DataFreshness.END_OF_DAY,
        last_value=11.8,
    )
    it_series = _make_synthetic_series("TCS", daily_drift=0.0025, oscillation=0.003)
    metals_series = _make_synthetic_series("TATASTEEL", daily_drift=-0.001, oscillation=0.004)

    bull_ctx = analyze_market_context(
        nifty_series=nifty_up,
        vix_snapshot=vix_low,
        sector_series_map={
            "Information Technology": [it_series],
            "Metals & Mining": [metals_series],
        },
        risk_free_rate_annual=0.0675,
    )
    assert bull_ctx.regime == MarketRegimeType.BULL_LOW_VOL
    assert bull_ctx.nifty_above_sma_50 is True
    assert bull_ctx.sector_performance[0].sector == "Information Technology"

    vix_stress = vix_low.model_copy(update={"last_value": 27.5})
    stress_ctx = analyze_market_context(nifty_series=nifty_up, vix_snapshot=vix_stress)
    assert stress_ctx.regime == MarketRegimeType.HIGH_VOL_STRESS


def test_phase3_analysis_fastapi_endpoints(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    stock_df = _series_to_yf_df(_make_synthetic_series("RELIANCE", daily_drift=0.0022))
    nifty_df = _series_to_yf_df(_make_synthetic_series("NIFTY_50", daily_drift=0.001))
    vix_df = _series_to_yf_df(
        _make_synthetic_series("INDIA_VIX", bars_count=30, daily_drift=0.0, start_price=14.2)
    )

    class FakeMarketTicker:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df
            self.fast_info = {}

        def history(self, **kwargs: Any) -> pd.DataFrame:
            return self._df.copy()

    class FakeFundTicker:
        info = {
            "marketCap": 19_000_000_000_000.0,
            "trailingPE": 24.0,
            "priceToBook": 2.4,
            "returnOnEquity": 0.16,
            "debtToEquity": 40.0,
            "revenueGrowth": 0.13,
            "earningsGrowth": 0.15,
            "operatingMargins": 0.19,
            "freeCashflow": 120_000_000_000.0,
            "dividendYield": 0.008,
        }
        income_stmt = None
        balance_sheet = None

    def market_factory(symbol: str) -> Any:
        if symbol == "MISSING.NS":
            return FakeMarketTicker(pd.DataFrame())
        if symbol == "^NSEI":
            return FakeMarketTicker(nifty_df)
        if symbol == "^INDIAVIX":
            return FakeMarketTicker(vix_df)
        return FakeMarketTicker(stock_df)

    cache = InMemoryTTLCache(max_items=128)
    market_service = MarketDataService(
        provider=YahooFinanceProvider(cache=cache, ticker_factory=market_factory),
        cache=cache,
    )
    fund_provider = YahooFundamentalProvider(
        cache=cache,
        ticker_factory=lambda _s: FakeFundTicker(),
    )
    analysis_service = StockAnalysisService(
        market_service=market_service,
        fundamental_provider=fund_provider,
        cache=cache,
        risk_free_rate_annual=test_settings.risk_free_rate_annual,
    )
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=cache,
        market_service=market_service,
        analysis_service=analysis_service,
    )

    with TestClient(app) as client:
        stock_resp = client.get("/api/v1/analysis/stock/RELIANCE")
        assert stock_resp.status_code == 200
        body = stock_resp.json()
        assert body["symbol"] == "RELIANCE"
        assert body["company_name"] == "Reliance Industries Ltd"
        assert body["technical"]["rsi_14"] is not None
        assert body["fundamental"]["pe_ratio"] == 24.0
        assert body["market_context"]["india_vix"] is not None
        assert 0.0 <= body["composite_score"] <= 100.0
        assert len(body["rationale"]) >= 2

        ctx_resp = client.get("/api/v1/analysis/market-context")
        assert ctx_resp.status_code == 200
        ctx_body = ctx_resp.json()
        assert ctx_body["nifty_50_last"] is not None
        assert len(ctx_body["sector_performance"]) >= 5

        missing_resp = client.get("/api/v1/analysis/stock/MISSING")
        assert missing_resp.status_code == 404
