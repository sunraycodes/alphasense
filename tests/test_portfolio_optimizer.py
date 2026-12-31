"""Unit and integration tests for Phase 5 Portfolio Optimisation & Risk-First Allocation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sqlalchemy import Engine

from alphasense.analysis.fundamental import YahooFundamentalProvider
from alphasense.analysis.service import StockAnalysisService
from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.core.schemas import (
    InvestmentConstraints,
    InvestmentHorizon,
    LossLimitType,
    RiskPreference,
)
from alphasense.portfolio.optimizer import optimize_weights
from alphasense.portfolio.schemas import OptimizationStrategy
from alphasense.portfolio.service import PortfolioRecommendationService
from alphasense.providers.base import DataFreshness, Exchange, HistoricalSeries, OHLCVBar
from alphasense.providers.service import MarketDataService
from alphasense.providers.yahoo import YahooFinanceProvider


def _make_series(
    symbol: str,
    returns: list[float],
    start_price: float = 1000.0,
    volume: int = 2_000_000,
) -> HistoricalSeries:
    start_dt = datetime(2026, 1, 1, 3, 45, tzinfo=timezone.utc)
    bars: list[OHLCVBar] = []
    price = start_price
    for idx, ret in enumerate(returns):
        price = max(10.0, price * (1.0 + ret))
        bars.append(
            OHLCVBar(
                timestamp_utc=start_dt + timedelta(days=idx),
                open=round(price * 0.998, 2),
                high=round(price * 1.012, 2),
                low=round(price * 0.988, 2),
                close=round(price, 2),
                adj_close=round(price, 2),
                volume=volume,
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


def _to_yf_df(s: HistoricalSeries) -> pd.DataFrame:
    return s.to_dataframe().rename(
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


def test_all_four_optimization_strategies_respect_bounds_and_risk_properties() -> None:
    rng = np.random.default_rng(101)
    n = 180
    low_vol = pd.Series(rng.normal(0.0005, 0.006, n))
    med_vol = pd.Series(rng.normal(0.0007, 0.012, n))
    high_vol = pd.Series(rng.normal(0.0009, 0.024, n))
    returns_df = pd.DataFrame({"LOWVOL": low_vol, "MEDVOL": med_vol, "HIGHVOL": high_vol})
    exp_ret = pd.Series({"LOWVOL": 0.11, "MEDVOL": 0.14, "HIGHVOL": 0.18})

    for strat in (
        OptimizationStrategy.MEAN_VARIANCE,
        OptimizationStrategy.MINIMUM_VARIANCE,
        OptimizationStrategy.RISK_PARITY,
        OptimizationStrategy.CVAR_OPTIMIZATION,
    ):
        w = optimize_weights(
            returns_df=returns_df,
            expected_annual_returns=exp_ret,
            strategy=strat,
            risk_preference=RiskPreference.MODERATE,
            max_single_weight=0.60,
        )
        assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-4)
        assert all(0.0 <= val <= 0.6001 for val in w.values())

    w_min_var = optimize_weights(
        returns_df=returns_df,
        expected_annual_returns=exp_ret,
        strategy=OptimizationStrategy.MINIMUM_VARIANCE,
        risk_preference=RiskPreference.CONSERVATIVE,
        max_single_weight=0.70,
    )
    assert w_min_var["LOWVOL"] > w_min_var["HIGHVOL"]


def _build_mocked_portfolio_service(
    risk_free_rate_annual: float = 0.0675,
) -> PortfolioRecommendationService:
    rng = np.random.default_rng(55)
    n = 200
    rel = _make_series("RELIANCE", list(rng.normal(0.0008, 0.011, n)), start_price=1500.0)
    tcs = _make_series("TCS", list(rng.normal(0.0007, 0.009, n)), start_price=1800.0)
    sun = _make_series("SUNPHARMA", list(rng.normal(0.0009, 0.010, n)), start_price=1100.0)
    nifty = _make_series("NIFTY_50", list(rng.normal(0.0005, 0.008, n)), start_price=22000.0)
    vix = _make_series("INDIA_VIX", list(rng.normal(0.0, 0.01, 30)), start_price=14.0)

    series_lookup = {
        "RELIANCE.NS": _to_yf_df(rel),
        "TCS.NS": _to_yf_df(tcs),
        "SUNPHARMA.NS": _to_yf_df(sun),
        "^NSEI": _to_yf_df(nifty),
        "^INDIAVIX": _to_yf_df(vix),
    }

    class FakeMarketTicker:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df
            self.fast_info = {}

        def history(self, **kwargs: Any) -> pd.DataFrame:
            return self._df.copy()

    class FakeFundTicker:
        info = {
            "marketCap": 10_000_000_000_000.0,
            "trailingPE": 22.0,
            "priceToBook": 3.2,
            "returnOnEquity": 0.21,
            "debtToEquity": 25.0,
            "revenueGrowth": 0.14,
            "earningsGrowth": 0.16,
            "operatingMargins": 0.22,
            "freeCashflow": 90_000_000_000.0,
            "dividendYield": 0.012,
        }
        income_stmt = None
        balance_sheet = None

    cache = InMemoryTTLCache(max_items=256)
    market_service = MarketDataService(
        provider=YahooFinanceProvider(
            cache=cache,
            ticker_factory=lambda sym: FakeMarketTicker(series_lookup.get(sym, pd.DataFrame())),
        ),
        cache=cache,
    )
    fund_provider = YahooFundamentalProvider(
        cache=cache,
        ticker_factory=lambda _sym: FakeFundTicker(),
    )
    analysis_service = StockAnalysisService(
        market_service=market_service,
        fundamental_provider=fund_provider,
        cache=cache,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    return PortfolioRecommendationService(
        analysis_service=analysis_service,
        risk_free_rate_annual=risk_free_rate_annual,
    )


def test_portfolio_recommendation_enforces_max_loss_and_cash_buffer() -> None:
    service = _build_mocked_portfolio_service()

    # Tight loss budget (3% over 3 months) forces substantial cash buffer.
    constraints = InvestmentConstraints(
        capital_inr=200_000.0,
        loss_limit_type=LossLimitType.PERCENTAGE,
        max_loss_value=3.0,  # 6,000 INR max loss
        horizon=InvestmentHorizon.THREE_MONTHS,
        risk_preference=RiskPreference.MODERATE,
    )
    resp = service.recommend_portfolio(
        constraints=constraints,
        strategy=OptimizationStrategy.AUTO,
        candidate_symbols=["RELIANCE", "TCS", "SUNPHARMA"],
    )

    assert resp.opportunity_found is True
    assert resp.strategy_used == OptimizationStrategy.RISK_PARITY
    assert len(resp.opportunities) >= 1
    assert math.isclose(
        resp.invested_equity_inr + resp.cash_allocation_inr,
        resp.total_capital_inr,
        abs_tol=0.05,
    )
    assert resp.cash_allocation_pct > 20.0
    assert resp.portfolio_downside_cvar_95_inr <= constraints.max_loss_inr + 1e-4
    assert resp.portfolio_total_stop_loss_risk_inr <= constraints.max_loss_inr + 1e-4

    for opp in resp.opportunities:
        assert opp.recommended_shares >= 1
        assert opp.expected_return_low_pct <= opp.expected_return_mid_pct <= opp.expected_return_high_pct
        assert opp.stop_loss_price < opp.current_price
        assert "stop-loss" in opp.investment_rationale.lower()


def test_portfolio_recommendation_reports_no_opportunity_explicitly() -> None:
    service = _build_mocked_portfolio_service()

    # Capital smaller than every stock's share price -> explicit 100% cash response.
    tiny_constraints = InvestmentConstraints(
        capital_inr=1_000.0,
        loss_limit_type=LossLimitType.INR,
        max_loss_value=50.0,
        horizon=InvestmentHorizon.ONE_MONTH,
        risk_preference=RiskPreference.CONSERVATIVE,
    )
    resp = service.recommend_portfolio(
        constraints=tiny_constraints,
        candidate_symbols=["RELIANCE", "TCS"],
    )
    assert resp.opportunity_found is False
    assert resp.no_opportunity_reason is not None
    assert resp.cash_allocation_pct == 100.0
    assert resp.opportunities == []


def test_phase5_portfolio_fastapi_endpoint(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    portfolio_service = _build_mocked_portfolio_service(
        risk_free_rate_annual=test_settings.risk_free_rate_annual
    )
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        market_service=portfolio_service.market_service,
        analysis_service=portfolio_service.analysis_service,
        portfolio_service=portfolio_service,
    )

    payload = {
        "constraints": {
            "capital_inr": 300000,
            "loss_limit_type": "inr",
            "max_loss_value": 15000,
            "horizon": "1_month",
            "risk_preference": "moderate",
            "preferred_market": "NSE",
            "market_cap_preference": "large_cap",
            "sector_preferences": [],
        },
        "strategy": "cvar_optimization",
        "candidate_symbols": ["RELIANCE", "TCS", "SUNPHARMA"],
        "max_holdings": 3,
    }

    with TestClient(app) as client:
        resp = client.post("/api/v1/portfolio/recommend", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["opportunity_found"] is True
        assert body["strategy_used"] == "cvar_optimization"
        assert body["portfolio_downside_cvar_95_inr"] <= 15000.0
        assert body["portfolio_total_stop_loss_risk_inr"] <= 15000.0
        assert len(body["opportunities"]) >= 1
        assert body["opportunities"][0]["rank"] == 1
        assert body["portfolio_risk"]["constraint_satisfied"] is True
