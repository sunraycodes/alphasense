"""Unit and integration tests for Phase 4 Risk Management Engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sqlalchemy import Engine

from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.core.schemas import (
    InvestmentConstraints,
    InvestmentHorizon,
    LossLimitType,
    RiskPreference,
)
from alphasense.providers.base import DataFreshness, Exchange, HistoricalSeries, OHLCVBar
from alphasense.providers.service import MarketDataService
from alphasense.providers.yahoo import YahooFinanceProvider
from alphasense.risk.drawdown import compute_drawdown_metrics, compute_performance_ratios
from alphasense.risk.portfolio_risk import evaluate_portfolio_risk
from alphasense.risk.position_sizing import (
    build_atr_stop_loss,
    calculate_risk_budgeted_position,
)
from alphasense.risk.service import RiskEngineService
from alphasense.risk.var_cvar import (
    compute_historical_var_cvar,
    compute_parametric_var_cvar,
    compute_var_metrics,
)


def _make_series_from_returns(
    symbol: str,
    returns: list[float],
    start_price: float = 1000.0,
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
                high=round(price * 1.015, 2),
                low=round(price * 0.985, 2),
                close=round(price, 2),
                adj_close=round(price, 2),
                volume=1_200_000,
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


def test_var_and_cvar_mathematical_invariants() -> None:
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(loc=0.0005, scale=0.015, size=252))

    h_var_95, h_cvar_95 = compute_historical_var_cvar(returns, confidence=0.95, horizon_days=1)
    h_var_99, h_cvar_99 = compute_historical_var_cvar(returns, confidence=0.99, horizon_days=1)
    p_var_95, p_cvar_95 = compute_parametric_var_cvar(returns, confidence=0.95, horizon_days=1)

    assert h_cvar_95 >= h_var_95 > 0.0
    assert h_cvar_99 >= h_var_99 >= h_var_95
    assert p_cvar_95 >= p_var_95 > 0.0

    var_1d = compute_var_metrics(returns, evaluated_exposure_inr=100_000.0, horizon_trading_days=1)
    var_21d = compute_var_metrics(returns, evaluated_exposure_inr=100_000.0, horizon_trading_days=21)
    assert var_21d.horizon_cvar_95_inr > var_1d.horizon_cvar_95_inr


def test_drawdown_beta_sharpe_and_sortino() -> None:
    prices = pd.Series(
        [100.0, 120.0, 90.0, 96.0, 125.0],
        index=pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC"),
    )
    dd = compute_drawdown_metrics(prices)
    assert dd.max_drawdown_pct == 25.0  # (120 -> 90) / 120
    assert dd.current_drawdown_pct == 0.0
    assert dd.max_drawdown_duration_days == 2

    rng = np.random.default_rng(7)
    mkt_ret = pd.Series(rng.normal(0.0006, 0.01, size=200))
    stock_ret = 1.5 * mkt_ret + 0.0002

    ratios = compute_performance_ratios(
        returns=stock_ret,
        benchmark_returns=mkt_ret,
        risk_free_rate_annual=0.0675,
        horizon_trading_days=21,
    )
    assert ratios["beta_vs_nifty"] is not None
    assert math.isclose(ratios["beta_vs_nifty"], 1.5, abs_tol=0.05)
    assert ratios["annualized_volatility_pct"] > 0.0
    assert ratios["sharpe_ratio"] is not None
    assert ratios["sortino_ratio"] is not None


def test_atr_stop_loss_and_strict_max_loss_position_sizing() -> None:
    constraints = InvestmentConstraints(
        capital_inr=100_000.0,
        loss_limit_type=LossLimitType.INR,
        max_loss_value=5_000.0,
        horizon=InvestmentHorizon.ONE_MONTH,
        risk_preference=RiskPreference.MODERATE,
    )
    stop = build_atr_stop_loss(
        entry_price=2_000.0,
        atr_14=40.0,
        risk_preference=constraints.risk_preference,
        horizon=constraints.horizon,
    )
    assert stop.stop_loss_price == 1_920.0
    assert stop.risk_per_share_inr == 80.0
    assert "cannot guarantee execution" in stop.gap_risk_disclaimer.lower()

    sizing = calculate_risk_budgeted_position(
        symbol="RELIANCE",
        entry_price=2_000.0,
        stop_loss=stop,
        horizon_cvar_95_pct=15.0,
        constraints=constraints,
    )
    assert sizing.recommended_shares > 0
    assert sizing.within_user_risk_limit is True
    assert sizing.max_stop_loss_risk_inr <= constraints.max_loss_inr
    assert sizing.modeled_cvar_95_inr <= constraints.max_loss_inr
    assert sizing.allocated_capital_inr <= constraints.capital_inr * 0.25

    # Tight budget that even 1 share violates -> must recommend 0 shares.
    tight_constraints = InvestmentConstraints(
        capital_inr=10_000.0,
        loss_limit_type=LossLimitType.INR,
        max_loss_value=50.0,
        horizon=InvestmentHorizon.ONE_MONTH,
        risk_preference=RiskPreference.CONSERVATIVE,
    )
    zero_sizing = calculate_risk_budgeted_position(
        symbol="EXPENSIVE",
        entry_price=5_000.0,
        stop_loss=build_atr_stop_loss(5_000.0, 150.0, RiskPreference.CONSERVATIVE, InvestmentHorizon.ONE_MONTH),
        horizon_cvar_95_pct=12.0,
        constraints=tight_constraints,
    )
    assert zero_sizing.recommended_shares == 0
    assert zero_sizing.within_user_risk_limit is True


def test_portfolio_correlation_concentration_and_constraint_audit() -> None:
    rng = np.random.default_rng(99)
    base = rng.normal(0.0005, 0.014, size=120)
    s1 = _make_series_from_returns("HDFCBANK", list(base))
    s2 = _make_series_from_returns("ICICIBANK", list(base * 0.95 + rng.normal(0, 0.002, 120)))
    s3 = _make_series_from_returns("SUNPHARMA", list(-base * 0.5 + rng.normal(0.001, 0.01, 120)))

    constraints_strict = InvestmentConstraints(
        capital_inr=200_000.0,
        loss_limit_type=LossLimitType.PERCENTAGE,
        max_loss_value=2.0,  # 4,000 INR tight cap for 3-month equity exposure
        horizon=InvestmentHorizon.THREE_MONTHS,
        risk_preference=RiskPreference.CONSERVATIVE,
    )
    report_high_exp = evaluate_portfolio_risk(
        series_map={"HDFCBANK": s1, "ICICIBANK": s2, "SUNPHARMA": s3},
        weights={"HDFCBANK": 0.45, "ICICIBANK": 0.45},
        constraints=constraints_strict,
    )
    assert report_high_exp.cash_buffer_pct == 10.0
    assert report_high_exp.correlation.avg_pairwise_correlation > 0.75
    assert len(report_high_exp.correlation.high_correlation_pairs) == 1
    assert report_high_exp.concentration.hhi == 0.5
    assert report_high_exp.constraint_satisfied is False

    # 100% Cash satisfies any valid max_loss_inr constraint.
    cash_report = evaluate_portfolio_risk(
        series_map={"HDFCBANK": s1},
        weights={"HDFCBANK": 0.0},
        constraints=constraints_strict,
    )
    assert cash_report.cash_buffer_pct == 100.0
    assert cash_report.constraint_satisfied is True


def test_phase4_risk_fastapi_endpoints(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    rng = np.random.default_rng(12)
    rel_series = _make_series_from_returns("RELIANCE", list(rng.normal(0.0008, 0.012, 180)), 2800.0)
    tcs_series = _make_series_from_returns("TCS", list(rng.normal(0.0007, 0.010, 180)), 3800.0)
    nifty_series = _make_series_from_returns("NIFTY_50", list(rng.normal(0.0005, 0.009, 180)), 22000.0)

    def to_yf(s: HistoricalSeries) -> pd.DataFrame:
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

    class FakeTicker:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df
            self.fast_info = {}

        def history(self, **kwargs: Any) -> pd.DataFrame:
            return self._df.copy()

    def factory(symbol: str) -> Any:
        if symbol == "RELIANCE.NS":
            return FakeTicker(to_yf(rel_series))
        if symbol == "TCS.NS":
            return FakeTicker(to_yf(tcs_series))
        if symbol == "^NSEI":
            return FakeTicker(to_yf(nifty_series))
        return FakeTicker(pd.DataFrame())

    cache = InMemoryTTLCache(max_items=64)
    market_service = MarketDataService(
        provider=YahooFinanceProvider(cache=cache, ticker_factory=factory),
        cache=cache,
    )
    risk_service = RiskEngineService(
        market_service=market_service,
        risk_free_rate_annual=test_settings.risk_free_rate_annual,
    )
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=cache,
        market_service=market_service,
        risk_service=risk_service,
    )

    constraints_payload = {
        "capital_inr": 200000,
        "loss_limit_type": "inr",
        "max_loss_value": 15000,
        "horizon": "1_month",
        "risk_preference": "moderate",
        "preferred_market": "NSE",
        "market_cap_preference": "large_cap",
        "sector_preferences": [],
    }

    with TestClient(app) as client:
        stock_resp = client.post("/api/v1/risk/stock/RELIANCE", json=constraints_payload)
        assert stock_resp.status_code == 200
        stock_body = stock_resp.json()
        assert stock_body["symbol"] == "RELIANCE"
        assert stock_body["position_sizing"]["within_user_risk_limit"] is True
        assert stock_body["position_sizing"]["max_stop_loss_risk_inr"] <= 15000.0
        assert stock_body["var_metrics"]["horizon_cvar_95_inr"] <= 15000.0

        port_resp = client.post(
            "/api/v1/risk/portfolio",
            json={
                "constraints": constraints_payload,
                "allocations": {"RELIANCE": 0.35, "TCS": 0.35},
            },
        )
        assert port_resp.status_code == 200
        port_body = port_resp.json()
        assert math.isclose(
            port_body["equity_allocation_pct"] + port_body["cash_buffer_pct"],
            100.0,
            abs_tol=0.05,
        )
        assert port_body["concentration"]["hhi"] == 0.5
        assert "RELIANCE" in port_body["correlation"]["symbols"]

        over_alloc_resp = client.post(
            "/api/v1/risk/portfolio",
            json={
                "constraints": constraints_payload,
                "allocations": {"RELIANCE": 0.6, "TCS": 0.6},
            },
        )
        assert over_alloc_resp.status_code == 422
