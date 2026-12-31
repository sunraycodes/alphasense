"""Unit and integration tests for Phases 8, 9, 10, and 11."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sqlalchemy import Engine

from alphasense.analysis.schemas import SectorPerformanceItem, TrendDirection
from alphasense.app.backend.main import create_app
from alphasense.app.frontend.charts import (
    build_backtest_equity_chart,
    build_candlestick_chart,
    build_scenario_bar_chart,
    build_sector_bar_chart,
)
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.core.schemas import (
    InvestmentConstraints,
    InvestmentHorizon,
    LossLimitType,
    RiskPreference,
)
from alphasense.models.backtesting import (
    BacktestingService,
    IndianTransactionCostModel,
    monitor_model_drift,
    run_strategy_backtest,
)
from alphasense.portfolio.simulator import (
    PortfolioSimulatorService,
    run_monte_carlo_simulation,
)
from alphasense.providers.base import (
    DataFreshness,
    Exchange,
    HistoricalSeries,
    OHLCVBar,
)
from alphasense.providers.service import MarketDataService
from alphasense.providers.upstox import UpstoxProvider
from alphasense.providers.yahoo import YahooFinanceProvider


def _make_series(symbol: str, n_bars: int = 240, seed: int = 77) -> HistoricalSeries:
    rng = np.random.default_rng(seed)
    start_dt = datetime(2025, 4, 1, 3, 45, tzinfo=timezone.utc)
    bars: list[OHLCVBar] = []
    price = 1400.0
    for idx in range(n_bars):
        ret = 0.0007 + float(rng.normal(0.0, 0.012))
        price = max(20.0, price * (1.0 + ret))
        bars.append(
            OHLCVBar(
                timestamp_utc=start_dt + timedelta(days=idx),
                open=round(price * 0.997, 2),
                high=round(price * 1.013, 2),
                low=round(price * 0.987, 2),
                close=round(price, 2),
                adj_close=round(price, 2),
                volume=1_600_000,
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


def test_phase8_monte_carlo_scenarios_and_cash_invariants() -> None:
    rel = _make_series("RELIANCE", n_bars=180, seed=11)
    tcs = _make_series("TCS", n_bars=180, seed=12)
    constraints = InvestmentConstraints(
        capital_inr=200_000.0,
        loss_limit_type=LossLimitType.PERCENTAGE,
        max_loss_value=5.0,
        horizon=InvestmentHorizon.THREE_MONTHS,
        risk_preference=RiskPreference.MODERATE,
    )

    sim = run_monte_carlo_simulation(
        series_map={"RELIANCE": rel, "TCS": tcs},
        allocations={"RELIANCE": 0.4, "TCS": 0.4},
        constraints=constraints,
        num_simulations=600,
        random_seed=42,
    )
    assert sim.equity_allocation_pct == 80.0
    assert sim.cash_buffer_pct == 20.0
    assert len(sim.scenarios) == 4
    by_name = {s.scenario_name: s for s in sim.scenarios}
    assert by_name["Optimistic"].estimated_portfolio_value_inr > by_name["Base"].estimated_portfolio_value_inr
    assert by_name["Base"].estimated_portfolio_value_inr > by_name["Pessimistic"].estimated_portfolio_value_inr
    assert by_name["Pessimistic"].estimated_portfolio_value_inr >= by_name["Severe Stress"].estimated_portfolio_value_inr
    assert "never guaranteed" in sim.disclaimer.lower()

    cash_sim = run_monte_carlo_simulation(
        series_map={},
        allocations={},
        constraints=constraints,
        num_simulations=200,
    )
    assert cash_sim.cash_buffer_pct == 100.0
    assert cash_sim.probability_of_loss_pct == 0.0

    # Phase 9 Plotly chart smoke check
    assert isinstance(build_scenario_bar_chart(sim.scenarios), go.Figure)
    assert isinstance(build_candlestick_chart(rel.to_dataframe(), "RELIANCE"), go.Figure)
    assert isinstance(
        build_sector_bar_chart(
            [SectorPerformanceItem(sector="IT", stock_count=2, avg_return_1m_pct=3.5, trend=TrendDirection.BULLISH)]
        ),
        go.Figure,
    )


def test_phase10_upstox_oauth_live_quotes_and_account_sync() -> None:
    def upstox_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/login/authorization/token"):
            return httpx.Response(
                200,
                json={"access_token": "upstox-live-token-xyz", "user_id": "U12345", "user_name": "Test Trader"},
            )
        if path.endswith("/market-quote/quotes"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "NSE_EQ|INE002A01018": {
                            "last_price": 2985.5,
                            "volume": 3450000,
                            "ohlc": {"open": 2950.0, "high": 2995.0, "low": 2940.0, "close": 2960.0},
                        }
                    }
                },
            )
        if path.endswith("/user/get-funds-and-margin"):
            return httpx.Response(
                200,
                json={"data": {"equity": {"available_margin": 145000.0, "used_margin": 25000.0, "payin_amount": 0.0, "notional_cash": 0.0}}},
            )
        if path.endswith("/portfolio/long-term-holdings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "trading_symbol": "RELIANCE",
                            "isin": "INE002A01018",
                            "exchange": "NSE",
                            "quantity": 15,
                            "average_price": 2700.0,
                            "last_price": 2985.5,
                            "pnl": 4282.5,
                            "day_change_percentage": 0.86,
                        }
                    ]
                },
            )
        return httpx.Response(404)

    upstox = UpstoxProvider(
        api_key="my-api-key",
        api_secret="my-secret",
        redirect_uri="http://127.0.0.1:8000/api/v1/upstox/callback",
        cache=InMemoryTTLCache(max_items=64),
        http_client=httpx.Client(transport=httpx.MockTransport(upstox_handler)),
    )

    assert upstox.is_authenticated is False
    login_url = upstox.get_authorization_url(state="test")
    assert "api.upstox.com/v2/login/authorization/dialog" in login_url

    token_info = upstox.exchange_code_for_token("auth-code-123")
    assert token_info["authenticated"] is True
    assert upstox.is_authenticated is True

    quote = upstox.get_quote("RELIANCE", Exchange.NSE)
    assert quote.freshness == DataFreshness.REAL_TIME
    assert quote.delay_minutes == 0
    assert quote.last_price == 2985.5

    acct = upstox.get_account_summary()
    assert acct.connected is True
    assert acct.funds is not None and acct.funds.available_margin_inr == 145000.0
    assert len(acct.holdings) == 1
    assert acct.holdings[0].trading_symbol == "RELIANCE"


def test_phase11_backtesting_costs_and_model_drift() -> None:
    costs = IndianTransactionCostModel()
    fee_buy = costs.estimate_order_cost_inr(100_000.0, is_buy=True)
    fee_sell = costs.estimate_order_cost_inr(100_000.0, is_buy=False)
    assert fee_buy > fee_sell > 100.0  # Includes brokerage cap + STT + stamp duty + GST + slippage

    stock = _make_series("RELIANCE", n_bars=260, seed=90)
    nifty = _make_series("NIFTY_50", n_bars=260, seed=91)

    bt = run_strategy_backtest(
        stock_series=stock,
        benchmark_series=nifty,
        strategy="momentum_ema_rsi",
        initial_capital_inr=100_000.0,
        cost_model=costs,
    )
    assert bt.symbol == "RELIANCE"
    assert bt.final_equity_inr > 0.0
    assert bt.benchmark_nifty_return_pct is not None
    assert len(bt.equity_curve) >= 5
    assert isinstance(build_backtest_equity_chart(bt.equity_curve, "RELIANCE"), go.Figure)

    drift = monitor_model_drift(stock_series=stock, horizon_days=5)
    assert drift.oos_samples > 20
    assert drift.baseline_rmse_pct > 0.0
    assert 0.0 <= drift.expected_calibration_error_pct <= 100.0
    assert len(drift.calibration_bins) >= 1


def test_phases_8_10_11_fastapi_endpoints(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    rel = _make_series("RELIANCE", n_bars=240, seed=31)
    nifty = _make_series("NIFTY_50", n_bars=240, seed=32)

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
            return FakeTicker(to_yf(rel))
        if symbol == "^NSEI":
            return FakeTicker(to_yf(nifty))
        return FakeTicker(pd.DataFrame())

    cache = InMemoryTTLCache(max_items=64)
    market_service = MarketDataService(
        provider=YahooFinanceProvider(cache=cache, ticker_factory=factory),
        cache=cache,
    )
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=cache,
        market_service=market_service,
        simulator_service=PortfolioSimulatorService(market_service=market_service),
        upstox_provider=UpstoxProvider(cache=cache),
        backtesting_service=BacktestingService(market_service=market_service),
    )

    with TestClient(app) as client:
        sim_resp = client.post(
            "/api/v1/portfolio/simulate",
            json={
                "constraints": {
                    "capital_inr": 100000,
                    "loss_limit_type": "percentage",
                    "max_loss_value": 5.0,
                    "horizon": "1_month",
                    "risk_preference": "moderate",
                },
                "allocations": {"RELIANCE": 0.5},
                "num_simulations": 400,
            },
        )
        assert sim_resp.status_code == 200
        assert len(sim_resp.json()["scenarios"]) == 4

        acct_resp = client.get("/api/v1/upstox/account")
        assert acct_resp.status_code == 200
        assert acct_resp.json()["connected"] is False

        # Disconnected Upstox falls back gracefully to delayed Yahoo quote.
        quote_resp = client.get("/api/v1/upstox/quote/RELIANCE")
        assert quote_resp.status_code == 200
        assert quote_resp.json()["freshness"] == "delayed"

        bt_resp = client.post(
            "/api/v1/backtest/run",
            json={"symbol": "RELIANCE", "strategy": "momentum_ema_rsi", "initial_capital_inr": 100000},
        )
        assert bt_resp.status_code == 200
        assert bt_resp.json()["symbol"] == "RELIANCE"

        drift_resp = client.get("/api/v1/models/drift/RELIANCE")
        assert drift_resp.status_code == 200
        assert drift_resp.json()["symbol"] == "RELIANCE"
