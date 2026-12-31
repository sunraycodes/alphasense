"""Unit and integration tests for Phase 6 ML Forecasting Engine & Leakage Prevention."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.core.schemas import InvestmentHorizon
from alphasense.database.models import MarketPredictionRecord
from alphasense.models.baseline import (
    LinearRegressionForecaster,
    RandomForestForecaster,
)
from alphasense.models.evaluation import (
    evaluate_model_walk_forward,
    generate_walk_forward_splits,
)
from alphasense.models.features import build_feature_matrix, build_supervised_dataset
from alphasense.models.forecasting import ForecastingService, build_return_distribution
from alphasense.models.lstm_model import LSTMForecaster
from alphasense.providers.base import DataFreshness, Exchange, HistoricalSeries, OHLCVBar
from alphasense.providers.service import MarketDataService
from alphasense.providers.yahoo import YahooFinanceProvider


def _make_series(
    symbol: str,
    n_bars: int = 320,
    seed: int = 21,
    drift: float = 0.0007,
) -> HistoricalSeries:
    rng = np.random.default_rng(seed)
    start_dt = datetime(2025, 1, 1, 3, 45, tzinfo=timezone.utc)
    bars: list[OHLCVBar] = []
    price = 1200.0
    prev_ret = 0.0
    for idx in range(n_bars):
        # Slight autoregressive momentum + noise so models have learnable structure.
        ret = drift + 0.15 * prev_ret + float(rng.normal(0.0, 0.012))
        prev_ret = ret
        price = max(20.0, price * (1.0 + ret))
        bars.append(
            OHLCVBar(
                timestamp_utc=start_dt + timedelta(days=idx),
                open=round(price * 0.997, 2),
                high=round(price * 1.013, 2),
                low=round(price * 0.987, 2),
                close=round(price, 2),
                adj_close=round(price, 2),
                volume=int(1_500_000 + rng.integers(0, 600_000)),
            )
        )
    return HistoricalSeries(
        symbol=symbol,
        provider_symbol=f"{symbol}.NS",
        exchange=Exchange.NSE,
        provider="synthetic",
        freshness=DataFreshness.END_OF_DAY,
        interval="1d",
        period="2y",
        bars=bars,
    )


def test_causal_features_have_zero_future_leakage_and_purged_splits() -> None:
    series_a = _make_series("RELIANCE", n_bars=260, seed=10)
    # Alter prices ONLY in the last 30 bars; earlier features must remain bit-for-bit identical.
    modified_bars = [b.model_copy() for b in series_a.bars]
    for i in range(230, 260):
        modified_bars[i] = modified_bars[i].model_copy(
            update={
                "close": modified_bars[i].close * 1.5,
                "adj_close": modified_bars[i].close * 1.5,
                "high": modified_bars[i].high * 1.5,
                "low": modified_bars[i].low * 1.5,
            }
        )
    series_b = series_a.model_copy(update={"bars": modified_bars})

    feat_a = build_feature_matrix(series_a).iloc[:225]
    feat_b = build_feature_matrix(series_b).iloc[:225]
    pd.testing.assert_frame_equal(feat_a, feat_b)

    horizon_days = 10
    folds = generate_walk_forward_splits(n_samples=200, purge_gap=horizon_days, n_splits=4)
    assert len(folds) >= 3
    for fold in folds:
        assert fold.test_start - fold.train_end >= horizon_days


def test_walk_forward_transaction_costs_and_distribution_calibration() -> None:
    series = _make_series("TCS", n_bars=320, seed=33, drift=0.001)
    X, y, _ = build_supervised_dataset(series, horizon_days=5)
    folds = generate_walk_forward_splits(len(X), purge_gap=5, n_splits=4)

    zero_cost_m, res_lr = evaluate_model_walk_forward(
        model_factory=LinearRegressionForecaster,
        model_cls=LinearRegressionForecaster,
        X=X,
        y=y,
        folds=folds,
        horizon_days=5,
        transaction_cost_bps=0.0,
    )
    high_cost_m, _ = evaluate_model_walk_forward(
        model_factory=LinearRegressionForecaster,
        model_cls=LinearRegressionForecaster,
        X=X,
        y=y,
        folds=folds,
        horizon_days=5,
        transaction_cost_bps=50.0,
    )
    assert zero_cost_m.available is True
    assert zero_cost_m.oos_samples > 20
    assert (high_cost_m.net_strategy_return_pct or 0.0) <= (
        zero_cost_m.gross_strategy_return_pct or 0.0
    )

    rf_m, _ = evaluate_model_walk_forward(
        model_factory=RandomForestForecaster,
        model_cls=RandomForestForecaster,
        X=X,
        y=y,
        folds=folds,
        horizon_days=5,
    )
    assert rf_m.available is True

    # LSTM reports gracefully when torch is omitted or evaluates cleanly if present.
    lstm_m, _ = evaluate_model_walk_forward(
        model_factory=LSTMForecaster,
        model_cls=LSTMForecaster,
        X=X,
        y=y,
        folds=folds,
        horizon_days=5,
    )
    assert isinstance(lstm_m.available, bool)

    dist = build_return_distribution(point_pred=0.02, oos_residuals=res_lr)
    assert dist.interval_95_low_pct <= dist.interval_80_low_pct <= dist.median_return_pct
    assert dist.median_return_pct <= dist.interval_80_high_pct <= dist.interval_95_high_pct
    assert dist.downside_cvar_95_pct <= dist.downside_risk_p05_pct
    assert 0.0 <= dist.prob_positive_return <= 1.0


def test_phase6_forecast_endpoints_and_accuracy_tracking(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    rel = _make_series("RELIANCE", n_bars=320, seed=44)
    nifty = _make_series("NIFTY_50", n_bars=320, seed=45, drift=0.0005)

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
    forecast_service = ForecastingService(market_service=market_service)
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=cache,
        market_service=market_service,
        forecasting_service=forecast_service,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/forecast/RELIANCE",
            json={
                "horizon": InvestmentHorizon.ONE_MONTH.value,
                "exchange": "NSE",
                "period": "2y",
                "persist_prediction": True,
                "transaction_cost_bps": 15.0,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["symbol"] == "RELIANCE"
        assert body["persisted_prediction_id"] is not None
        model_names = {m["model_name"] for m in body["model_comparison"]}
        assert {"historical_mean_baseline", "linear_ridge", "random_forest", "xgboost"}.issubset(
            model_names
        )
        assert body["selected_model"] in model_names
        dist = body["distribution"]
        assert dist["interval_95_low_pct"] <= dist["expected_return_pct"] <= dist["interval_95_high_pct"]

        # Seed a matured historical prediction to verify realized-outcome tracking.
        with Session(test_engine) as session:
            past_dt = rel.bars[100].timestamp_utc
            matured_dt = rel.bars[121].timestamp_utc
            session.add(
                MarketPredictionRecord(
                    symbol="RELIANCE",
                    exchange="NSE",
                    horizon="1_month",
                    target_trading_days=21,
                    model_used="xgboost",
                    predicted_return_pct=2.5,
                    prob_positive_return=0.62,
                    entry_price=rel.bars[100].close,
                    created_at_utc=past_dt,
                    target_date_utc=matured_dt,
                )
            )
            session.commit()
            rows = session.scalars(select(MarketPredictionRecord)).all()
            assert len(rows) == 2

        hist_resp = client.get("/api/v1/forecast/history/RELIANCE")
        assert hist_resp.status_code == 200
        history = hist_resp.json()
        assert len(history) == 2
        statuses = {item["status"] for item in history}
        assert "pending" in statuses
        assert "evaluated" in statuses
        evaluated_item = next(item for item in history if item["status"] == "evaluated")
        assert evaluated_item["actual_return_pct"] is not None
        assert evaluated_item["absolute_error_pct"] is not None
